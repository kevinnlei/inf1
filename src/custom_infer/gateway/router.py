"""OpenAI-compatible traffic-splitting gateway router with streaming proxy and playground."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
import logging
import random
import time
from typing import Any

import httpx
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse

from custom_infer.bench.load_test import (
    estimate_messages_tokens,
    extract_delta_text,
    parse_sse_data_line,
)
from custom_infer.core.schemas import (
    Endpoint,
    PlaygroundRequest,
    PlaygroundResponse,
    RequestLog,
    RoutePolicy,
    ShadowPair,
    new_id,
)
from custom_infer.core.store import ControlPlaneStore
from custom_infer.gateway.health import HealthMonitor, auth_headers, emit_event
from custom_infer.gateway.shadow import (
    MAX_CAPTURE_CHARS,
    ShadowDispatcher,
    compute_tpot_ms,
    estimate_tokens,
    extract_finish_reason,
    extract_prompt_preview,
)

logger = logging.getLogger(__name__)

_STATUS_PRIORITY: dict[str, int] = {
    "healthy": 0,
    "degraded": 1,
    "starting": 2,
    "unreachable": 3,
    "stopped": 4,
}


def _build_shared_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        limits=httpx.Limits(max_connections=256, max_keepalive_connections=64),
        timeout=httpx.Timeout(180.0, connect=10.0),
    )


def _weighted_choice(
    candidates: list[tuple[Endpoint, float]],
    rng: random.Random | None = None,
) -> Endpoint:
    total_weight = sum(weight for _, weight in candidates)
    if total_weight <= 0.0:
        return candidates[0][0]
    pick = (rng if rng is not None else random).uniform(0.0, total_weight)
    acc = 0.0
    for ep, weight in candidates:
        acc += weight
        if pick <= acc:
            return ep
    return candidates[-1][0]


class GatewayRouter:
    """Routes OpenAI API requests across registered endpoints with weighted splits and shadowing."""

    def __init__(
        self,
        store: ControlPlaneStore,
        event_bus: Any | None = None,
        enable_health_loop: bool = True,
        health_interval_s: float = 15.0,
    ) -> None:
        self.store = store
        self.event_bus = event_bus
        self.enable_health_loop = enable_health_loop
        self._client: httpx.AsyncClient | None = None
        self.shadow_dispatcher = ShadowDispatcher(
            store=store,
            client=None,
            event_bus=event_bus,
        )
        self.health_monitor = HealthMonitor(
            store=store,
            client=None,
            event_bus=event_bus,
            interval_s=health_interval_s,
        )

    def _ensure_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = _build_shared_client()
        self.shadow_dispatcher.client = self._client
        self.health_monitor.client = self._client
        return self._client

    @property
    def client(self) -> httpx.AsyncClient:
        return self._ensure_client()

    async def start(self) -> None:
        """Initialize shared HTTP client pool and optional background health monitoring."""
        self._ensure_client()
        if self.enable_health_loop:
            self.health_monitor.start()

    async def stop(self) -> None:
        """Stop background monitors, drain shadow tasks, and close the shared HTTP client."""
        await self.health_monitor.stop()
        await self.shadow_dispatcher.shutdown()
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None
        self.shadow_dispatcher.client = None
        self.health_monitor.client = None

    # ------------------------------------------------------------------
    # Routing Selection
    # ------------------------------------------------------------------

    def _select_from_endpoints(
        self,
        endpoints: list[Endpoint],
        policy: RoutePolicy,
        rng: random.Random | None = None,
    ) -> Endpoint:
        by_id = {ep.id: ep for ep in endpoints}

        # 1. Weighted selection across splits whose endpoints exist and are ready (prefer healthy/degraded over starting)
        ready_weighted: list[tuple[Endpoint, float]] = []
        starting_weighted: list[tuple[Endpoint, float]] = []
        for split in policy.splits:
            if split.weight_pct <= 0.0:
                continue
            ep = by_id.get(split.endpoint_id)
            if ep is None or ep.status in ("stopped", "unreachable"):
                continue
            if ep.status == "starting":
                starting_weighted.append((ep, split.weight_pct))
            else:
                ready_weighted.append((ep, split.weight_pct))

        if ready_weighted:
            return _weighted_choice(ready_weighted, rng=rng)
        if starting_weighted:
            return _weighted_choice(starting_weighted, rng=rng)

        # 2. Fallback to any non-stopped/non-unreachable endpoint (e.g. healthy/degraded/starting)
        available = [ep for ep in endpoints if ep.status not in ("stopped", "unreachable")]
        if available:
            available.sort(key=lambda ep: _STATUS_PRIORITY.get(ep.status, 99))
            best_priority = _STATUS_PRIORITY.get(available[0].status, 99)
            best_group = [
                ep for ep in available if _STATUS_PRIORITY.get(ep.status, 99) == best_priority
            ]
            if len(best_group) == 1:
                return best_group[0]
            return (rng if rng is not None else random).choice(best_group)

        # 3. Last-resort fallback when all endpoints are unreachable/stopped:
        # prefer a weighted split endpoint if present, otherwise best status priority.
        weighted_any: list[tuple[Endpoint, float]] = []
        for split in policy.splits:
            if split.weight_pct <= 0.0:
                continue
            ep = by_id.get(split.endpoint_id)
            if ep is not None and ep.status != "stopped":
                weighted_any.append((ep, split.weight_pct))
        if weighted_any:
            return _weighted_choice(weighted_any, rng=rng)

        ordered = sorted(endpoints, key=lambda ep: _STATUS_PRIORITY.get(ep.status, 99))
        return ordered[0]

    def select_endpoint(
        self,
        logical_model: str,
        rng: random.Random | None = None,
    ) -> tuple[Endpoint, RoutePolicy]:
        """Resolve a model reference to a target Endpoint and its RoutePolicy.

        Supports:
        - Logical model name (weighted split routing)
        - Direct endpoint ID
        - Direct endpoint name
        - Upstream served_model_id
        """
        target_ref = (logical_model or "").strip()
        if not target_ref:
            raise LookupError("Model identifier must not be empty")

        # 1. Direct match by endpoint ID
        direct_ep = self.store.get_endpoint(target_ref, include_metrics=False)
        if direct_ep is not None:
            return direct_ep, self.store.get_route_policy(direct_ep.logical_model)

        # 2. Logical model match
        model_endpoints = self.store.list_endpoints(
            logical_model=target_ref,
            include_metrics=False,
        )
        if model_endpoints:
            policy = self.store.get_route_policy(target_ref)
            return self._select_from_endpoints(model_endpoints, policy, rng=rng), policy

        # 3. Direct match by endpoint name or served_model_id across all endpoints
        all_endpoints = self.store.list_endpoints(include_metrics=False)
        by_name = [ep for ep in all_endpoints if ep.name == target_ref]
        if by_name:
            ep = by_name[0]
            return ep, self.store.get_route_policy(ep.logical_model)

        by_served = [ep for ep in all_endpoints if ep.served_model_id == target_ref]
        if by_served:
            resolved_logical = by_served[0].logical_model
            policy = self.store.get_route_policy(resolved_logical)
            return self._select_from_endpoints(by_served, policy, rng=rng), policy

        raise LookupError(f"No endpoints registered for model '{target_ref}'")

    # ------------------------------------------------------------------
    # Health Check Delegation
    # ------------------------------------------------------------------

    async def check_endpoint_health(self, endpoint_id: str) -> Endpoint | None:
        """Run an on-demand health probe for a specific endpoint ID."""
        ep = self.store.get_endpoint(endpoint_id, include_metrics=False)
        if ep is None:
            return None
        self._ensure_client()
        return await self.health_monitor.check_endpoint(ep)

    # ------------------------------------------------------------------
    # OpenAI-Compatible Gateway Handlers
    # ------------------------------------------------------------------

    async def handle_models(self, request: Request) -> JSONResponse:
        """OpenAI-compatible GET /v1/models listing logical models and active endpoints."""
        endpoints = self.store.list_endpoints(include_metrics=False)
        policies = self.store.list_route_policies()
        now_ts = int(time.time())

        data: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        logical_models: list[str] = []
        for ep in endpoints:
            if ep.logical_model not in logical_models:
                logical_models.append(ep.logical_model)
        for policy in policies:
            if policy.logical_model not in logical_models:
                logical_models.append(policy.logical_model)

        for lm in logical_models:
            lm_eps = [ep for ep in endpoints if ep.logical_model == lm]
            healthy_count = sum(1 for ep in lm_eps if ep.status == "healthy")
            data.append(
                {
                    "id": lm,
                    "object": "model",
                    "created": now_ts,
                    "owned_by": "custom-infer",
                    "type": "logical_model",
                    "endpoint_count": len(lm_eps),
                    "healthy_count": healthy_count,
                }
            )
            seen_ids.add(lm)

        for ep in endpoints:
            if ep.status == "stopped":
                continue
            if ep.id not in seen_ids:
                data.append(
                    {
                        "id": ep.id,
                        "object": "model",
                        "created": now_ts,
                        "owned_by": ep.impl_id or "custom-infer",
                        "type": "endpoint",
                        "name": ep.name,
                        "logical_model": ep.logical_model,
                        "impl_id": ep.impl_id,
                        "served_model_id": ep.served_model_id,
                        "status": ep.status,
                    }
                )
                seen_ids.add(ep.id)

        return JSONResponse({"object": "list", "data": data})

    async def _finalize_primary_log(
        self,
        *,
        log: RequestLog,
        shadow_triggered: bool,
    ) -> ShadowPair | None:
        self.store.record_request_log(log)
        pair: ShadowPair | None = None
        if shadow_triggered:
            pair = await self.shadow_dispatcher.record_primary_result(log.trace_id, log)
        await emit_event(self.event_bus, "request_logged", log.model_dump())
        return pair

    async def handle_chat_completions(self, request: Request) -> Response:
        """OpenAI-compatible POST /v1/chat/completions proxy with streaming and shadowing."""
        try:
            body = await request.json()
        except Exception as exc:
            return JSONResponse(
                {
                    "error": {
                        "message": f"Invalid JSON request body: {exc}",
                        "type": "invalid_request_error",
                    }
                },
                status_code=400,
            )
        if not isinstance(body, dict):
            return JSONResponse(
                {
                    "error": {
                        "message": "Request body must be a JSON object",
                        "type": "invalid_request_error",
                    }
                },
                status_code=400,
            )

        requested_model = str(body.get("model") or "qwen35_35b_a3b")
        try:
            primary_ep, policy = self.select_endpoint(requested_model)
        except LookupError as exc:
            return JSONResponse(
                {"error": {"message": str(exc), "type": "model_not_found"}},
                status_code=404,
            )

        client = self._ensure_client()
        logical_model = primary_ep.logical_model
        trace_id = new_id("tr")
        raw_messages = body.get("messages")
        messages = raw_messages if isinstance(raw_messages, list) else []
        prompt_preview = extract_prompt_preview(messages)

        # Evaluate and dispatch async shadow immediately before primary network I/O
        shadow_ep = self.shadow_dispatcher.should_shadow(policy, primary_ep)
        shadow_triggered = shadow_ep is not None
        if shadow_ep is not None:
            self.shadow_dispatcher.dispatch_shadow(
                trace_id=trace_id,
                logical_model=logical_model,
                primary_endpoint=primary_ep,
                shadow_endpoint=shadow_ep,
                payload=body,
                shadow_config=policy.shadow,
                prompt_preview=prompt_preview,
            )

        response_headers = {
            "X-Custom-Infer-Trace-Id": trace_id,
            "X-Custom-Infer-Endpoint-Id": primary_ep.id,
            "X-Custom-Infer-Endpoint-Name": primary_ep.name,
            "X-Custom-Infer-Impl-Id": primary_ep.impl_id,
            "X-Custom-Infer-Shadow-Triggered": "true" if shadow_triggered else "false",
        }

        upstream_body = dict(body)
        upstream_body["model"] = primary_ep.served_model_id
        url = f"{primary_ep.base_url.rstrip('/')}/chat/completions"
        headers = auth_headers(primary_ep.api_key)
        is_stream = bool(body.get("stream", False))

        if is_stream:
            return await self._proxy_streaming(
                client=client,
                url=url,
                headers=headers,
                upstream_body=upstream_body,
                response_headers=response_headers,
                trace_id=trace_id,
                logical_model=logical_model,
                primary_ep=primary_ep,
                messages=messages,
                prompt_preview=prompt_preview,
                shadow_triggered=shadow_triggered,
            )

        return await self._proxy_non_streaming(
            client=client,
            url=url,
            headers=headers,
            upstream_body=upstream_body,
            response_headers=response_headers,
            trace_id=trace_id,
            logical_model=logical_model,
            primary_ep=primary_ep,
            messages=messages,
            prompt_preview=prompt_preview,
            shadow_triggered=shadow_triggered,
        )

    async def _proxy_streaming(
        self,
        *,
        client: httpx.AsyncClient,
        url: str,
        headers: dict[str, str],
        upstream_body: dict[str, Any],
        response_headers: dict[str, str],
        trace_id: str,
        logical_model: str,
        primary_ep: Endpoint,
        messages: list[Any],
        prompt_preview: str,
        shadow_triggered: bool,
    ) -> Response:
        start_time = time.perf_counter()
        upstream_req = client.build_request("POST", url, json=upstream_body, headers=headers)
        try:
            upstream_resp = await client.send(upstream_req, stream=True)
        except (httpx.HTTPError, OSError) as exc:
            latency_s = round(max(0.0, time.perf_counter() - start_time), 4)
            err_msg = f"{type(exc).__name__}: {exc}"
            log = RequestLog(
                trace_id=trace_id,
                logical_model=logical_model,
                endpoint_id=primary_ep.id,
                endpoint_name=primary_ep.name,
                impl_id=primary_ep.impl_id,
                served_model_id=primary_ep.served_model_id,
                role="primary",
                success=False,
                status_code=502,
                error=err_msg,
                stream=True,
                latency_s=latency_s,
                prompt_preview=prompt_preview,
                request_payload=upstream_body,
            )
            await self._finalize_primary_log(log=log, shadow_triggered=shadow_triggered)
            return JSONResponse(
                {"error": {"message": f"Upstream error: {err_msg}", "type": "upstream_error"}},
                status_code=502,
                headers=response_headers,
            )

        if upstream_resp.status_code != 200:
            raw_err = await upstream_resp.aread()
            await upstream_resp.aclose()
            latency_s = round(max(0.0, time.perf_counter() - start_time), 4)
            snippet = raw_err.decode("utf-8", errors="replace").strip().replace("\n", " ")[:200]
            err_msg = (
                f"HTTP {upstream_resp.status_code}: {snippet}"
                if snippet
                else f"HTTP {upstream_resp.status_code}"
            )
            log = RequestLog(
                trace_id=trace_id,
                logical_model=logical_model,
                endpoint_id=primary_ep.id,
                endpoint_name=primary_ep.name,
                impl_id=primary_ep.impl_id,
                served_model_id=primary_ep.served_model_id,
                role="primary",
                success=False,
                status_code=upstream_resp.status_code,
                error=err_msg,
                stream=True,
                latency_s=latency_s,
                prompt_preview=prompt_preview,
                request_payload=upstream_body,
            )
            await self._finalize_primary_log(log=log, shadow_triggered=shadow_triggered)
            return Response(
                content=raw_err,
                status_code=upstream_resp.status_code,
                media_type=upstream_resp.headers.get("content-type", "application/json"),
                headers=response_headers,
            )

        async def sse_passthrough() -> AsyncIterator[bytes]:
            line_buffer = ""
            first_token_time: float | None = None
            prev_token_time: float | None = None
            itls_s: list[float] = []
            stream_chunks = 0
            content_chars = 0
            reasoning_chars = 0
            usage_data: dict[str, Any] | None = None
            finish_reason: str | None = None
            preview_parts: list[str] = []
            preview_len = 0
            reasoning_preview_parts: list[str] = []
            reasoning_preview_len = 0
            success = True
            stream_error: str | None = None

            def _process_line(line: str) -> None:
                nonlocal first_token_time, prev_token_time, stream_chunks
                nonlocal content_chars, reasoning_chars, usage_data, finish_reason
                nonlocal preview_len, reasoning_preview_len

                parsed = parse_sse_data_line(line)
                if parsed is None or parsed == "DONE":
                    return
                if isinstance(parsed.get("usage"), dict):
                    usage_data = parsed["usage"]
                fr = extract_finish_reason(parsed)
                if fr is not None:
                    finish_reason = fr
                content_str, reasoning_str = extract_delta_text(parsed)
                if content_str or reasoning_str:
                    now = time.perf_counter()
                    if first_token_time is None:
                        first_token_time = now
                    elif prev_token_time is not None:
                        itls_s.append(max(0.0, now - prev_token_time))
                    prev_token_time = now
                    stream_chunks += 1
                    content_chars += len(content_str)
                    reasoning_chars += len(reasoning_str)
                    if content_str and preview_len < MAX_CAPTURE_CHARS:
                        preview_parts.append(content_str)
                        preview_len += len(content_str)
                    if reasoning_str and reasoning_preview_len < MAX_CAPTURE_CHARS:
                        reasoning_preview_parts.append(reasoning_str)
                        reasoning_preview_len += len(reasoning_str)

            try:
                async for chunk in upstream_resp.aiter_bytes():
                    # Proxy upstream chunk directly with zero full-response buffering
                    yield chunk
                    if not chunk:
                        continue
                    line_buffer += chunk.decode("utf-8", errors="ignore")
                    while "\n" in line_buffer:
                        line, line_buffer = line_buffer.split("\n", 1)
                        _process_line(line)
                if line_buffer:
                    _process_line(line_buffer)
            except asyncio.CancelledError:
                success = False
                stream_error = "Client disconnected"
                raise
            except Exception as exc:
                success = False
                stream_error = f"{type(exc).__name__}: {exc}"
            finally:
                try:
                    await upstream_resp.aclose()
                except Exception:
                    pass

                end_time = time.perf_counter()
                latency_s = max(0.0, end_time - start_time)
                ttft_s = (
                    max(0.0, first_token_time - start_time)
                    if first_token_time is not None
                    else None
                )
                ttft_ms = round(ttft_s * 1000.0, 2) if ttft_s is not None else None

                prompt_tokens = 0
                completion_tokens = 0
                usage_from_server = False
                if usage_data is not None:
                    pt = usage_data.get("prompt_tokens")
                    ct = usage_data.get("completion_tokens")
                    if isinstance(pt, int) and isinstance(ct, int):
                        prompt_tokens = pt
                        completion_tokens = ct
                        usage_from_server = True

                if not usage_from_server:
                    prompt_tokens = estimate_messages_tokens(messages)
                    completion_tokens = (
                        stream_chunks
                        if stream_chunks > 0
                        else estimate_tokens("x" * (content_chars + reasoning_chars))
                    )

                tpot_ms = compute_tpot_ms(
                    ttft_s=ttft_s,
                    latency_s=latency_s,
                    completion_tokens=completion_tokens,
                    itls_s=itls_s,
                )
                tps = (
                    round(completion_tokens / latency_s, 2)
                    if latency_s > 0 and completion_tokens > 0
                    else None
                )
                full_content = "".join(preview_parts)[:MAX_CAPTURE_CHARS]
                full_reasoning = "".join(reasoning_preview_parts)[:MAX_CAPTURE_CHARS]
                response_preview = (full_content or full_reasoning)[:500]

                log = RequestLog(
                    trace_id=trace_id,
                    logical_model=logical_model,
                    endpoint_id=primary_ep.id,
                    endpoint_name=primary_ep.name,
                    impl_id=primary_ep.impl_id,
                    served_model_id=primary_ep.served_model_id,
                    role="primary",
                    success=success,
                    status_code=upstream_resp.status_code,
                    finish_reason=finish_reason,
                    error=stream_error,
                    stream=True,
                    ttft_ms=ttft_ms,
                    tpot_ms=tpot_ms,
                    latency_s=round(latency_s, 4),
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    output_tok_per_s=tps,
                    prompt_preview=prompt_preview,
                    response_preview=response_preview,
                    request_payload=upstream_body,
                    response_content=full_content,
                    reasoning_content=full_reasoning,
                )
                try:
                    await asyncio.shield(
                        self._finalize_primary_log(
                            log=log,
                            shadow_triggered=shadow_triggered,
                        )
                    )
                except asyncio.CancelledError:
                    # Ensure SQLite log is still persisted even if client cancellation interrupts shield
                    pass
                except Exception:
                    logger.exception("Failed finalizing primary streaming telemetry for %s", trace_id)

        stream_headers = {
            **response_headers,
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        }
        return StreamingResponse(
            sse_passthrough(),
            status_code=200,
            media_type=upstream_resp.headers.get("content-type", "text/event-stream"),
            headers=stream_headers,
        )

    async def _proxy_non_streaming(
        self,
        *,
        client: httpx.AsyncClient,
        url: str,
        headers: dict[str, str],
        upstream_body: dict[str, Any],
        response_headers: dict[str, str],
        trace_id: str,
        logical_model: str,
        primary_ep: Endpoint,
        messages: list[Any],
        prompt_preview: str,
        shadow_triggered: bool,
    ) -> Response:
        start_time = time.perf_counter()
        try:
            upstream_resp = await client.post(url, json=upstream_body, headers=headers)
        except (httpx.HTTPError, OSError) as exc:
            latency_s = round(max(0.0, time.perf_counter() - start_time), 4)
            err_msg = f"{type(exc).__name__}: {exc}"
            log = RequestLog(
                trace_id=trace_id,
                logical_model=logical_model,
                endpoint_id=primary_ep.id,
                endpoint_name=primary_ep.name,
                impl_id=primary_ep.impl_id,
                served_model_id=primary_ep.served_model_id,
                role="primary",
                success=False,
                status_code=502,
                error=err_msg,
                stream=False,
                latency_s=latency_s,
                prompt_preview=prompt_preview,
                request_payload=upstream_body,
            )
            await self._finalize_primary_log(log=log, shadow_triggered=shadow_triggered)
            return JSONResponse(
                {"error": {"message": f"Upstream error: {err_msg}", "type": "upstream_error"}},
                status_code=502,
                headers=response_headers,
            )

        latency_s = max(0.0, time.perf_counter() - start_time)
        success = upstream_resp.status_code == 200
        error_msg: str | None = None
        response_text = ""
        reasoning_text = ""
        finish_reason: str | None = None
        prompt_tokens = 0
        completion_tokens = 0

        parsed_json: dict[str, Any] | None = None
        try:
            candidate = upstream_resp.json()
            if isinstance(candidate, dict):
                parsed_json = candidate
        except Exception:
            parsed_json = None

        if success and parsed_json is not None:
            finish_reason = extract_finish_reason(parsed_json)
            choices = parsed_json.get("choices")
            if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                msg = choices[0].get("message")
                if isinstance(msg, dict):
                    content = msg.get("content")
                    reasoning = msg.get("reasoning") or msg.get("reasoning_content")
                    if isinstance(content, str) and content:
                        response_text = content
                    if isinstance(reasoning, str) and reasoning:
                        reasoning_text = reasoning
            usage = parsed_json.get("usage")
            if isinstance(usage, dict):
                pt = usage.get("prompt_tokens")
                ct = usage.get("completion_tokens")
                if isinstance(pt, int):
                    prompt_tokens = pt
                if isinstance(ct, int):
                    completion_tokens = ct
            if prompt_tokens == 0:
                prompt_tokens = estimate_messages_tokens(messages)
            if completion_tokens == 0:
                completion_tokens = estimate_tokens(response_text or reasoning_text)
        elif not success:
            snippet = upstream_resp.text.strip().replace("\n", " ")[:200]
            error_msg = (
                f"HTTP {upstream_resp.status_code}: {snippet}"
                if snippet
                else f"HTTP {upstream_resp.status_code}"
            )

        tps = (
            round(completion_tokens / latency_s, 2)
            if success and latency_s > 0 and completion_tokens > 0
            else None
        )
        preview_text = response_text or reasoning_text
        log = RequestLog(
            trace_id=trace_id,
            logical_model=logical_model,
            endpoint_id=primary_ep.id,
            endpoint_name=primary_ep.name,
            impl_id=primary_ep.impl_id,
            served_model_id=primary_ep.served_model_id,
            role="primary",
            success=success,
            status_code=upstream_resp.status_code,
            finish_reason=finish_reason,
            error=error_msg,
            stream=False,
            ttft_ms=None,
            tpot_ms=None,
            latency_s=round(latency_s, 4),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            output_tok_per_s=tps,
            prompt_preview=prompt_preview,
            response_preview=preview_text[:500],
            request_payload=upstream_body,
            response_content=response_text[:MAX_CAPTURE_CHARS],
            reasoning_content=reasoning_text[:MAX_CAPTURE_CHARS],
        )
        await self._finalize_primary_log(log=log, shadow_triggered=shadow_triggered)

        return Response(
            content=upstream_resp.content,
            status_code=upstream_resp.status_code,
            media_type=upstream_resp.headers.get("content-type", "application/json"),
            headers=response_headers,
        )

    # ------------------------------------------------------------------
    # Interactive Playground Runner
    # ------------------------------------------------------------------

    async def run_playground(self, req: PlaygroundRequest) -> PlaygroundResponse:
        """Execute a streaming primary call + optional shadow wait for the UI Playground."""
        primary_ep, policy = self.select_endpoint(req.logical_model)
        client = self._ensure_client()
        logical_model = primary_ep.logical_model
        trace_id = new_id("tr")

        messages: list[dict[str, str]] = []
        if req.system_prompt:
            messages.append({"role": "system", "content": req.system_prompt})
        messages.append({"role": "user", "content": req.prompt})

        payload: dict[str, Any] = {
            "model": primary_ep.served_model_id,
            "messages": messages,
            "max_tokens": req.max_tokens,
            "temperature": req.temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": req.enable_thinking},
        }
        prompt_preview = req.prompt.strip()[:300]

        shadow_ep = self.shadow_dispatcher.should_shadow(policy, primary_ep)
        shadow_triggered = shadow_ep is not None
        if shadow_ep is not None:
            self.shadow_dispatcher.dispatch_shadow(
                trace_id=trace_id,
                logical_model=logical_model,
                primary_endpoint=primary_ep,
                shadow_endpoint=shadow_ep,
                payload=payload,
                shadow_config=policy.shadow,
                prompt_preview=prompt_preview,
            )

        url = f"{primary_ep.base_url.rstrip('/')}/chat/completions"
        headers = auth_headers(primary_ep.api_key)
        start_time = time.perf_counter()

        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        first_token_time: float | None = None
        prev_token_time: float | None = None
        itls_s: list[float] = []
        stream_chunks = 0
        usage_data: dict[str, Any] | None = None
        finish_reason: str | None = None
        status_code: int | None = None

        try:
            async with client.stream("POST", url, json=payload, headers=headers) as resp:
                status_code = resp.status_code
                if resp.status_code != 200:
                    raw_err = await resp.aread()
                    latency_s = max(0.0, time.perf_counter() - start_time)
                    snippet = raw_err.decode("utf-8", errors="replace").strip().replace("\n", " ")[:200]
                    err_msg = (
                        f"HTTP {resp.status_code}: {snippet}"
                        if snippet
                        else f"HTTP {resp.status_code}"
                    )
                    log = RequestLog(
                        trace_id=trace_id,
                        logical_model=logical_model,
                        endpoint_id=primary_ep.id,
                        endpoint_name=primary_ep.name,
                        impl_id=primary_ep.impl_id,
                        served_model_id=primary_ep.served_model_id,
                        role="primary",
                        success=False,
                        status_code=resp.status_code,
                        error=err_msg,
                        stream=True,
                        latency_s=round(latency_s, 4),
                        prompt_preview=prompt_preview,
                        request_payload=payload,
                    )
                    await self._finalize_primary_log(log=log, shadow_triggered=shadow_triggered)
                    raise RuntimeError(f"Primary endpoint '{primary_ep.name}' failed: {err_msg}")

                content_type = resp.headers.get("content-type", "").lower()
                if "application/json" in content_type and "text/event-stream" not in content_type:
                    raw = await resp.aread()
                    data = resp.json() if raw else {}
                    if isinstance(data, dict):
                        finish_reason = extract_finish_reason(data)
                    choices = data.get("choices") if isinstance(data, dict) else None
                    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                        msg = choices[0].get("message")
                        if isinstance(msg, dict):
                            if isinstance(msg.get("content"), str):
                                content_parts.append(msg["content"])
                            r_text = msg.get("reasoning") or msg.get("reasoning_content")
                            if isinstance(r_text, str):
                                reasoning_parts.append(r_text)
                    if isinstance(data, dict) and isinstance(data.get("usage"), dict):
                        usage_data = data["usage"]
                else:
                    async for line in resp.aiter_lines():
                        parsed = parse_sse_data_line(line)
                        if parsed is None:
                            continue
                        if parsed == "DONE":
                            break
                        if isinstance(parsed.get("usage"), dict):
                            usage_data = parsed["usage"]
                        fr = extract_finish_reason(parsed)
                        if fr is not None:
                            finish_reason = fr
                        content_str, reasoning_str = extract_delta_text(parsed)
                        if content_str or reasoning_str:
                            now = time.perf_counter()
                            if first_token_time is None:
                                first_token_time = now
                            elif prev_token_time is not None:
                                itls_s.append(max(0.0, now - prev_token_time))
                            prev_token_time = now
                            stream_chunks += 1
                            if content_str:
                                content_parts.append(content_str)
                            if reasoning_str:
                                reasoning_parts.append(reasoning_str)
        except RuntimeError:
            raise
        except (httpx.HTTPError, OSError) as exc:
            latency_s = max(0.0, time.perf_counter() - start_time)
            err_msg = f"{type(exc).__name__}: {exc}"
            log = RequestLog(
                trace_id=trace_id,
                logical_model=logical_model,
                endpoint_id=primary_ep.id,
                endpoint_name=primary_ep.name,
                impl_id=primary_ep.impl_id,
                served_model_id=primary_ep.served_model_id,
                role="primary",
                success=False,
                status_code=status_code,
                error=err_msg,
                stream=True,
                latency_s=round(latency_s, 4),
                prompt_preview=prompt_preview,
                request_payload=payload,
            )
            await self._finalize_primary_log(log=log, shadow_triggered=shadow_triggered)
            raise RuntimeError(f"Primary endpoint '{primary_ep.name}' failed: {err_msg}") from exc

        end_time = time.perf_counter()
        latency_s = max(0.0, end_time - start_time)
        ttft_s = max(0.0, first_token_time - start_time) if first_token_time is not None else None
        ttft_ms = round(ttft_s * 1000.0, 2) if ttft_s is not None else None

        content_text = "".join(content_parts)
        reasoning_text = "".join(reasoning_parts)

        prompt_tokens = 0
        completion_tokens = 0
        usage_from_server = False
        if usage_data is not None:
            pt = usage_data.get("prompt_tokens")
            ct = usage_data.get("completion_tokens")
            if isinstance(pt, int) and isinstance(ct, int):
                prompt_tokens = pt
                completion_tokens = ct
                usage_from_server = True

        if not usage_from_server:
            prompt_tokens = estimate_messages_tokens(messages)
            completion_tokens = (
                stream_chunks
                if stream_chunks > 0
                else estimate_tokens(content_text + reasoning_text)
            )

        tpot_ms = compute_tpot_ms(
            ttft_s=ttft_s,
            latency_s=latency_s,
            completion_tokens=completion_tokens,
            itls_s=itls_s,
        )
        tps = (
            round(completion_tokens / latency_s, 2)
            if latency_s > 0 and completion_tokens > 0
            else None
        )
        preview = (content_text or reasoning_text)[:500]

        log = RequestLog(
            trace_id=trace_id,
            logical_model=logical_model,
            endpoint_id=primary_ep.id,
            endpoint_name=primary_ep.name,
            impl_id=primary_ep.impl_id,
            served_model_id=primary_ep.served_model_id,
            role="primary",
            success=True,
            status_code=status_code or 200,
            finish_reason=finish_reason,
            stream=True,
            ttft_ms=ttft_ms,
            tpot_ms=tpot_ms,
            latency_s=round(latency_s, 4),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            output_tok_per_s=tps,
            prompt_preview=prompt_preview,
            response_preview=preview,
            request_payload=payload,
            response_content=content_text[:MAX_CAPTURE_CHARS],
            reasoning_content=reasoning_text[:MAX_CAPTURE_CHARS],
        )
        shadow_pair = await self._finalize_primary_log(
            log=log,
            shadow_triggered=shadow_triggered,
        )
        if shadow_triggered and shadow_pair is None and req.wait_for_shadow_s > 0:
            shadow_pair = await self.shadow_dispatcher.wait_for_pair(
                trace_id,
                timeout_s=req.wait_for_shadow_s,
            )

        return PlaygroundResponse(
            trace_id=trace_id,
            logical_model=logical_model,
            primary_endpoint_id=primary_ep.id,
            primary_endpoint_name=primary_ep.name,
            primary_impl_id=primary_ep.impl_id,
            served_model_id=primary_ep.served_model_id,
            finish_reason=finish_reason,
            request_payload=payload,
            content=content_text,
            reasoning=reasoning_text,
            ttft_ms=ttft_ms,
            tpot_ms=tpot_ms,
            latency_s=round(latency_s, 4),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            shadow_triggered=shadow_triggered,
            shadow_pair=shadow_pair,
        )
