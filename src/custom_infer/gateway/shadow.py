"""Non-blocking asynchronous shadow traffic dispatcher and primary/shadow pairer."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import Sequence
import copy
import logging
import random
import time
from typing import Any

import httpx

from custom_infer.bench.load_test import (
    estimate_messages_tokens,
    extract_delta_text,
    parse_sse_data_line,
)
from custom_infer.core.schemas import (
    Endpoint,
    RequestLog,
    RoutePolicy,
    ShadowConfig,
    ShadowPair,
)
from custom_infer.core.store import ControlPlaneStore
from custom_infer.gateway.health import auth_headers, emit_event

logger = logging.getLogger(__name__)

MAX_PENDING_TRACES = 512
PENDING_TTL_SECONDS = 300.0
MAX_COMPLETED_CACHE = 256
MAX_CAPTURE_CHARS = 16_000


def extract_finish_reason(parsed: dict[str, Any]) -> str | None:
    """Extract non-empty finish_reason from an OpenAI chat completion chunk or response."""
    choices = parsed.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        fr = choices[0].get("finish_reason")
        if isinstance(fr, str) and fr:
            return fr
    return None


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, round(len(text) / 4))


def extract_prompt_preview(messages: Sequence[dict[str, Any]] | None, max_len: int = 300) -> str:
    """Extract a clean text preview from OpenAI chat messages."""
    if not messages:
        return ""
    chosen: dict[str, Any] | None = None
    for msg in reversed(messages):
        if isinstance(msg, dict) and msg.get("role") == "user":
            chosen = msg
            break
    if chosen is None:
        for msg in reversed(messages):
            if isinstance(msg, dict):
                chosen = msg
                break
    if chosen is None:
        return ""

    content = chosen.get("content", "")
    if isinstance(content, str):
        return content.strip()[:max_len]
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif isinstance(item, str):
                parts.append(item)
        return " ".join(parts).strip()[:max_len]
    return str(content).strip()[:max_len]


def compute_tpot_ms(
    *,
    ttft_s: float | None,
    latency_s: float,
    completion_tokens: int,
    itls_s: Sequence[float],
) -> float | None:
    """Compute time-per-output-token (ms/token) matching load_test.py conventions."""
    if ttft_s is not None and completion_tokens > 1:
        decode_s = max(0.0, latency_s - ttft_s)
        return round((decode_s / (completion_tokens - 1)) * 1000.0, 2)
    if itls_s:
        return round((sum(itls_s) / len(itls_s)) * 1000.0, 2)
    return None


def build_shadow_pair(primary: RequestLog, shadow: RequestLog) -> ShadowPair:
    """Build a paired primary-vs-shadow comparison record with computed deltas."""
    ttft_delta_ms: float | None = None
    if primary.ttft_ms is not None and shadow.ttft_ms is not None:
        ttft_delta_ms = round(shadow.ttft_ms - primary.ttft_ms, 2)

    tpot_delta_ms: float | None = None
    if primary.tpot_ms is not None and shadow.tpot_ms is not None:
        tpot_delta_ms = round(shadow.tpot_ms - primary.tpot_ms, 2)

    latency_delta_s = round(shadow.latency_s - primary.latency_s, 4)

    token_ratio: float | None = None
    if primary.completion_tokens > 0:
        token_ratio = round(shadow.completion_tokens / primary.completion_tokens, 3)

    return ShadowPair(
        trace_id=primary.trace_id,
        logical_model=primary.logical_model,
        primary_endpoint_id=primary.endpoint_id,
        primary_endpoint_name=primary.endpoint_name,
        primary_impl_id=primary.impl_id,
        shadow_endpoint_id=shadow.endpoint_id,
        shadow_endpoint_name=shadow.endpoint_name,
        shadow_impl_id=shadow.impl_id,
        primary_success=primary.success,
        shadow_success=shadow.success,
        primary_error=primary.error,
        shadow_error=shadow.error,
        primary_ttft_ms=primary.ttft_ms,
        shadow_ttft_ms=shadow.ttft_ms,
        primary_tpot_ms=primary.tpot_ms,
        shadow_tpot_ms=shadow.tpot_ms,
        primary_latency_s=primary.latency_s,
        shadow_latency_s=shadow.latency_s,
        primary_tokens=primary.completion_tokens,
        shadow_tokens=shadow.completion_tokens,
        ttft_delta_ms=ttft_delta_ms,
        tpot_delta_ms=tpot_delta_ms,
        latency_delta_s=latency_delta_s,
        token_ratio=token_ratio,
        prompt_preview=primary.prompt_preview or shadow.prompt_preview,
        primary_preview=primary.response_preview,
        shadow_preview=shadow.response_preview,
    )


class ShadowDispatcher:
    """Fire-and-forget shadow mirror with bounded concurrency and primary/shadow pairing."""

    def __init__(
        self,
        store: ControlPlaneStore,
        client: httpx.AsyncClient | None,
        event_bus: Any | None = None,
        *,
        max_pending: int = MAX_PENDING_TRACES,
        pending_ttl_s: float = PENDING_TTL_SECONDS,
    ) -> None:
        self.store = store
        self.client = client
        self.event_bus = event_bus
        self._max_pending = max_pending
        self._pending_ttl_s = pending_ttl_s

        # Per-model bounded semaphores and synchronous in-flight counters
        self._semaphores: dict[str, tuple[int, asyncio.Semaphore]] = {}
        self._in_flight: dict[str, int] = {}

        # Active background tasks (strong references prevent premature GC)
        self._tasks: set[asyncio.Task[Any]] = set()

        # Race-safe pairing state for primary vs shadow completion order
        self._pending_primary: OrderedDict[str, tuple[float, RequestLog]] = OrderedDict()
        self._pending_shadow: OrderedDict[str, tuple[float, RequestLog]] = OrderedDict()
        self._completed_pairs: OrderedDict[str, tuple[float, ShadowPair]] = OrderedDict()
        self._pair_waiters: dict[str, asyncio.Event] = {}

    @property
    def active_task_count(self) -> int:
        return len(self._tasks)

    def _get_semaphore(self, logical_model: str, limit: int) -> asyncio.Semaphore:
        safe_limit = max(1, int(limit))
        existing = self._semaphores.get(logical_model)
        if existing is not None and existing[0] == safe_limit:
            return existing[1]
        sem = asyncio.Semaphore(safe_limit)
        self._semaphores[logical_model] = (safe_limit, sem)
        return sem

    def _track_task(self, task: asyncio.Task[Any]) -> asyncio.Task[Any]:
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    def _prune_caches(self) -> None:
        now = time.monotonic()
        cutoff = now - self._pending_ttl_s

        for cache, cap in (
            (self._pending_primary, self._max_pending),
            (self._pending_shadow, self._max_pending),
            (self._completed_pairs, MAX_COMPLETED_CACHE),
        ):
            while cache:
                oldest_key, (ts, _) = next(iter(cache.items()))
                if ts < cutoff or len(cache) > cap:
                    cache.pop(oldest_key, None)
                    # Wake any stale waiter if a pending trace expired
                    waiter = self._pair_waiters.get(oldest_key)
                    if waiter is not None and oldest_key not in self._completed_pairs:
                        self._pair_waiters.pop(oldest_key, None)
                else:
                    break

    def should_shadow(
        self,
        policy: RoutePolicy,
        primary_endpoint: Endpoint,
        rng: random.Random | None = None,
    ) -> Endpoint | None:
        """Return target shadow Endpoint if shadowing should trigger for this request."""
        cfg = policy.shadow
        if not cfg.enabled:
            return None
        if not cfg.target_endpoint_id:
            return None
        if cfg.target_endpoint_id == primary_endpoint.id:
            return None
        if cfg.sample_pct <= 0.0:
            return None

        if cfg.sample_pct < 100.0:
            roll = (rng if rng is not None else random).uniform(0.0, 100.0)
            if roll >= cfg.sample_pct:
                return None

        target = self.store.get_endpoint(cfg.target_endpoint_id, include_metrics=False)
        if target is None or target.status == "stopped":
            return None
        return target

    def dispatch_shadow(
        self,
        *,
        trace_id: str,
        logical_model: str,
        primary_endpoint: Endpoint,
        shadow_endpoint: Endpoint,
        payload: dict[str, Any],
        shadow_config: ShadowConfig | None = None,
        prompt_preview: str = "",
    ) -> asyncio.Task[Any] | None:
        """Fire a non-blocking async shadow request. Never blocks or backpressures primary."""
        cfg = shadow_config or ShadowConfig(enabled=True, target_endpoint_id=shadow_endpoint.id)
        max_in_flight = max(1, int(cfg.max_in_flight))
        sem = self._get_semaphore(logical_model, max_in_flight)

        resolved_preview = prompt_preview or extract_prompt_preview(payload.get("messages"))
        current_in_flight = self._in_flight.get(logical_model, 0)

        # Synchronous fast-path check: never block caller if saturated
        if current_in_flight >= max_in_flight or sem.locked():
            dropped_log = RequestLog(
                trace_id=trace_id,
                logical_model=logical_model,
                endpoint_id=shadow_endpoint.id,
                endpoint_name=shadow_endpoint.name,
                impl_id=shadow_endpoint.impl_id,
                served_model_id=shadow_endpoint.served_model_id,
                role="shadow",
                success=False,
                status_code=None,
                error="Shadow max_in_flight saturated",
                stream=True,
                latency_s=0.0,
                prompt_preview=resolved_preview[:300],
                request_payload=payload,
            )
            self.store.record_request_log(dropped_log)
            pair = self._store_shadow_and_try_pair(trace_id, dropped_log)
            self._schedule_event("request_logged", dropped_log.model_dump())
            if pair is not None:
                self._schedule_event("shadow_pair", pair.model_dump())
            return None

        # Reserve slot synchronously before yielding to event loop
        self._in_flight[logical_model] = current_in_flight + 1
        payload_copy = copy.deepcopy(payload)
        task = asyncio.create_task(
            self._run_shadow_task(
                trace_id=trace_id,
                logical_model=logical_model,
                primary_endpoint=primary_endpoint,
                shadow_endpoint=shadow_endpoint,
                payload=payload_copy,
                timeout_s=float(cfg.timeout_s),
                prompt_preview=resolved_preview,
                semaphore=sem,
            ),
            name=f"shadow-{trace_id}",
        )
        return self._track_task(task)

    def _schedule_event(self, event: str, data: dict[str, Any]) -> None:
        if self.event_bus is None:
            return
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        task = asyncio.create_task(emit_event(self.event_bus, event, data))
        self._track_task(task)

    async def _run_shadow_task(
        self,
        *,
        trace_id: str,
        logical_model: str,
        primary_endpoint: Endpoint,
        shadow_endpoint: Endpoint,
        payload: dict[str, Any],
        timeout_s: float,
        prompt_preview: str,
        semaphore: asyncio.Semaphore,
    ) -> None:
        acquired = False
        try:
            # Double-check semaphore without blocking
            if semaphore.locked():
                dropped_log = RequestLog(
                    trace_id=trace_id,
                    logical_model=logical_model,
                    endpoint_id=shadow_endpoint.id,
                    endpoint_name=shadow_endpoint.name,
                    impl_id=shadow_endpoint.impl_id,
                    served_model_id=shadow_endpoint.served_model_id,
                    role="shadow",
                    success=False,
                    status_code=None,
                    error="Shadow max_in_flight saturated",
                    stream=True,
                    latency_s=0.0,
                    prompt_preview=prompt_preview[:300],
                    request_payload=payload,
                )
                self.store.record_request_log(dropped_log)
                await emit_event(self.event_bus, "request_logged", dropped_log.model_dump())
                await self.record_shadow_result(trace_id, dropped_log)
                return

            await semaphore.acquire()
            acquired = True

            shadow_log = await self._execute_shadow_request(
                trace_id=trace_id,
                logical_model=logical_model,
                shadow_endpoint=shadow_endpoint,
                payload=payload,
                timeout_s=timeout_s,
                prompt_preview=prompt_preview,
            )
            self.store.record_request_log(shadow_log)
            await emit_event(self.event_bus, "request_logged", shadow_log.model_dump())
            await self.record_shadow_result(trace_id, shadow_log)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("Shadow task failed unexpectedly for trace %s", trace_id)
            err_log = RequestLog(
                trace_id=trace_id,
                logical_model=logical_model,
                endpoint_id=shadow_endpoint.id,
                endpoint_name=shadow_endpoint.name,
                impl_id=shadow_endpoint.impl_id,
                served_model_id=shadow_endpoint.served_model_id,
                role="shadow",
                success=False,
                status_code=None,
                error=f"{type(exc).__name__}: {exc}",
                stream=True,
                latency_s=0.0,
                prompt_preview=prompt_preview[:300],
                request_payload=payload,
            )
            self.store.record_request_log(err_log)
            await emit_event(self.event_bus, "request_logged", err_log.model_dump())
            await self.record_shadow_result(trace_id, err_log)
        finally:
            if acquired:
                semaphore.release()
            remaining = self._in_flight.get(logical_model, 1) - 1
            if remaining <= 0:
                self._in_flight.pop(logical_model, None)
            else:
                self._in_flight[logical_model] = remaining

    async def _execute_shadow_request(
        self,
        *,
        trace_id: str,
        logical_model: str,
        shadow_endpoint: Endpoint,
        payload: dict[str, Any],
        timeout_s: float,
        prompt_preview: str,
    ) -> RequestLog:
        """Send mirrored request to shadow endpoint and measure streaming latency metrics."""
        url = f"{shadow_endpoint.base_url.rstrip('/')}/chat/completions"
        headers = auth_headers(shadow_endpoint.api_key)

        shadow_body = dict(payload)
        shadow_body["model"] = shadow_endpoint.served_model_id
        shadow_body["stream"] = True
        shadow_body["stream_options"] = {"include_usage": True}

        raw_messages = shadow_body.get("messages")
        messages = raw_messages if isinstance(raw_messages, list) else []

        owns_client = self.client is None or self.client.is_closed
        client = (
            httpx.AsyncClient(timeout=httpx.Timeout(timeout_s, connect=min(10.0, timeout_s)))
            if owns_client
            else self.client
        )
        assert client is not None

        start_time = time.perf_counter()
        try:
            req_timeout = httpx.Timeout(timeout_s, connect=min(10.0, timeout_s))
            async with client.stream(
                "POST", url, json=shadow_body, headers=headers, timeout=req_timeout
            ) as resp:
                if resp.status_code != 200:
                    raw_err = await resp.aread()
                    latency_s = round(max(0.0, time.perf_counter() - start_time), 4)
                    snippet = raw_err.decode("utf-8", errors="replace").strip().replace("\n", " ")[:200]
                    error_msg = (
                        f"HTTP {resp.status_code}: {snippet}"
                        if snippet
                        else f"HTTP {resp.status_code}"
                    )
                    return RequestLog(
                        trace_id=trace_id,
                        logical_model=logical_model,
                        endpoint_id=shadow_endpoint.id,
                        endpoint_name=shadow_endpoint.name,
                        impl_id=shadow_endpoint.impl_id,
                        served_model_id=shadow_endpoint.served_model_id,
                        role="shadow",
                        success=False,
                        status_code=resp.status_code,
                        error=error_msg,
                        stream=True,
                        latency_s=latency_s,
                        prompt_preview=prompt_preview[:300],
                        request_payload=shadow_body,
                    )

                content_type = resp.headers.get("content-type", "").lower()
                if "application/json" in content_type and "text/event-stream" not in content_type:
                    # Upstream responded with non-streaming JSON despite stream=True
                    raw = await resp.aread()
                    latency_s = round(max(0.0, time.perf_counter() - start_time), 4)
                    data = resp.json() if raw else {}
                    content_text = ""
                    reasoning_text = ""
                    finish_reason = extract_finish_reason(data) if isinstance(data, dict) else None
                    choices = data.get("choices") if isinstance(data, dict) else None
                    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                        msg = choices[0].get("message")
                        if isinstance(msg, dict):
                            if isinstance(msg.get("content"), str):
                                content_text = msg["content"]
                            r_val = msg.get("reasoning") or msg.get("reasoning_content")
                            if isinstance(r_val, str):
                                reasoning_text = r_val
                    usage = data.get("usage") if isinstance(data, dict) else None
                    prompt_tokens = 0
                    completion_tokens = 0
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
                        completion_tokens = estimate_tokens(content_text or reasoning_text)
                    tps = (
                        round(completion_tokens / latency_s, 2)
                        if latency_s > 0 and completion_tokens > 0
                        else None
                    )
                    preview_text = content_text or reasoning_text
                    return RequestLog(
                        trace_id=trace_id,
                        logical_model=logical_model,
                        endpoint_id=shadow_endpoint.id,
                        endpoint_name=shadow_endpoint.name,
                        impl_id=shadow_endpoint.impl_id,
                        served_model_id=shadow_endpoint.served_model_id,
                        role="shadow",
                        success=True,
                        status_code=resp.status_code,
                        finish_reason=finish_reason,
                        stream=False,
                        latency_s=latency_s,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        output_tok_per_s=tps,
                        prompt_preview=prompt_preview[:300],
                        response_preview=preview_text[:500],
                        request_payload=shadow_body,
                        response_content=content_text[:MAX_CAPTURE_CHARS],
                        reasoning_content=reasoning_text[:MAX_CAPTURE_CHARS],
                    )

                # Standard SSE streaming path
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
                        content_chars += len(content_str)
                        reasoning_chars += len(reasoning_str)
                        if content_str and preview_len < MAX_CAPTURE_CHARS:
                            preview_parts.append(content_str)
                            preview_len += len(content_str)
                        if reasoning_str and reasoning_preview_len < MAX_CAPTURE_CHARS:
                            reasoning_preview_parts.append(reasoning_str)
                            reasoning_preview_len += len(reasoning_str)

                end_time = time.perf_counter()
                latency_s = max(0.0, end_time - start_time)
                ttft_s = max(0.0, first_token_time - start_time) if first_token_time is not None else None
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

                return RequestLog(
                    trace_id=trace_id,
                    logical_model=logical_model,
                    endpoint_id=shadow_endpoint.id,
                    endpoint_name=shadow_endpoint.name,
                    impl_id=shadow_endpoint.impl_id,
                    served_model_id=shadow_endpoint.served_model_id,
                    role="shadow",
                    success=True,
                    status_code=resp.status_code,
                    finish_reason=finish_reason,
                    stream=True,
                    ttft_ms=ttft_ms,
                    tpot_ms=tpot_ms,
                    latency_s=round(latency_s, 4),
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    output_tok_per_s=tps,
                    prompt_preview=prompt_preview[:300],
                    response_preview=response_preview,
                    request_payload=shadow_body,
                    response_content=full_content,
                    reasoning_content=full_reasoning,
                )
        except httpx.TimeoutException as exc:
            latency_s = round(max(0.0, time.perf_counter() - start_time), 4)
            return RequestLog(
                trace_id=trace_id,
                logical_model=logical_model,
                endpoint_id=shadow_endpoint.id,
                endpoint_name=shadow_endpoint.name,
                impl_id=shadow_endpoint.impl_id,
                served_model_id=shadow_endpoint.served_model_id,
                role="shadow",
                success=False,
                status_code=None,
                error=f"Timeout ({type(exc).__name__})",
                stream=True,
                latency_s=latency_s,
                prompt_preview=prompt_preview[:300],
                request_payload=shadow_body,
            )
        except (httpx.HTTPError, OSError) as exc:
            latency_s = round(max(0.0, time.perf_counter() - start_time), 4)
            return RequestLog(
                trace_id=trace_id,
                logical_model=logical_model,
                endpoint_id=shadow_endpoint.id,
                endpoint_name=shadow_endpoint.name,
                impl_id=shadow_endpoint.impl_id,
                served_model_id=shadow_endpoint.served_model_id,
                role="shadow",
                success=False,
                status_code=None,
                error=f"{type(exc).__name__}: {exc}",
                stream=True,
                latency_s=latency_s,
                prompt_preview=prompt_preview[:300],
                request_payload=shadow_body,
            )
        finally:
            if owns_client:
                await client.aclose()

    def _finalize_pair(self, primary_log: RequestLog, shadow_log: RequestLog) -> ShadowPair:
        pair = build_shadow_pair(primary_log, shadow_log)
        self.store.record_shadow_pair(pair)
        self._completed_pairs[pair.trace_id] = (time.monotonic(), pair)
        waiter = self._pair_waiters.get(pair.trace_id)
        if waiter is not None:
            waiter.set()
        self._prune_caches()
        return pair

    def _store_shadow_and_try_pair(self, trace_id: str, shadow_log: RequestLog) -> ShadowPair | None:
        self._prune_caches()
        primary_entry = self._pending_primary.pop(trace_id, None)
        if primary_entry is not None:
            return self._finalize_pair(primary_entry[1], shadow_log)
        self._pending_shadow[trace_id] = (time.monotonic(), shadow_log)
        self._prune_caches()
        return None

    async def record_primary_result(
        self,
        trace_id: str,
        primary_log: RequestLog,
    ) -> ShadowPair | None:
        """Record completed primary log; if shadow already finished, persist and emit ShadowPair."""
        self._prune_caches()
        shadow_entry = self._pending_shadow.pop(trace_id, None)
        if shadow_entry is not None:
            pair = self._finalize_pair(primary_log, shadow_entry[1])
            await emit_event(self.event_bus, "shadow_pair", pair.model_dump())
            return pair
        self._pending_primary[trace_id] = (time.monotonic(), primary_log)
        self._prune_caches()
        return None

    async def record_shadow_result(
        self,
        trace_id: str,
        shadow_log: RequestLog,
    ) -> ShadowPair | None:
        """Record completed shadow log; if primary already finished, persist and emit ShadowPair."""
        pair = self._store_shadow_and_try_pair(trace_id, shadow_log)
        if pair is not None:
            await emit_event(self.event_bus, "shadow_pair", pair.model_dump())
        return pair

    async def wait_for_pair(self, trace_id: str, timeout_s: float = 5.0) -> ShadowPair | None:
        """Await completion of a ShadowPair for `trace_id` without polling."""
        cached = self._completed_pairs.get(trace_id)
        if cached is not None:
            return cached[1]

        existing = self.store.get_shadow_pair(trace_id)
        if existing is not None:
            return existing

        if timeout_s <= 0.0:
            return None

        event = self._pair_waiters.setdefault(trace_id, asyncio.Event())
        try:
            await asyncio.wait_for(event.wait(), timeout=timeout_s)
        except asyncio.TimeoutError:
            return None
        finally:
            if self._pair_waiters.get(trace_id) is event and event.is_set():
                self._pair_waiters.pop(trace_id, None)

        cached = self._completed_pairs.get(trace_id)
        if cached is not None:
            return cached[1]
        return self.store.get_shadow_pair(trace_id)

    async def shutdown(self) -> None:
        """Cancel and await all active shadow background tasks cleanly."""
        tasks = list(self._tasks)
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._tasks.clear()
        self._in_flight.clear()
        for waiter in self._pair_waiters.values():
            waiter.set()
        self._pair_waiters.clear()
        self._pending_primary.clear()
        self._pending_shadow.clear()
