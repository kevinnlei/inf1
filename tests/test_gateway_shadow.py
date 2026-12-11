"""Integration tests for GatewayRouter weighted splitting, non-blocking async shadowing, and SSE proxying."""

from __future__ import annotations

import asyncio
from collections import Counter
from contextlib import asynccontextmanager
import json
from pathlib import Path
import socket
import time
from typing import AsyncIterator

import httpx
import pytest
from starlette.applications import Starlette
from starlette.routing import Route
import uvicorn

from custom_infer.core.schemas import (
    EndpointCreate,
    RoutePolicyUpdate,
    RouteSplitTarget,
    ShadowConfig,
)
from custom_infer.core.store import ControlPlaneStore
from custom_infer.deploy.simulator import create_simulator_app
from custom_infer.gateway.router import GatewayRouter


@asynccontextmanager
async def run_uvicorn_app(app: Starlette) -> AsyncIterator[str]:
    """Run any Starlette ASGI app on an OS-assigned ephemeral localhost TCP port."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.listen(128)
    sock.setblocking(False)

    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        log_level="error",
        access_log=False,
        lifespan="on",
    )
    server = uvicorn.Server(config)
    server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
    task = asyncio.create_task(server.serve(sockets=[sock]))
    try:
        while not server.started:
            if task.done():
                exc = task.exception()
                raise RuntimeError(f"Uvicorn server failed to start: {exc}")
            await asyncio.sleep(0.01)
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        try:
            await asyncio.wait_for(task, timeout=5.0)
        except asyncio.TimeoutError:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        sock.close()


def _build_gateway_app(router: GatewayRouter) -> Starlette:
    @asynccontextmanager
    async def lifespan(_app: Starlette) -> AsyncIterator[None]:
        await router.start()
        try:
            yield
        finally:
            await router.stop()

    return Starlette(
        routes=[
            Route("/v1/models", router.handle_models, methods=["GET"]),
            Route("/v1/chat/completions", router.handle_chat_completions, methods=["POST"]),
        ],
        lifespan=lifespan,
    )


@pytest.mark.asyncio
async def test_gateway_weighted_traffic_splitting_70_30(tmp_path: Path) -> None:
    store = ControlPlaneStore(tmp_path / "gw_split.db")
    router = GatewayRouter(store, enable_health_loop=False)

    sim_stock = create_simulator_app(
        impl_key="qwen35_35b_a3b/vllm_stock",
        speed_scale=0.01,
        jitter=0.0,
    )
    sim_custom = create_simulator_app(
        impl_key="qwen35_35b_a3b/custom_a",
        speed_scale=0.01,
        jitter=0.0,
    )
    gw_app = _build_gateway_app(router)

    try:
        async with (
            run_uvicorn_app(sim_stock) as stock_url,
            run_uvicorn_app(sim_custom) as custom_url,
            run_uvicorn_app(gw_app) as gw_url,
        ):
            ep_a = store.create_endpoint(
                EndpointCreate(
                    name="Stock A",
                    logical_model="qwen35_35b_a3b",
                    impl_key="qwen35_35b_a3b/vllm_stock",
                    base_url=f"{stock_url}/v1",
                    status="healthy",
                    deploy_mode="simulator",
                )
            )
            ep_b = store.create_endpoint(
                EndpointCreate(
                    name="Custom B",
                    logical_model="qwen35_35b_a3b",
                    impl_key="qwen35_35b_a3b/custom_a",
                    base_url=f"{custom_url}/v1",
                    status="healthy",
                    deploy_mode="simulator",
                )
            )

            store.upsert_route_policy(
                "qwen35_35b_a3b",
                RoutePolicyUpdate(
                    splits=[
                        RouteSplitTarget(endpoint_id=ep_a.id, weight_pct=70.0),
                        RouteSplitTarget(endpoint_id=ep_b.id, weight_pct=30.0),
                    ],
                    shadow=ShadowConfig(enabled=False),
                ),
            )

            ep_counts: Counter[str] = Counter()
            impl_counts: Counter[str] = Counter()

            async with httpx.AsyncClient(timeout=15.0) as client:
                # Verify /v1/models advertises the logical model and both endpoints
                models_resp = await client.get(f"{gw_url}/v1/models")
                assert models_resp.status_code == 200
                model_ids = {item["id"] for item in models_resp.json()["data"]}
                assert {"qwen35_35b_a3b", ep_a.id, ep_b.id}.issubset(model_ids)

                async def _send_one(i: int) -> None:
                    resp = await client.post(
                        f"{gw_url}/v1/chat/completions",
                        json={
                            "model": "qwen35_35b_a3b",
                            "messages": [{"role": "user", "content": f"Prompt #{i}: explain MoE."}],
                            "max_tokens": 16,
                            "stream": False,
                        },
                    )
                    assert resp.status_code == 200
                    ep_id = resp.headers["X-Custom-Infer-Endpoint-Id"]
                    impl_id = resp.headers["X-Custom-Infer-Impl-Id"]
                    assert resp.headers["X-Custom-Infer-Shadow-Triggered"] == "false"
                    if ep_id == ep_a.id:
                        assert impl_id == "vllm_stock"
                    elif ep_id == ep_b.id:
                        assert impl_id == "custom_a"
                    else:
                        pytest.fail(f"Unexpected endpoint routed: {ep_id}")
                    ep_counts[ep_id] += 1
                    impl_counts[impl_id] += 1

                await asyncio.gather(*(_send_one(i) for i in range(60)))

            assert ep_counts[ep_a.id] + ep_counts[ep_b.id] == 60
            # Binomial(60, 0.7): mean=42, std=3.55 -> [25, 55] is >4.5 sigma safe
            assert 25 <= ep_counts[ep_a.id] <= 55, f"Unexpected split counts: {ep_counts}"
            assert 5 <= ep_counts[ep_b.id] <= 35, f"Unexpected split counts: {ep_counts}"
            assert ep_counts[ep_a.id] > ep_counts[ep_b.id]
            assert impl_counts["vllm_stock"] == ep_counts[ep_a.id]
            assert impl_counts["custom_a"] == ep_counts[ep_b.id]

            # Both endpoints recorded telemetry in SQLite
            logs = store.list_request_logs(logical_model="qwen35_35b_a3b", limit=100)
            assert len(logs) == 60
            assert all(log.success and log.role == "primary" for log in logs)
    finally:
        store.close()


@pytest.mark.asyncio
async def test_non_blocking_async_shadowing_and_pair_telemetry(tmp_path: Path) -> None:
    store = ControlPlaneStore(tmp_path / "gw_shadow.db")
    router = GatewayRouter(store, enable_health_loop=False)

    # Fast primary (~2ms TTFT, ~0.07ms TPOT at scale=0.01)
    sim_fast_primary = create_simulator_app(
        impl_key="qwen35_35b_a3b/vllm_stock",
        ttft_ms=196.0,
        tpot_ms=6.94,
        speed_scale=0.01,
        jitter=0.0,
    )
    # Intentionally slow shadow: 500ms TTFT (50_000ms * 0.01 = 500ms)
    sim_slow_shadow = create_simulator_app(
        impl_key="qwen35_35b_a3b/custom_a",
        ttft_ms=50_000.0,
        tpot_ms=3.98,
        speed_scale=0.01,
        jitter=0.0,
    )
    gw_app = _build_gateway_app(router)

    try:
        async with (
            run_uvicorn_app(sim_fast_primary) as primary_url,
            run_uvicorn_app(sim_slow_shadow) as slow_shadow_url,
            run_uvicorn_app(gw_app) as gw_url,
        ):
            ep_primary = store.create_endpoint(
                EndpointCreate(
                    name="Primary Fast Stock",
                    logical_model="qwen35_35b_a3b",
                    impl_key="qwen35_35b_a3b/vllm_stock",
                    base_url=f"{primary_url}/v1",
                    status="healthy",
                    deploy_mode="simulator",
                )
            )
            ep_shadow = store.create_endpoint(
                EndpointCreate(
                    name="Slow Shadow Custom",
                    logical_model="qwen35_35b_a3b",
                    impl_key="qwen35_35b_a3b/custom_a",
                    base_url=f"{slow_shadow_url}/v1",
                    status="healthy",
                    deploy_mode="simulator",
                )
            )

            # 100/0 primary to ep_primary, 100% shadow to slow ep_shadow
            store.upsert_route_policy(
                "qwen35_35b_a3b",
                RoutePolicyUpdate(
                    splits=[
                        RouteSplitTarget(endpoint_id=ep_primary.id, weight_pct=100.0),
                        RouteSplitTarget(endpoint_id=ep_shadow.id, weight_pct=0.0),
                    ],
                    shadow=ShadowConfig(
                        enabled=True,
                        target_endpoint_id=ep_shadow.id,
                        sample_pct=100.0,
                        timeout_s=10.0,
                        max_in_flight=8,
                    ),
                ),
            )

            async with httpx.AsyncClient(timeout=15.0) as client:
                t0 = time.perf_counter()
                async with client.stream(
                    "POST",
                    f"{gw_url}/v1/chat/completions",
                    json={
                        "model": "qwen35_35b_a3b",
                        "messages": [{"role": "user", "content": "Explain CUDA GDN decode kernel."}],
                        "max_tokens": 20,
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    },
                ) as resp:
                    assert resp.status_code == 200
                    assert resp.headers["X-Custom-Infer-Endpoint-Id"] == ep_primary.id
                    assert resp.headers["X-Custom-Infer-Impl-Id"] == "vllm_stock"
                    assert resp.headers["X-Custom-Infer-Shadow-Triggered"] == "true"
                    trace_id = resp.headers["X-Custom-Infer-Trace-Id"]
                    chunks = [line async for line in resp.aiter_lines() if line.startswith("data:")]
                primary_elapsed_s = time.perf_counter() - t0

            # Primary MUST NOT be blocked by the 500ms slow shadow endpoint!
            assert primary_elapsed_s < 0.15, (
                f"Primary took {primary_elapsed_s:.3f}s; shadow appears to have blocked primary!"
            )
            assert len(chunks) >= 2

            # Now wait for background shadow task to finish and persist ShadowPair
            pair = await router.shadow_dispatcher.wait_for_pair(trace_id, timeout_s=5.0)
            assert pair is not None
            assert pair.trace_id == trace_id
            assert pair.logical_model == "qwen35_35b_a3b"
            assert pair.primary_endpoint_id == ep_primary.id
            assert pair.primary_impl_id == "vllm_stock"
            assert pair.shadow_endpoint_id == ep_shadow.id
            assert pair.shadow_impl_id == "custom_a"
            assert pair.primary_success is True
            assert pair.shadow_success is True
            assert pair.primary_ttft_ms is not None and pair.shadow_ttft_ms is not None
            assert pair.shadow_ttft_ms >= 400.0
            assert pair.primary_ttft_ms < 150.0
            assert pair.ttft_delta_ms == round(pair.shadow_ttft_ms - pair.primary_ttft_ms, 2)
            assert pair.ttft_delta_ms > 300.0
            assert pair.primary_tpot_ms is not None and pair.shadow_tpot_ms is not None
            assert pair.tpot_delta_ms == round(pair.shadow_tpot_ms - pair.primary_tpot_ms, 2)
            assert pair.shadow_latency_s >= 0.45
            assert pair.latency_delta_s == round(pair.shadow_latency_s - pair.primary_latency_s, 4)
            assert pair.primary_tokens > 0 and pair.shadow_tokens > 0
            assert pair.token_ratio is not None and pair.token_ratio > 0

            # Verify ShadowPair is persisted in SQLite & aggregated in ShadowAggregateStats
            persisted = store.get_shadow_pair(trace_id)
            assert persisted is not None
            assert persisted.trace_id == trace_id

            stats = store.get_shadow_stats("qwen35_35b_a3b")
            assert stats.logical_model == "qwen35_35b_a3b"
            assert stats.total_pairs == 1
            assert stats.primary_error_rate_pct == 0.0
            assert stats.shadow_error_rate_pct == 0.0
            assert stats.primary_ttft_p50_ms is not None
            assert stats.shadow_ttft_p50_ms is not None and stats.shadow_ttft_p50_ms >= 400.0
            assert stats.primary_tpot_mean_ms is not None
            assert stats.shadow_tpot_mean_ms is not None
            assert stats.ttft_delta_pct is not None and stats.ttft_delta_pct > 0
    finally:
        store.close()


@pytest.mark.asyncio
async def test_gateway_streaming_sse_and_non_streaming_proxy(tmp_path: Path) -> None:
    store = ControlPlaneStore(tmp_path / "gw_stream.db")
    router = GatewayRouter(store, enable_health_loop=False)

    sim_custom = create_simulator_app(
        impl_key="qwen35_35b_a3b/custom_a",
        speed_scale=0.01,
        jitter=0.0,
    )
    gw_app = _build_gateway_app(router)

    try:
        async with (
            run_uvicorn_app(sim_custom) as sim_url,
            run_uvicorn_app(gw_app) as gw_url,
        ):
            ep = store.create_endpoint(
                EndpointCreate(
                    name="Custom A",
                    logical_model="qwen35_35b_a3b",
                    impl_key="qwen35_35b_a3b/custom_a",
                    base_url=f"{sim_url}/v1",
                    status="healthy",
                    deploy_mode="simulator",
                )
            )

            async with httpx.AsyncClient(timeout=15.0) as client:
                # 1. Non-streaming OpenAI chat completion
                non_stream_resp = await client.post(
                    f"{gw_url}/v1/chat/completions",
                    json={
                        "model": "qwen35_35b_a3b",
                        "messages": [{"role": "user", "content": "Explain vLLM prefix caching."}],
                        "max_tokens": 32,
                        "stream": False,
                    },
                )
                assert non_stream_resp.status_code == 200
                ns_trace_id = non_stream_resp.headers["X-Custom-Infer-Trace-Id"]
                assert non_stream_resp.headers["X-Custom-Infer-Endpoint-Id"] == ep.id
                assert non_stream_resp.headers["X-Custom-Infer-Impl-Id"] == "custom_a"
                ns_payload = non_stream_resp.json()
                assert ns_payload["object"] == "chat.completion"
                assert ns_payload["choices"][0]["message"]["role"] == "assistant"
                assert len(ns_payload["choices"][0]["message"]["content"]) > 10
                assert ns_payload["usage"]["prompt_tokens"] > 0
                assert ns_payload["usage"]["completion_tokens"] > 0

                # 2. Streaming SSE OpenAI chat completion
                sse_deltas: list[str] = []
                saw_done = False
                usage_obj = None
                async with client.stream(
                    "POST",
                    f"{gw_url}/v1/chat/completions",
                    json={
                        "model": "qwen35_35b_a3b",
                        "messages": [{"role": "user", "content": "Explain shadow traffic routing."}],
                        "max_tokens": 32,
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    },
                ) as stream_resp:
                    assert stream_resp.status_code == 200
                    assert "text/event-stream" in stream_resp.headers.get("content-type", "").lower()
                    s_trace_id = stream_resp.headers["X-Custom-Infer-Trace-Id"]
                    assert stream_resp.headers["X-Custom-Infer-Endpoint-Id"] == ep.id
                    async for line in stream_resp.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        raw = line[5:].strip()
                        if raw == "[DONE]":
                            saw_done = True
                            break
                        frame = json.loads(raw)
                        assert frame["object"] == "chat.completion.chunk"
                        if frame.get("usage"):
                            usage_obj = frame["usage"]
                        choices = frame.get("choices") or []
                        if choices:
                            delta_text = choices[0].get("delta", {}).get("content", "")
                            if delta_text:
                                sse_deltas.append(delta_text)

                assert saw_done is True
                assert len("".join(sse_deltas)) > 10
                assert usage_obj is not None
                assert usage_obj["completion_tokens"] > 0

            # Give streaming finally block a tiny tick to finish persisting SQLite telemetry
            await asyncio.sleep(0.05)

            logs = store.list_request_logs(endpoint_id=ep.id, limit=20)
            by_trace = {log.trace_id: log for log in logs}
            assert ns_trace_id in by_trace
            assert s_trace_id in by_trace

            ns_log = by_trace[ns_trace_id]
            assert ns_log.success is True
            assert ns_log.stream is False
            assert ns_log.completion_tokens == ns_payload["usage"]["completion_tokens"]
            assert ns_log.output_tok_per_s is not None and ns_log.output_tok_per_s > 0
            assert ns_log.response_preview
            assert ns_log.response_content
            assert ns_log.served_model_id == ep.served_model_id
            assert ns_log.request_payload is not None
            assert ns_log.request_payload["max_tokens"] == 32

            s_log = by_trace[s_trace_id]
            assert s_log.success is True
            assert s_log.stream is True
            assert s_log.ttft_ms is not None and s_log.ttft_ms >= 0.0
            assert s_log.tpot_ms is not None and s_log.tpot_ms >= 0.0
            assert s_log.completion_tokens == usage_obj["completion_tokens"]
            assert s_log.output_tok_per_s is not None and s_log.output_tok_per_s > 0
            assert s_log.response_preview
            assert s_log.response_content == "".join(sse_deltas)
            assert s_log.served_model_id == ep.served_model_id
            assert s_log.request_payload is not None
            assert s_log.request_payload["stream"] is True
    finally:
        store.close()


def test_store_migrates_legacy_request_logs_table(tmp_path: Path) -> None:
    """Opening an older SQLite DB without payload columns migrates safely and preserves rows."""
    import sqlite3
    from custom_infer.core.schemas import RequestLog

    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE request_logs (
            id TEXT PRIMARY KEY,
            trace_id TEXT NOT NULL,
            logical_model TEXT NOT NULL,
            endpoint_id TEXT NOT NULL,
            endpoint_name TEXT NOT NULL,
            impl_id TEXT NOT NULL,
            role TEXT NOT NULL,
            success INTEGER NOT NULL,
            status_code INTEGER,
            error TEXT,
            stream INTEGER NOT NULL DEFAULT 0,
            ttft_ms REAL,
            tpot_ms REAL,
            latency_s REAL NOT NULL,
            prompt_tokens INTEGER NOT NULL DEFAULT 0,
            completion_tokens INTEGER NOT NULL DEFAULT 0,
            output_tok_per_s REAL,
            prompt_preview TEXT NOT NULL DEFAULT '',
            response_preview TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        INSERT INTO request_logs (
            id, trace_id, logical_model, endpoint_id, endpoint_name, impl_id,
            role, success, status_code, error, stream, ttft_ms, tpot_ms,
            latency_s, prompt_tokens, completion_tokens, output_tok_per_s,
            prompt_preview, response_preview, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "req_legacy1",
            "tr_legacy1",
            "qwen35_35b_a3b",
            "ep_1",
            "Legacy EP",
            "custom_a",
            "primary",
            1,
            200,
            None,
            1,
            120.0,
            3.5,
            0.4,
            15,
            48,
            120.0,
            "Legacy prompt",
            "Legacy preview output",
            "2026-01-01T00:00:00+00:00",
        ),
    )
    conn.commit()
    conn.close()

    store = ControlPlaneStore(db_path)
    try:
        # Insert a rich new record alongside the legacy row
        store.record_request_log(
            RequestLog(
                id="req_new1",
                trace_id="tr_new1",
                logical_model="qwen35_35b_a3b",
                endpoint_id="ep_1",
                endpoint_name="Legacy EP",
                impl_id="custom_a",
                served_model_id="Qwen/Qwen3.5-35B-A3B-GPTQ-Int4",
                finish_reason="stop",
                prompt_preview="New prompt",
                response_preview="New full response",
                request_payload={"model": "Qwen/Qwen3.5-35B-A3B-GPTQ-Int4", "max_tokens": 128},
                response_content="New full response content beyond preview.",
                reasoning_content="Step 1: analyze",
                created_at="2026-01-02T00:00:00+00:00",
            )
        )
        logs = store.list_request_logs(limit=10)
        assert len(logs) == 2
        by_id = {r.id: r for r in logs}
        assert by_id["req_legacy1"].prompt_preview == "Legacy prompt"
        assert by_id["req_legacy1"].response_preview == "Legacy preview output"
        assert by_id["req_legacy1"].request_payload is None
        assert by_id["req_legacy1"].response_content == ""

        assert by_id["req_new1"].served_model_id == "Qwen/Qwen3.5-35B-A3B-GPTQ-Int4"
        assert by_id["req_new1"].finish_reason == "stop"
        assert by_id["req_new1"].request_payload == {
            "model": "Qwen/Qwen3.5-35B-A3B-GPTQ-Int4",
            "max_tokens": 128,
        }
        assert by_id["req_new1"].response_content == "New full response content beyond preview."
        assert by_id["req_new1"].reasoning_content == "Step 1: analyze"
    finally:
        store.close()
