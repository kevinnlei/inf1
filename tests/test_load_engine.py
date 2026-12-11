"""Tests for benchmark comparison math and LoadTestManager (single, A/B, gateway, historical compare)."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
import socket
from typing import AsyncIterator

import pytest
from starlette.applications import Starlette
from starlette.routing import Route
import uvicorn

from custom_infer.bench.compare import compute_comparison
from custom_infer.bench.runner import LoadTestManager
from custom_infer.core.schemas import (
    EndpointCreate,
    LoadTestConfig,
    RoutePolicyUpdate,
    RouteSplitTarget,
    ShadowConfig,
)
from custom_infer.core.store import ControlPlaneStore
from custom_infer.deploy.simulator import create_simulator_app
from custom_infer.gateway.router import GatewayRouter
from custom_infer.hardware import find_repo_root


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


def test_compute_comparison_on_real_a100_benchmarks() -> None:
    repo_root = find_repo_root()
    base_path = repo_root / "benchmarks" / "exp00_stock_prompts_warm.json"
    cand_path = repo_root / "benchmarks" / "exp01_apples_to_apples_v2_fp16_mtp.json"
    assert base_path.is_file(), f"Missing benchmark file: {base_path}"
    assert cand_path.is_file(), f"Missing benchmark file: {cand_path}"

    base_report = json.loads(base_path.read_text(encoding="utf-8"))
    cand_report = json.loads(cand_path.read_text(encoding="utf-8"))

    comp = compute_comparison(
        base_report,
        cand_report,
        baseline_id="exp00_stock_prompts_warm",
        baseline_label="A100 Stock vLLM",
        candidate_id="exp01_apples_to_apples_v2_fp16_mtp",
        candidate_label="A100 Custom SM80 (custom_a)",
    )

    assert comp.baseline_id == "exp00_stock_prompts_warm"
    assert comp.candidate_id == "exp01_apples_to_apples_v2_fp16_mtp"
    assert comp.overall["overlapping_levels"] == 4

    by_conc = {row["concurrency"]: row for row in comp.rows}
    assert list(by_conc.keys()) == [1, 4, 8, 16]

    # Real A100 benchmarks show +39% to +60% output tok/s gain across C=1, 4, 8, 16
    assert 55.0 <= by_conc[1]["out_tps_delta_pct"] <= 65.0
    assert 44.0 <= by_conc[4]["out_tps_delta_pct"] <= 53.0
    assert 38.0 <= by_conc[8]["out_tps_delta_pct"] <= 46.0
    assert 36.0 <= by_conc[16]["out_tps_delta_pct"] <= 44.0

    for conc in (1, 4, 8, 16):
        row = by_conc[conc]
        assert row["cand_out_tps"] > row["base_out_tps"]
        assert row["cand_tpot_ms"] < row["base_tpot_ms"]
        assert row["tpot_speedup_x"] > 1.4
        assert row["base_error_rate_pct"] == 0.0
        assert row["cand_error_rate_pct"] == 0.0

    assert 40.0 <= comp.overall["mean_out_tps_delta_pct"] <= 55.0
    assert comp.overall["mean_tpot_speedup_x"] > 1.5
    assert "faster throughput" in comp.overall["verdict"]


def test_compare_runs_across_imported_historical_benchmarks(tmp_path: Path) -> None:
    store = ControlPlaneStore(tmp_path / "hist.db")
    try:
        imported_count = store.import_benchmark_jsons()
        assert imported_count >= 2
        # Importing a second time must be idempotent
        assert store.import_benchmark_jsons() == 0

        manager = LoadTestManager(store)
        comp = manager.compare_runs(
            "hist_exp00_stock_prompts_warm",
            "hist_exp01_apples_to_apples_v2_fp16_mtp",
        )
        assert comp.overall["overlapping_levels"] == 4
        assert comp.overall["mean_out_tps_delta_pct"] > 39.0
        assert comp.overall["peak_cand_out_tps"] > comp.overall["peak_base_out_tps"]
    finally:
        store.close()


@pytest.mark.asyncio
async def test_load_test_manager_single_ab_and_gateway_modes(tmp_path: Path) -> None:
    store = ControlPlaneStore(tmp_path / "load_engine.db")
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

    events: list[tuple[str, dict]] = []

    class _RecorderBus:
        def publish(self, event: str, data: dict) -> None:
            events.append((event, data))

    try:
        async with (
            run_uvicorn_app(sim_stock) as stock_url,
            run_uvicorn_app(sim_custom) as custom_url,
            run_uvicorn_app(gw_app) as gw_url,
        ):
            ep_stock = store.create_endpoint(
                EndpointCreate(
                    name="Stock Baseline",
                    logical_model="qwen35_35b_a3b",
                    impl_key="qwen35_35b_a3b/vllm_stock",
                    base_url=f"{stock_url}/v1",
                    status="healthy",
                    deploy_mode="simulator",
                )
            )
            ep_custom = store.create_endpoint(
                EndpointCreate(
                    name="Custom SM80",
                    logical_model="qwen35_35b_a3b",
                    impl_key="qwen35_35b_a3b/custom_a",
                    base_url=f"{custom_url}/v1",
                    status="healthy",
                    deploy_mode="simulator",
                )
            )

            manager = LoadTestManager(
                store,
                gateway_base_url=f"{gw_url}/v1",
                event_bus=_RecorderBus(),
            )

            # 1. Single-endpoint mode
            single_run = await manager.run_sync(
                LoadTestConfig(
                    name="Single Stock Test",
                    mode="single",
                    logical_model="qwen35_35b_a3b",
                    endpoint_a_id=ep_stock.id,
                    concurrency_levels=[1, 4],
                    requests_per_level=4,
                    max_tokens=48,
                    prompt_profile="short",
                    warmup=0,
                    seed=7,
                )
            )
            assert single_run.status == "completed"
            assert single_run.progress_pct == 100.0
            assert "a" in single_run.results
            assert len(single_run.results["a"]["runs"]) == 2
            for level_run in single_run.results["a"]["runs"]:
                assert level_run["summary"]["completed"] == 4
                assert level_run["summary"]["failed"] == 0
                assert level_run["summary"]["output_tok_per_s"] > 0

            # 2. A/B mode with identical seeded prompts (custom_a must beat vllm_stock)
            ab_run = await manager.run_sync(
                LoadTestConfig(
                    name="AB Stock vs Custom",
                    mode="ab",
                    logical_model="qwen35_35b_a3b",
                    endpoint_a_id=ep_stock.id,
                    endpoint_b_id=ep_custom.id,
                    concurrency_levels=[1, 4],
                    requests_per_level=4,
                    max_tokens=192,
                    prompt_profile="short",
                    warmup=1,
                    seed=99,
                )
            )
            assert ab_run.status == "completed"
            assert "a" in ab_run.results and "b" in ab_run.results
            assert ab_run.comparison is not None

            # Verify identical seeded prompt IDs across both sides for every concurrency level
            runs_a = ab_run.results["a"]["runs"]
            runs_b = ab_run.results["b"]["runs"]
            assert len(runs_a) == len(runs_b) == 2
            for ra, rb in zip(runs_a, runs_b):
                prompt_ids_a = [r["prompt_id"] for r in ra["requests"]]
                prompt_ids_b = [r["prompt_id"] for r in rb["requests"]]
                assert prompt_ids_a == prompt_ids_b

            # Verify custom_a outperforms vllm_stock on output tok/s and TPOT
            comp = ab_run.comparison
            assert comp["overall"]["overlapping_levels"] == 2
            assert comp["overall"]["mean_out_tps_delta_pct"] > 0.0
            assert comp["overall"]["mean_tpot_speedup_x"] > 1.1
            for row in comp["rows"]:
                assert row["cand_out_tps"] > row["base_out_tps"], f"Expected custom_a > stock: {row}"
                assert row["cand_tpot_ms"] < row["base_tpot_ms"], f"Expected custom_a TPOT < stock: {row}"

            # Also verify compare_runs(ab_run.id, ab_run.id) compares side A vs side B
            self_comp = manager.compare_runs(ab_run.id, ab_run.id)
            assert self_comp.overall["overlapping_levels"] == 2
            assert self_comp.overall["mean_out_tps_delta_pct"] > 0.0

            # 3. Gateway mode with 70/30 split + 100% shadow to custom_a
            store.upsert_route_policy(
                "qwen35_35b_a3b",
                RoutePolicyUpdate(
                    splits=[
                        RouteSplitTarget(endpoint_id=ep_stock.id, weight_pct=70.0),
                        RouteSplitTarget(endpoint_id=ep_custom.id, weight_pct=30.0),
                    ],
                    shadow=ShadowConfig(
                        enabled=True,
                        target_endpoint_id=ep_custom.id,
                        sample_pct=100.0,
                        timeout_s=10.0,
                        max_in_flight=16,
                    ),
                ),
            )

            gw_run = await manager.run_sync(
                LoadTestConfig(
                    name="Gateway Split+Shadow Load Test",
                    mode="gateway",
                    logical_model="qwen35_35b_a3b",
                    concurrency_levels=[4],
                    requests_per_level=30,
                    max_tokens=32,
                    prompt_profile="short",
                    warmup=0,
                    seed=123,
                )
            )
            assert gw_run.status == "completed"
            routing = gw_run.results["gateway_routing"]
            routed_counts = routing["routed_counts"]
            assert sum(routed_counts.values()) == 30
            assert ep_stock.id in routed_counts and ep_custom.id in routed_counts
            assert routed_counts[ep_stock.id] > 0 and routed_counts[ep_custom.id] > 0
            assert routing["routed_impl_counts"]["vllm_stock"] == routed_counts[ep_stock.id]
            assert routing["routed_impl_counts"]["custom_a"] == routed_counts[ep_custom.id]
            # Every request routed to stock triggers a shadow to custom_a
            assert routing["shadow_triggered"] == routed_counts[ep_stock.id]

            # Shadow stats are attached and reflect recorded pairs
            shadow_stats = gw_run.results["shadow_stats"]
            assert shadow_stats["logical_model"] == "qwen35_35b_a3b"
            assert shadow_stats["total_pairs"] >= 1

            # Verify progress & completion events were published
            event_names = {ev for ev, _ in events}
            assert "load_test_progress" in event_names
            assert "load_test_completed" in event_names

            await manager.shutdown()
    finally:
        store.close()
