"""End-to-end tests for the Starlette control plane REST API, Gateway, Playground, and Simulator deploy."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import os
from pathlib import Path
import socket
import time
from typing import AsyncIterator

import httpx
import pytest
from starlette.applications import Starlette
import uvicorn

from custom_infer.control_plane.app import create_app


@asynccontextmanager
async def run_uvicorn_app(app: Starlette) -> AsyncIterator[str]:
    """Run the Starlette ASGI app on an OS-assigned ephemeral localhost port with full lifespan."""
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
                raise RuntimeError(f"Control plane server failed to start: {exc}")
            await asyncio.sleep(0.01)
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        try:
            await asyncio.wait_for(task, timeout=8.0)
        except asyncio.TimeoutError:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        sock.close()


def _is_pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


@pytest.mark.asyncio
async def test_control_plane_full_e2e_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Ensure spawned simulator subprocesses run at 100x speed
    monkeypatch.setenv("CUSTOM_INFER_SIM_SCALE", "0.01")

    db_path = tmp_path / "cp.db"
    app = create_app(
        db_path=db_path,
        sim_mode=False,
        enable_health_loop=False,
        import_benchmarks=True,
    )

    spawned_pids: list[int] = []

    async with run_uvicorn_app(app) as base_url:
        async with httpx.AsyncClient(base_url=base_url, timeout=20.0) as client:
            # 1. Health, implementations, and models overview
            health_resp = await client.get("/api/health")
            assert health_resp.status_code == 200
            health = health_resp.json()
            assert health["status"] == "ok"
            assert health["sim_mode"] is False
            assert health["endpoints_count"] == 0

            impls_resp = await client.get("/api/implementations")
            assert impls_resp.status_code == 200
            impl_keys = {item["key"] for item in impls_resp.json()}
            assert "qwen35_35b_a3b/vllm_stock" in impl_keys
            assert "qwen35_35b_a3b/custom_a" in impl_keys

            models_resp = await client.get("/api/models")
            assert models_resp.status_code == 200
            models = models_resp.json()
            assert any(m["logical_model"] == "qwen35_35b_a3b" for m in models)

            # 2. Historical benchmarks auto-imported & ad-hoc compare endpoint
            lt_list_resp = await client.get("/api/load-tests")
            assert lt_list_resp.status_code == 200
            lt_runs = lt_list_resp.json()
            run_ids = {r["id"] for r in lt_runs}
            assert "hist_exp00_stock_prompts_warm" in run_ids
            assert "hist_exp01_apples_to_apples_v2_fp16_mtp" in run_ids

            cmp_resp = await client.post(
                "/api/load-tests/compare",
                json={
                    "baseline_id": "hist_exp00_stock_prompts_warm",
                    "candidate_id": "hist_exp01_apples_to_apples_v2_fp16_mtp",
                },
            )
            assert cmp_resp.status_code == 200
            cmp_data = cmp_resp.json()
            assert cmp_data["overall"]["overlapping_levels"] == 4
            assert cmp_data["overall"]["mean_out_tps_delta_pct"] > 39.0

            # 3. Endpoint CRUD + on-demand health check
            create_ep_resp = await client.post(
                "/api/endpoints",
                json={
                    "name": "Temp External Endpoint",
                    "logical_model": "qwen35_35b_a3b",
                    "impl_key": "qwen35_35b_a3b/vllm_stock",
                    "base_url": "http://127.0.0.1:1/v1",
                    "deploy_mode": "external",
                },
            )
            assert create_ep_resp.status_code == 201
            temp_ep = create_ep_resp.json()
            temp_ep_id = temp_ep["id"]
            assert temp_ep["name"] == "Temp External Endpoint"
            assert temp_ep["status"] == "unreachable"

            patch_resp = await client.patch(
                f"/api/endpoints/{temp_ep_id}",
                json={"name": "Renamed External Endpoint"},
            )
            assert patch_resp.status_code == 200
            assert patch_resp.json()["name"] == "Renamed External Endpoint"

            ep_health_resp = await client.post(f"/api/endpoints/{temp_ep_id}/health")
            assert ep_health_resp.status_code == 200
            assert ep_health_resp.json()["status"] == "unreachable"
            assert ep_health_resp.json()["last_health_check"] is not None

            del_resp = await client.delete(f"/api/endpoints/{temp_ep_id}")
            assert del_resp.status_code == 200
            assert del_resp.json() == {"deleted": True}

            # Verify deleted endpoint returns 404 on subsequent PATCH
            missing_resp = await client.patch(
                f"/api/endpoints/{temp_ep_id}", json={"name": "Ghost"}
            )
            assert missing_resp.status_code == 404

            # 4. Boot calibrated simulator pair via POST /api/deploy/sim-pair
            sim_pair_resp = await client.post("/api/deploy/sim-pair")
            assert sim_pair_resp.status_code == 200
            sim_endpoints = sim_pair_resp.json()["endpoints"]
            assert len(sim_endpoints) == 2

            by_impl = {ep["impl_id"]: ep for ep in sim_endpoints}
            assert "vllm_stock" in by_impl and "custom_a" in by_impl
            stock_ep = by_impl["vllm_stock"]
            custom_ep = by_impl["custom_a"]
            assert stock_ep["status"] == "healthy"
            assert custom_ep["status"] == "healthy"
            assert stock_ep["managed"] is True and custom_ep["managed"] is True

            for ep in sim_endpoints:
                pid = ep.get("metadata", {}).get("pid")
                assert isinstance(pid, int) and pid > 0
                assert _is_pid_alive(pid)
                spawned_pids.append(pid)

            # Verify on-demand health check succeeds against a live simulator endpoint
            live_health_resp = await client.post(f"/api/endpoints/{custom_ep['id']}/health")
            assert live_health_resp.status_code == 200
            assert live_health_resp.json()["status"] == "healthy"

            # 5. Route policy validation (422 on invalid sum, 200 on valid split + shadow)
            bad_route_resp = await client.put(
                "/api/routes/qwen35_35b_a3b",
                json={
                    "splits": [
                        {"endpoint_id": stock_ep["id"], "weight_pct": 60.0},
                        {"endpoint_id": custom_ep["id"], "weight_pct": 25.0},
                    ],
                    "shadow": {"enabled": False},
                },
            )
            assert bad_route_resp.status_code == 422

            good_route_resp = await client.put(
                "/api/routes/qwen35_35b_a3b",
                json={
                    "splits": [
                        {"endpoint_id": stock_ep["id"], "weight_pct": 100.0},
                        {"endpoint_id": custom_ep["id"], "weight_pct": 0.0},
                    ],
                    "shadow": {
                        "enabled": True,
                        "target_endpoint_id": custom_ep["id"],
                        "sample_pct": 100.0,
                        "timeout_s": 10.0,
                        "max_in_flight": 8,
                    },
                },
            )
            assert good_route_resp.status_code == 200
            policy = good_route_resp.json()
            assert policy["logical_model"] == "qwen35_35b_a3b"
            assert policy["shadow"]["enabled"] is True
            assert policy["shadow"]["target_endpoint_id"] == custom_ep["id"]

            # 6. Playground returning primary + paired shadow response
            pg_resp = await client.post(
                "/api/playground",
                json={
                    "logical_model": "qwen35_35b_a3b",
                    "prompt": "Explain how fused CUDA kernels speed up Qwen3.5 decode.",
                    "max_tokens": 40,
                    "enable_thinking": False,
                    "wait_for_shadow_s": 5.0,
                },
            )
            assert pg_resp.status_code == 200
            pg = pg_resp.json()
            assert pg["primary_endpoint_id"] == stock_ep["id"]
            assert pg["primary_impl_id"] == "vllm_stock"
            assert len(pg["content"]) > 10
            assert pg["completion_tokens"] > 0
            assert pg["shadow_triggered"] is True
            assert pg["shadow_pair"] is not None
            assert pg["shadow_pair"]["trace_id"] == pg["trace_id"]
            assert pg["shadow_pair"]["primary_impl_id"] == "vllm_stock"
            assert pg["shadow_pair"]["shadow_impl_id"] == "custom_a"
            assert pg["shadow_pair"]["primary_success"] is True
            assert pg["shadow_pair"]["shadow_success"] is True

            # Verify telemetry endpoints reflect the playground primary + shadow execution
            reqs_resp = await client.get("/api/requests?logical_model=qwen35_35b_a3b&limit=20")
            assert reqs_resp.status_code == 200
            roles = {r["role"] for r in reqs_resp.json()}
            assert {"primary", "shadow"}.issubset(roles)

            pairs_resp = await client.get("/api/shadow-pairs?logical_model=qwen35_35b_a3b")
            assert pairs_resp.status_code == 200
            assert any(p["trace_id"] == pg["trace_id"] for p in pairs_resp.json())

            stats_resp = await client.get("/api/shadow-stats/qwen35_35b_a3b")
            assert stats_resp.status_code == 200
            assert stats_resp.json()["total_pairs"] >= 1

            # Verify OpenAI-compatible /v1/models reflects the deployed endpoints
            v1_models_resp = await client.get("/v1/models")
            assert v1_models_resp.status_code == 200
            v1_ids = {m["id"] for m in v1_models_resp.json()["data"]}
            assert {"qwen35_35b_a3b", stock_ep["id"], custom_ep["id"]}.issubset(v1_ids)

            # 7. Run a fast A/B load test via POST /api/load-tests and poll to completion
            start_lt_resp = await client.post(
                "/api/load-tests",
                json={
                    "name": "E2E Sim A/B",
                    "mode": "ab",
                    "logical_model": "qwen35_35b_a3b",
                    "endpoint_a_id": stock_ep["id"],
                    "endpoint_b_id": custom_ep["id"],
                    "concurrency_levels": [1, 4],
                    "requests_per_level": 4,
                    "max_tokens": 192,
                    "prompt_profile": "short",
                    "warmup": 0,
                    "seed": 42,
                },
            )
            assert start_lt_resp.status_code == 201
            lt_id = start_lt_resp.json()["id"]

            deadline = time.monotonic() + 20.0
            final_lt = None
            while time.monotonic() < deadline:
                poll_resp = await client.get(f"/api/load-tests/{lt_id}")
                assert poll_resp.status_code == 200
                final_lt = poll_resp.json()
                if final_lt["status"] in ("completed", "failed", "cancelled"):
                    break
                await asyncio.sleep(0.05)

            assert final_lt is not None
            assert final_lt["status"] == "completed", f"Load test did not complete: {final_lt}"
            assert final_lt["progress_pct"] == 100.0
            assert "a" in final_lt["results"] and "b" in final_lt["results"]
            assert final_lt["comparison"] is not None
            assert final_lt["comparison"]["overall"]["overlapping_levels"] == 2
            assert final_lt["comparison"]["overall"]["mean_out_tps_delta_pct"] > 0.0
            assert final_lt["comparison"]["overall"]["mean_tpot_speedup_x"] > 1.1

            # Delete the temporary A/B load test run
            del_lt_resp = await client.delete(f"/api/load-tests/{lt_id}")
            assert del_lt_resp.status_code == 200
            assert del_lt_resp.json() == {"deleted": True}

    # 8. After lifespan shutdown, verify zero leaked simulator subprocesses!
    assert len(spawned_pids) == 2
    for pid in spawned_pids:
        # Allow a tiny grace window for OS process reaping
        for _ in range(20):
            if not _is_pid_alive(pid):
                break
            await asyncio.sleep(0.05)
        assert not _is_pid_alive(pid), f"Simulator subprocess PID {pid} leaked after shutdown!"
