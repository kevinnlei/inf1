"""QA regression tests for real-vs-simulator isolation, in-progress deploy lifecycle, and Colab status."""

from __future__ import annotations

import asyncio
from pathlib import Path
import httpx
import pytest

from custom_infer.control_plane.app import create_app
from custom_infer.core.schemas import (
    ColabRuntimeInfo,
    ColabStatusResponse,
    DeployJob,
    DeployRequest,
    EndpointCreate,
)
from custom_infer.core.store import ControlPlaneStore
from custom_infer.deploy.manager import DeploymentManager
from custom_infer.gateway.health import HealthMonitor
from contextlib import asynccontextmanager
import socket
import uvicorn


@asynccontextmanager
async def run_uvicorn_app(app):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    sock.listen(128)
    port = sock.getsockname()[1]
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    task = asyncio.create_task(server.serve(sockets=[sock]))
    try:
        while not server.started and not task.done():
            await asyncio.sleep(0.02)
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        await task
        sock.close()


@pytest.mark.asyncio
async def test_real_mode_purges_stale_simulators_on_startup(tmp_path: Path) -> None:
    """Booting without --sim must NEVER leave dead simulator endpoints showing as healthy."""
    db_path = tmp_path / "real.db"
    store = ControlPlaneStore(db_path)
    store.create_endpoint(
        EndpointCreate(
            name="Stale Fake A100 Simulator",
            logical_model="qwen35_35b_a3b",
            impl_key="qwen35_35b_a3b/vllm_stock",
            served_model_id="Qwen/Qwen3.5-35B-A3B-GPTQ-Int4",
            backend_type="vllm-stock",
            hardware_target="a100_40gb",
            base_url="http://127.0.0.1:18999/v1",
            status="healthy",
            managed=True,
            deploy_mode="simulator",
            metadata={"pid": 99999999},
        )
    )
    store.close()

    app = create_app(
        db_path=db_path,
        sim_mode=False,
        enable_health_loop=False,
        import_benchmarks=False,
    )
    async with run_uvicorn_app(app) as base_url:
        async with httpx.AsyncClient(base_url=base_url, timeout=10.0) as client:
            health = (await client.get("/api/health")).json()
            assert health["sim_mode"] is False
            assert health["endpoints_count"] == 0
            assert health["real_endpoints_count"] == 0
            assert health["simulator_endpoints_count"] == 0

            eps = (await client.get("/api/endpoints")).json()
            assert eps == []


@pytest.mark.asyncio
async def test_health_monitor_does_not_clobber_in_progress_starting_endpoint(tmp_path: Path) -> None:
    """While a deploy job is running, HealthMonitor must keep the endpoint in 'starting' state."""
    store = ControlPlaneStore(tmp_path / "hm.db")
    try:
        job = DeployJob(
            impl_key="qwen35_35b_a3b/custom_a",
            hardware_target="a100_40gb",
            deploy_mode="colab",
            status="running",
            logs=["Compiling CUDA kernels..."],
        )
        store.save_deploy_job(job)

        ep = store.create_endpoint(
            EndpointCreate(
                name="custom_a-colab",
                logical_model="qwen35_35b_a3b",
                impl_key="qwen35_35b_a3b/custom_a",
                served_model_id="Qwen/Qwen3.5-35B-A3B-GPTQ-Int4",
                hardware_target="a100_40gb",
                base_url="http://127.0.0.1:18998/v1",
                status="starting",
                managed=True,
                deploy_mode="colab",
                metadata={"deploy_job_id": job.id, "progress_stage": "Compiling CUDA kernels..."},
            )
        )

        monitor = HealthMonitor(store=store, client=None)
        await monitor.check_all()

        still_starting = store.get_endpoint(ep.id, include_metrics=False)
        assert still_starting is not None
        assert still_starting.status == "starting"

        # Once the deploy job finishes/fails, check_all probes it normally
        job.status = "failed"
        store.save_deploy_job(job)
        await monitor.check_all()

        now_unreachable = store.get_endpoint(ep.id, include_metrics=False)
        assert now_unreachable is not None
        assert now_unreachable.status == "unreachable"
    finally:
        store.close()


@pytest.mark.asyncio
async def test_deploy_creates_immediate_starting_endpoint_and_stop_sims_purges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """POST /api/deploy immediately creates a 'starting' endpoint and POST /api/deploy/stop-sims purges sims."""
    monkeypatch.setenv("CUSTOM_INFER_SIM_SCALE", "0.01")
    app = create_app(
        db_path=tmp_path / "deploy_qa.db",
        sim_mode=False,
        enable_health_loop=False,
        import_benchmarks=False,
    )
    async with run_uvicorn_app(app) as base_url:
        async with httpx.AsyncClient(base_url=base_url, timeout=15.0) as client:
            # 1. Colab status endpoint responds with structured payload
            colab_resp = await client.get("/api/colab/status")
            assert colab_resp.status_code == 200
            colab_json = colab_resp.json()
            assert "authenticated" in colab_json
            assert isinstance(colab_json["active_runtimes"], list)

            # 2. Deploy a simulator -> immediately creates endpoint linked to job.endpoint_id
            dep_resp = await client.post(
                "/api/deploy",
                json={
                    "impl_key": "qwen35_35b_a3b/custom_a",
                    "hardware_target": "a100_40gb",
                    "deploy_mode": "simulator",
                },
            )
            assert dep_resp.status_code == 201
            job = dep_resp.json()
            assert job["endpoint_id"] is not None

            # Wait until job reaches succeeded
            for _ in range(50):
                cur_job = (await client.get(f"/api/deploy/jobs/{job['id']}")).json()
                if cur_job["status"] in ("succeeded", "failed"):
                    break
                await asyncio.sleep(0.1)
            assert cur_job["status"] == "succeeded"

            eps = (await client.get("/api/endpoints")).json()
            assert len(eps) == 1
            assert eps[0]["name"].startswith("[MOCK SIM]")
            assert "local_mock" in eps[0]["hardware_target"]
            assert eps[0]["status"] == "healthy"

            # 3. Purge simulators returns fleet to 0 endpoints
            purge_resp = await client.post("/api/deploy/stop-sims")
            assert purge_resp.status_code == 200
            assert purge_resp.json()["purged"] == 1
            assert (await client.get("/api/endpoints")).json() == []


@pytest.mark.asyncio
async def test_colab_strict_one_model_per_gpu_and_a100_80gb_profile_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Strict 1-to-1 Colab GPU lock blocks duplicate assignment, rejects 24GB L4 for 35B, and matches A100 HIGH_RAM -> a100_80gb."""
    store = ControlPlaneStore(tmp_path / "hw_lock.db")
    try:
        mgr = DeploymentManager(store=store)

        async def fake_colab_status() -> ColabStatusResponse:
            owners = mgr._active_colab_runtime_owners()
            rts = [
                ColabRuntimeInfo(
                    endpoint="gpu-a100-hm-test",
                    accelerator="A100",
                    machine_shape="HIGH_RAM",
                    variant="GPU",
                ),
                ColabRuntimeInfo(
                    endpoint="gpu-a100-s-test",
                    accelerator="A100",
                    machine_shape="STANDARD",
                    variant="GPU",
                ),
                ColabRuntimeInfo(
                    endpoint="gpu-l4-s-test",
                    accelerator="L4",
                    machine_shape="STANDARD",
                    variant="GPU",
                ),
            ]
            for r in rts:
                if r.endpoint in owners:
                    r.assigned_endpoint_id = owners[r.endpoint].id
                    r.assigned_endpoint_name = owners[r.endpoint].name
                    r.assigned_endpoint_status = owners[r.endpoint].status
            return ColabStatusResponse(cli_installed=True, authenticated=True, active_runtimes=rts)

        async def noop_deploy_colab(job, req, impl_meta, port, endpoint_id) -> None:
            await asyncio.sleep(0.01)

        monkeypatch.setattr(mgr, "get_colab_status", fake_colab_status)
        monkeypatch.setattr(mgr, "_deploy_colab", noop_deploy_colab)

        # 1. 24GB L4 is rejected for 35B
        with pytest.raises(ValueError, match="<=24 GB VRAM"):
            await mgr.start_deploy(
                DeployRequest(
                    impl_key="qwen35_35b_a3b/custom_a",
                    deploy_mode="colab",
                    colab_runtime_endpoint="gpu-l4-s-test",
                )
            )

        # 2. Deploy custom_a to A100 HIGH_RAM -> auto-selects a100_80gb profile & locks GPU
        job1 = await mgr.start_deploy(
            DeployRequest(
                impl_key="qwen35_35b_a3b/custom_a",
                deploy_mode="colab",
                hardware_target="a100_40gb",
                colab_runtime_endpoint="gpu-a100-hm-test",
            )
        )
        assert job1.hardware_target == "a100_80gb"
        ep1 = store.get_endpoint(job1.endpoint_id or "", include_metrics=False)
        assert ep1 is not None
        assert ep1.hardware_target == "a100_80gb"
        assert ep1.metadata.get("colab_runtime_endpoint") == "gpu-a100-hm-test"

        # 3. Attempting to deploy a second model to the same A100 HIGH_RAM is rejected
        with pytest.raises(ValueError, match="already taken"):
            await mgr.start_deploy(
                DeployRequest(
                    impl_key="qwen35_35b_a3b/vllm_stock",
                    deploy_mode="colab",
                    colab_runtime_endpoint="gpu-a100-hm-test",
                )
            )

        # 4. Auto-select picks the remaining untaken A100 STANDARD (a100_40gb)
        job2 = await mgr.start_deploy(
            DeployRequest(
                impl_key="qwen35_35b_a3b/vllm_stock",
                deploy_mode="colab",
            )
        )
        assert job2.hardware_target == "a100_40gb"
        ep2 = store.get_endpoint(job2.endpoint_id or "", include_metrics=False)
        assert ep2 is not None
        assert ep2.metadata.get("colab_runtime_endpoint") == "gpu-a100-s-test"

        # 5. With both A100s taken (and only 24GB L4 left), a 3rd deploy is rejected
        with pytest.raises(ValueError, match="<=24 GB VRAM"):
            await mgr.start_deploy(
                DeployRequest(
                    impl_key="qwen35_35b_a3b/custom_a",
                    deploy_mode="colab",
                )
            )
    finally:
        await mgr.shutdown()
        store.close()

