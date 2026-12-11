"""Deployment lifecycle manager for local calibrated simulators and Colab GPU runtimes."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import inspect
import os
from pathlib import Path
import socket
import sys
import time
from typing import Any
from urllib.parse import urlparse

import httpx

from custom_infer.core.schemas import (
    ColabRuntimeInfo,
    ColabStatusResponse,
    DeployJob,
    DeployRequest,
    Endpoint,
    EndpointCreate,
    EndpointUpdate,
    RoutePolicyUpdate,
    RouteSplitTarget,
    ShadowConfig,
    utc_now_iso,
)
from custom_infer.core.store import ControlPlaneStore
from custom_infer.deploy.simulator import resolve_default_sim_profile
from custom_infer.hardware import find_repo_root


@dataclass(frozen=True)
class _ResolvedImplMeta:
    impl_key: str
    logical_model: str
    impl_id: str
    display_name: str
    served_model_id: str
    backend_type: str
    sim_profile: dict[str, float]


def _infer_backend_type(impl_id: str, deploy_mode: str) -> str:
    lower = impl_id.lower()
    if "stock" in lower or "baseline" in lower:
        return "vllm-stock"
    if "custom" in lower:
        return "vllm-custom"
    return "simulator" if deploy_mode == "simulator" else "vllm"


def _extract_port(base_url: str) -> int | None:
    try:
        parsed = urlparse(base_url)
        if parsed.port is not None:
            return int(parsed.port)
    except Exception:
        return None
    return None


def _is_port_available(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((host, port))
            return True
        except OSError:
            return False


class DeploymentManager:
    """Manages spawning, health-checking, and stopping simulator & Colab endpoints."""

    def __init__(self, store: ControlPlaneStore, event_bus: Any | None = None) -> None:
        self.store = store
        self.event_bus = event_bus
        self.repo_root: Path = find_repo_root()
        self._processes: dict[str, asyncio.subprocess.Process] = {}
        self._drain_tasks: dict[str, asyncio.Task[None]] = {}
        self._job_tasks: set[asyncio.Task[None]] = set()
        self._reserved_ports: set[int] = set()
        self._last_log_flush: dict[str, float] = {}

    # ------------------------------------------------------------------
    # Event Bus & Implementation Resolution Helpers
    # ------------------------------------------------------------------

    async def _emit(self, event: str, data: dict[str, Any]) -> None:
        if self.event_bus is None:
            return
        for method_name in ("publish", "emit", "broadcast"):
            fn = getattr(self.event_bus, method_name, None)
            if callable(fn):
                try:
                    res = fn(event, data)
                    if inspect.isawaitable(res):
                        await res
                except Exception:
                    pass
                return

    def _python_bin(self) -> str:
        venv_py = self.repo_root / ".venv" / "bin" / "python"
        if venv_py.is_file() and os.access(venv_py, os.X_OK):
            return str(venv_py)
        return sys.executable

    def _build_subprocess_env(self) -> dict[str, str]:
        env = os.environ.copy()
        src_dir = str(self.repo_root / "src")
        existing = env.get("PYTHONPATH", "")
        if existing:
            parts = existing.split(os.pathsep)
            if src_dir not in parts:
                env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing}"
        else:
            env["PYTHONPATH"] = src_dir
        return env

    def _resolve_impl(self, impl_key: str, deploy_mode: str = "simulator") -> _ResolvedImplMeta:
        if "/" in impl_key:
            logical_model, impl_id = impl_key.split("/", 1)
        else:
            logical_model, impl_id = "qwen35_35b_a3b", impl_key

        display_name = f"{logical_model} ({impl_id})"
        served_model_id = "Qwen/Qwen3.5-35B-A3B-GPTQ-Int4"
        sim_profile = resolve_default_sim_profile(impl_key)

        try:
            from custom_infer.models.registry import get_implementation

            impl = get_implementation(impl_key)
            if impl is not None and getattr(impl, "spec", None) is not None:
                spec = impl.spec
                logical_model = spec.model_id
                impl_id = spec.impl_id
                display_name = spec.display_name
                served_model_id = spec.default_served_model
                if spec.sim_profile:
                    merged = dict(sim_profile)
                    merged.update({k: float(v) for k, v in spec.sim_profile.items()})
                    sim_profile = merged
        except Exception:
            # Fallback defaults keep deploy manager functional even without registry
            if impl_id == "vllm_stock":
                display_name = "Qwen3.5 A100 Stock (vllm_stock)"
            elif impl_id == "custom_a":
                display_name = "Qwen3.5 A100 Custom SM80 (custom_a)"

        backend_type = _infer_backend_type(impl_id, deploy_mode)
        return _ResolvedImplMeta(
            impl_key=f"{logical_model}/{impl_id}",
            logical_model=logical_model,
            impl_id=impl_id,
            display_name=display_name,
            served_model_id=served_model_id,
            backend_type=backend_type,
            sim_profile=sim_profile,
        )

    # ------------------------------------------------------------------
    # Port Discovery & Health Probing
    # ------------------------------------------------------------------

    def find_free_port(self, start: int = 8001, end: int = 8079) -> int:
        """Pick an unused localhost TCP port not assigned to any active endpoint."""
        assigned_ports: set[int] = set(self._reserved_ports)
        for ep in self.store.list_endpoints(include_metrics=False):
            if ep.status != "stopped":
                p = _extract_port(ep.base_url)
                if p is not None:
                    assigned_ports.add(p)

        for port in range(start, end + 1):
            if port in assigned_ports:
                continue
            if _is_port_available(port):
                return port
        raise RuntimeError(f"No free port available in range {start}-{end}")

    async def _probe_models(
        self, base_url: str, api_key: str = "EMPTY", timeout_s: float = 1.5
    ) -> tuple[bool, float | None, str | None]:
        """Probe GET {base_url}/models. Returns (ok, latency_ms, first_model_id)."""
        headers: dict[str, str] = {}
        if api_key and api_key != "EMPTY":
            headers["Authorization"] = f"Bearer {api_key}"
        url = f"{base_url.rstrip('/')}/models"
        t0 = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=timeout_s) as client:
                resp = await client.get(url, headers=headers)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if resp.status_code == 200:
                model_id: str | None = None
                try:
                    data = resp.json().get("data", [])
                    if data and isinstance(data[0], dict) and data[0].get("id"):
                        model_id = str(data[0]["id"])
                except Exception:
                    pass
                return True, latency_ms, model_id
            return False, latency_ms, None
        except Exception:
            return False, None, None

    async def _wait_for_simulator_ready(
        self,
        proc: asyncio.subprocess.Process,
        base_url: str,
        timeout_s: float = 10.0,
    ) -> tuple[bool, float | None, str | None]:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if proc.returncode is not None:
                return False, None, None
            ok, latency_ms, model_id = await self._probe_models(base_url, timeout_s=1.0)
            if ok:
                return True, latency_ms, model_id
            await asyncio.sleep(0.15)
        return False, None, None

    async def _spawn_simulator_process(
        self,
        *,
        port: int,
        impl_meta: _ResolvedImplMeta,
        hardware_target: str,
    ) -> asyncio.subprocess.Process:
        cmd = [
            self._python_bin(),
            "-m",
            "custom_infer.deploy.simulator",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--impl-key",
            impl_meta.impl_key,
            "--served-model-id",
            impl_meta.served_model_id,
            "--hardware",
            hardware_target,
        ]
        if "ttft_ms" in impl_meta.sim_profile:
            cmd.extend(["--ttft-ms", str(impl_meta.sim_profile["ttft_ms"])])
        if "tpot_ms" in impl_meta.sim_profile:
            cmd.extend(["--tpot-ms", str(impl_meta.sim_profile["tpot_ms"])])
        if "concurrency_slope" in impl_meta.sim_profile:
            cmd.extend(["--concurrency-slope", str(impl_meta.sim_profile["concurrency_slope"])])

        return await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(self.repo_root),
            env=self._build_subprocess_env(),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )

    def _start_pipe_drainer(
        self,
        key: str,
        proc: asyncio.subprocess.Process,
        recent_lines: list[str] | None = None,
    ) -> None:
        """Continuously drain subprocess stdout so OS pipe buffers never stall."""
        existing = self._drain_tasks.pop(key, None)
        if existing is not None and not existing.done():
            existing.cancel()

        async def _drain() -> None:
            if proc.stdout is None:
                return
            try:
                while True:
                    raw = await proc.stdout.readline()
                    if not raw:
                        break
                    if recent_lines is not None:
                        line = raw.decode("utf-8", errors="replace").rstrip()
                        if line:
                            recent_lines.append(line)
                            if len(recent_lines) > 200:
                                del recent_lines[:50]
            except asyncio.CancelledError:
                pass
            except Exception:
                pass

        self._drain_tasks[key] = asyncio.create_task(_drain())

    async def _terminate_process(self, proc: asyncio.subprocess.Process) -> None:
        if proc.returncode is not None:
            return
        try:
            proc.terminate()
        except ProcessLookupError:
            return
        try:
            await asyncio.wait_for(proc.wait(), timeout=3.0)
        except asyncio.TimeoutError:
            try:
                proc.kill()
            except ProcessLookupError:
                return
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                pass

    # ------------------------------------------------------------------
    # Startup Reconciliation & Live Google Colab Status
    # ------------------------------------------------------------------

    @staticmethod
    def _pid_alive(pid: Any) -> bool:
        if not isinstance(pid, int) or pid <= 0:
            return False
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False

    async def reconcile_on_startup(self, *, sim_mode: bool = False) -> None:
        """Clean up orphaned simulator endpoints and interrupted deploy jobs on boot."""
        for job in self.store.list_deploy_jobs(limit=100):
            if job.status in ("queued", "running"):
                job.status = "failed"
                job.error = "Interrupted by control plane restart"
                job.completed_at = utc_now_iso()
                job.logs.append(f"[{job.completed_at}] Interrupted by control plane restart.")
                self.store.save_deploy_job(job)

        for ep in self.store.list_endpoints(include_metrics=False):
            if ep.deploy_mode == "simulator" and not sim_mode:
                pid = ep.metadata.get("pid") if isinstance(ep.metadata, dict) else None
                ok, _, _ = await self._probe_models(ep.base_url, api_key=ep.api_key, timeout_s=0.6)
                if not ok and not self._pid_alive(pid):
                    self.store.delete_endpoint(ep.id)
                    continue

            if ep.status == "starting":
                job_id = ep.metadata.get("deploy_job_id") if isinstance(ep.metadata, dict) else None
                job = self.store.get_deploy_job(job_id) if isinstance(job_id, str) and job_id else None
                if job is None or job.status not in ("queued", "running"):
                    ok, latency_ms, model_id = await self._probe_models(
                        ep.base_url, api_key=ep.api_key, timeout_s=1.0
                    )
                    if ok:
                        self.store.update_endpoint_health(
                            ep.id, status="healthy", latency_ms=latency_ms, served_model_id=model_id
                        )
                    else:
                        self.store.update_endpoint_health(
                            ep.id,
                            status="unreachable",
                            error="Deployment interrupted or endpoint unreachable on startup",
                        )

    async def get_colab_status(self) -> ColabStatusResponse:
        """Query live Google Colab GPU runtimes assigned to the user's account."""
        colab_bin = self.repo_root / ".venv" / "bin" / "colab"
        adopt_py = self.repo_root / "scripts" / "adopt_session.py"
        cli_installed = colab_bin.is_file() and os.access(colab_bin, os.X_OK)
        if not cli_installed or not adopt_py.is_file():
            return ColabStatusResponse(
                cli_installed=cli_installed,
                authenticated=False,
                active_runtimes=[],
                error="google-colab-cli is not installed in .venv",
            )
        try:
            proc = await asyncio.create_subprocess_exec(
                self._python_bin(),
                str(adopt_py),
                "--list-json",
                cwd=str(self.repo_root),
                env=self._build_subprocess_env(),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=8.0)
        except asyncio.TimeoutError:
            return ColabStatusResponse(
                cli_installed=True,
                authenticated=False,
                active_runtimes=[],
                error="Timed out querying Google Colab API",
            )
        except Exception as exc:
            return ColabStatusResponse(
                cli_installed=True,
                authenticated=False,
                active_runtimes=[],
                error=str(exc),
            )

        if proc.returncode != 0:
            err_msg = stderr_b.decode("utf-8", errors="replace").strip() or stdout_b.decode(
                "utf-8", errors="replace"
            ).strip()
            return ColabStatusResponse(
                cli_installed=True,
                authenticated=False,
                active_runtimes=[],
                error=err_msg or "Not authenticated with Google Colab CLI (run ./.venv/bin/colab usage)",
            )

        import json as _json

        try:
            payload = _json.loads(stdout_b.decode("utf-8", errors="replace"))
            runtimes = [ColabRuntimeInfo(**item) for item in payload.get("active_runtimes", [])]
            taken_map = self._active_colab_runtime_owners()
            by_instance = self._active_colab_instance_owners()
            for rt in runtimes:
                owner = taken_map.get(rt.endpoint)
                if owner is None:
                    for sess_name in rt.bound_sessions:
                        if sess_name in by_instance:
                            owner = by_instance[sess_name]
                            break
                if owner is not None:
                    rt.assigned_endpoint_id = owner.id
                    rt.assigned_endpoint_name = owner.name
                    rt.assigned_endpoint_status = owner.status
            return ColabStatusResponse(
                cli_installed=True,
                authenticated=bool(payload.get("authenticated", True)),
                active_runtimes=runtimes,
                error=None,
            )
        except Exception as exc:
            return ColabStatusResponse(
                cli_installed=True,
                authenticated=False,
                active_runtimes=[],
                error=f"Failed to parse Colab runtime output: {exc}",
            )

    async def purge_simulators(self) -> int:
        """Stop and delete all local mock simulator endpoints."""
        removed = 0
        affected_models: set[str] = set()
        for ep in self.store.list_endpoints(include_metrics=False):
            if ep.deploy_mode == "simulator":
                affected_models.add(ep.logical_model)
                await self.stop_endpoint(ep.id)
                if self.store.delete_endpoint(ep.id):
                    removed += 1
                    await self._emit(
                        "endpoint_updated",
                        {"id": ep.id, "logical_model": ep.logical_model, "deleted": True},
                    )
        for lm in sorted(affected_models):
            pol = self.store.get_route_policy(lm)
            await self._emit("route_updated", pol.model_dump())
        return removed

    def _active_colab_instance_owners(self) -> dict[str, Endpoint]:
        """Return {instance_name: Endpoint} for all active Colab endpoints."""
        by_inst: dict[str, Endpoint] = {}
        for ep in self.store.list_endpoints(include_metrics=False):
            if ep.deploy_mode != "colab" or ep.status in ("stopped", "unreachable"):
                continue
            inst = ep.metadata.get("instance") if isinstance(ep.metadata, dict) else None
            if isinstance(inst, str) and inst.strip():
                by_inst[inst.strip()] = ep
            else:
                port = _extract_port(ep.base_url)
                if port is not None:
                    by_inst[f"{ep.impl_id}-{port}"] = ep
        return by_inst

    def _active_colab_runtime_owners(self) -> dict[str, Endpoint]:
        """Return {colab_runtime_endpoint: Endpoint} for all non-stopped/non-failed Colab endpoints."""
        owners: dict[str, Endpoint] = {}
        for ep in self.store.list_endpoints(include_metrics=False):
            if ep.deploy_mode != "colab" or ep.status in ("stopped", "unreachable"):
                continue
            rt_ep = ep.metadata.get("colab_runtime_endpoint") if isinstance(ep.metadata, dict) else None
            if isinstance(rt_ep, str) and rt_ep.strip():
                owners[rt_ep.strip()] = ep
        return owners

    @staticmethod
    def _is_runtime_compatible(rt: ColabRuntimeInfo, logical_model: str, hardware_target: str) -> tuple[bool, str]:
        accel = rt.accelerator.upper()
        hw = hardware_target.lower()
        # 35B models (e.g. qwen35_35b_a3b, ~21.5 GiB weights + KV/GDN state) OOM on 24 GB L4/T4 GPUs.
        if "35b" in logical_model.lower() and accel in ("L4", "T4", "G4"):
            return (
                False,
                f"Colab runtime '{rt.endpoint}' is an {accel} (<=24 GB VRAM), which cannot fit {logical_model} (~25+ GB required). Use an A100 or H100 runtime.",
            )
        if hw.startswith("h100") and accel not in ("H100", "B200"):
            # Allow A100 only if profile wasn't strictly H100, else warn
            pass
        return True, ""

    async def clear_failed_endpoints(self) -> int:
        """Remove all unreachable/stopped endpoints without affecting active Colab GPUs."""
        removed = 0
        affected_models: set[str] = set()
        for ep in self.store.list_endpoints(include_metrics=False):
            if ep.status in ("unreachable", "stopped"):
                affected_models.add(ep.logical_model)
                await self.stop_endpoint(ep.id, kill_remote_vllm=False)
                if self.store.delete_endpoint(ep.id):
                    removed += 1
                    await self._emit(
                        "endpoint_updated",
                        {"id": ep.id, "logical_model": ep.logical_model, "deleted": True},
                    )
        for lm in sorted(affected_models):
            pol = self.store.get_route_policy(lm)
            await self._emit("route_updated", pol.model_dump())
        return removed

    # ------------------------------------------------------------------
    # Deploy Jobs (Simulator & Colab)
    # ------------------------------------------------------------------

    async def start_deploy(self, req: DeployRequest) -> DeployJob:
        """Create an in-progress ('starting') Endpoint + DeployJob and execute asynchronously.

        Enforces strict 1-to-1 Colab GPU hardware reservation: once a Colab GPU runtime is
        assigned to an active ('starting' | 'healthy' | 'degraded') endpoint, no second
        deployment may target that hardware until the existing endpoint is stopped/deleted.
        """
        impl_meta = self._resolve_impl(req.impl_key, req.deploy_mode)
        resolved_colab_rt: ColabRuntimeInfo | None = None

        if req.deploy_mode == "colab":
            colab_status = await self.get_colab_status()
            active_rts = colab_status.active_runtimes
            owners = self._active_colab_runtime_owners()
            for rt in active_rts:
                if rt.assigned_endpoint_id and rt.endpoint not in owners:
                    ep_obj = self.store.get_endpoint(rt.assigned_endpoint_id, include_metrics=False)
                    if ep_obj is not None:
                        owners[rt.endpoint] = ep_obj

            requested_rt_id = (req.colab_runtime_endpoint or "").strip()
            if requested_rt_id:
                if requested_rt_id in owners:
                    owner = owners[requested_rt_id]
                    raise ValueError(
                        f"Colab GPU '{requested_rt_id}' is already taken by '{owner.name}' ({owner.status}). "
                        f"Stop that endpoint first or choose another GPU."
                    )
                matched = next((r for r in active_rts if r.endpoint == requested_rt_id), None)
                if matched is None:
                    raise ValueError(
                        f"Colab GPU runtime '{requested_rt_id}' is no longer connected on your account. "
                        f"Click Refresh Colab and select an active A100/H100 runtime."
                    )
                ok_compat, reason = self._is_runtime_compatible(
                    matched, impl_meta.logical_model, req.hardware_target
                )
                if not ok_compat:
                    raise ValueError(reason)
                resolved_colab_rt = matched
            else:
                if not active_rts:
                    raise ValueError(
                        "No active Google Colab GPU runtimes found on your account. "
                        "Connect an A100/H100 runtime at https://colab.research.google.com/ first, then click Refresh Colab."
                    )
                untaken = [r for r in active_rts if r.endpoint not in owners]
                if not untaken:
                    taken_summary = ", ".join(
                        f"{ep_id} -> {ep.name}" for ep_id, ep in owners.items()
                    )
                    raise ValueError(
                        f"All {len(active_rts)} active Colab GPU runtime(s) are already taken ({taken_summary}). "
                        f"Connect another GPU in Colab or stop an existing endpoint first."
                    )
                compat_untaken: list[ColabRuntimeInfo] = []
                incompat_reasons: list[str] = []
                for r in untaken:
                    ok_c, reason = self._is_runtime_compatible(
                        r, impl_meta.logical_model, req.hardware_target
                    )
                    if ok_c:
                        compat_untaken.append(r)
                    else:
                        incompat_reasons.append(reason)
                if not compat_untaken:
                    raise ValueError(incompat_reasons[0])
                accel_rank = {"H100": 0, "A100": 1, "L4": 2, "G4": 3, "T4": 4}
                wants_high_ram = "80gb" in req.hardware_target.lower() or "custom" in impl_meta.impl_id.lower()
                compat_untaken.sort(
                    key=lambda r: (
                        0 if req.hardware_target.lower().startswith(r.accelerator.lower()) else 1,
                        accel_rank.get(r.accelerator.upper(), 50),
                        (0 if r.machine_shape.upper() == "HIGH_RAM" else 1)
                        if wants_high_ram
                        else (0 if r.machine_shape.upper() != "HIGH_RAM" else 1),
                    )
                )
                resolved_colab_rt = compat_untaken[0]
                req = req.model_copy(update={"colab_runtime_endpoint": resolved_colab_rt.endpoint})

            if resolved_colab_rt is not None:
                rt_accel = resolved_colab_rt.accelerator.upper()
                rt_shape = (resolved_colab_rt.machine_shape or "").upper()
                if rt_accel == "H100":
                    req = req.model_copy(update={"hardware_target": "h100_80gb"})
                elif rt_accel == "A100":
                    matched_hw = "a100_80gb" if rt_shape == "HIGH_RAM" else "a100_40gb"
                    if req.hardware_target in ("a100_40gb", "a100_80gb") and req.hardware_target != matched_hw:
                        req = req.model_copy(update={"hardware_target": matched_hw})

        port = req.port if req.port is not None else self.find_free_port()
        self._reserved_ports.add(port)

        if req.deploy_mode == "simulator":
            raw_name = req.name or f"{impl_meta.display_name}"
            endpoint_name = raw_name if "[MOCK SIM]" in raw_name.upper() else f"[MOCK SIM] {raw_name}"
            hw_label = f"local_mock ({req.hardware_target})"
        else:
            shape_tag = (
                f" {resolved_colab_rt.accelerator} {resolved_colab_rt.machine_shape}".strip()
                if resolved_colab_rt
                else ""
            )
            endpoint_name = req.name or f"{impl_meta.impl_id}-colab ({shape_tag or req.hardware_target})"
            hw_label = req.hardware_target

        job = DeployJob(
            impl_key=impl_meta.impl_key,
            hardware_target=req.hardware_target,
            deploy_mode=req.deploy_mode,
            status="queued",
            logs=[
                f"[{utc_now_iso()}] Queued {req.deploy_mode} deployment for {impl_meta.impl_key} "
                f"({req.hardware_target}) on port {port}"
                + (f" -> Colab GPU {req.colab_runtime_endpoint}" if req.colab_runtime_endpoint else "")
            ],
        )

        instance_name = req.instance_name or f"{impl_meta.impl_id}-{port}"
        req = req.model_copy(update={"instance_name": instance_name})

        # Immediately create the Endpoint in 'starting' ("In Progress") state AND lock
        # colab_runtime_endpoint in metadata so no concurrent deploy can claim the same GPU.
        placeholder_ep = self.store.create_endpoint(
            EndpointCreate(
                name=endpoint_name,
                logical_model=impl_meta.logical_model,
                impl_key=impl_meta.impl_key,
                impl_id=impl_meta.impl_id,
                served_model_id=impl_meta.served_model_id,
                backend_type=impl_meta.backend_type,
                hardware_target=hw_label,
                base_url=f"http://127.0.0.1:{port}/v1",
                api_key="EMPTY",
                status="starting",
                managed=True,
                deploy_mode=req.deploy_mode,
                metadata={
                    "deploy_job_id": job.id,
                    "instance": instance_name,
                    "port": port,
                    "requested_hardware": req.hardware_target,
                    "colab_runtime_endpoint": req.colab_runtime_endpoint,
                    "colab_accelerator": resolved_colab_rt.accelerator if resolved_colab_rt else None,
                    "colab_machine_shape": resolved_colab_rt.machine_shape if resolved_colab_rt else None,
                    "progress_stage": f"Reserved {req.colab_runtime_endpoint or 'local port'} — starting deployment...",
                },
            )
        )
        job.endpoint_id = placeholder_ep.id
        self.store.save_deploy_job(job)
        await self._emit("endpoint_updated", placeholder_ep.model_dump())
        await self._emit("deploy_updated", job.model_dump())

        task = asyncio.create_task(self._run_deploy_job(job, req, impl_meta, port, placeholder_ep.id))
        self._job_tasks.add(task)
        task.add_done_callback(self._job_tasks.discard)
        return job

    async def _append_job_log(
        self,
        job: DeployJob,
        line: str,
        endpoint_id: str | None = None,
        *,
        force_flush: bool = False,
    ) -> None:
        job.logs.append(line)
        if len(job.logs) > 500:
            job.logs = job.logs[-500:]

        now = time.monotonic()
        last = self._last_log_flush.get(job.id, 0.0)
        if not force_flush and (now - last) < 0.6:
            return
        self._last_log_flush[job.id] = now

        self.store.save_deploy_job(job)
        if endpoint_id:
            existing = self.store.get_endpoint(endpoint_id, include_metrics=False)
            if existing is not None and existing.status == "starting":
                meta = dict(existing.metadata)
                meta["progress_stage"] = line[:180]
                updated = self.store.update_endpoint(endpoint_id, EndpointUpdate(metadata=meta))
                if updated is not None:
                    await self._emit("endpoint_updated", updated.model_dump())
        await self._emit("deploy_updated", job.model_dump())

    async def _mark_endpoint_deploy_failed(self, endpoint_id: str, err_msg: str) -> None:
        existing = self.store.get_endpoint(endpoint_id, include_metrics=False)
        if existing is None:
            return
        meta = dict(existing.metadata)
        meta["progress_stage"] = f"Deploy failed: {err_msg[:180]}"
        self.store.update_endpoint(endpoint_id, EndpointUpdate(status="unreachable", metadata=meta))
        updated = self.store.update_endpoint_health(
            endpoint_id, status="unreachable", error=err_msg[:300]
        )
        if updated is not None:
            refreshed = self.store.get_endpoint(endpoint_id) or updated
            await self._emit("endpoint_updated", refreshed.model_dump())

    async def _run_deploy_job(
        self,
        job: DeployJob,
        req: DeployRequest,
        impl_meta: _ResolvedImplMeta,
        port: int,
        endpoint_id: str,
    ) -> None:
        try:
            job.status = "running"
            self.store.save_deploy_job(job)
            await self._emit("deploy_updated", job.model_dump())

            if req.deploy_mode == "simulator":
                await self._deploy_simulator(job, req, impl_meta, port, endpoint_id)
            elif req.deploy_mode == "colab":
                await self._deploy_colab(job, req, impl_meta, port, endpoint_id)
            else:
                raise ValueError(f"Unsupported deploy_mode: {req.deploy_mode}")
        except asyncio.CancelledError:
            job.status = "failed"
            job.error = "Deployment cancelled"
            job.completed_at = utc_now_iso()
            self.store.save_deploy_job(job)
            await self._mark_endpoint_deploy_failed(endpoint_id, "Deployment cancelled")
            await self._emit("deploy_updated", job.model_dump())
            raise
        except Exception as exc:
            job.status = "failed"
            job.error = str(exc)
            job.logs.append(f"ERROR: {exc}")
            job.completed_at = utc_now_iso()
            self.store.save_deploy_job(job)
            await self._mark_endpoint_deploy_failed(endpoint_id, str(exc))
            await self._emit("deploy_updated", job.model_dump())
        finally:
            self._last_log_flush.pop(job.id, None)
            self._reserved_ports.discard(port)

    async def _deploy_simulator(
        self,
        job: DeployJob,
        req: DeployRequest,
        impl_meta: _ResolvedImplMeta,
        port: int,
        endpoint_id: str,
    ) -> None:
        base_url = f"http://127.0.0.1:{port}/v1"
        await self._append_job_log(
            job,
            f"Starting calibrated local mock simulator for {impl_meta.impl_key} on 127.0.0.1:{port} "
            f"(ttft={impl_meta.sim_profile.get('ttft_ms')}ms, tpot={impl_meta.sim_profile.get('tpot_ms')}ms)...",
            endpoint_id=endpoint_id,
        )
        proc = await self._spawn_simulator_process(
            port=port,
            impl_meta=impl_meta,
            hardware_target=req.hardware_target,
        )
        captured: list[str] = []
        temp_key = f"job:{job.id}"
        self._start_pipe_drainer(temp_key, proc, recent_lines=captured)

        ready, latency_ms, detected_model = await self._wait_for_simulator_ready(
            proc, base_url, timeout_s=10.0
        )
        for line in captured:
            if line not in job.logs:
                job.logs.append(line)

        if not ready:
            await self._terminate_process(proc)
            drain = self._drain_tasks.pop(temp_key, None)
            if drain is not None and not drain.done():
                drain.cancel()
            tail = captured[-1] if captured else "Simulator did not become ready within 10s"
            raise RuntimeError(f"Simulator failed to start on port {port}: {tail}")

        self.store.update_endpoint(
            endpoint_id,
            EndpointUpdate(
                base_url=base_url,
                served_model_id=detected_model or impl_meta.served_model_id,
                status="healthy",
                metadata={
                    "deploy_job_id": job.id,
                    "pid": proc.pid,
                    "port": port,
                    "calibrated_hardware": req.hardware_target,
                    "sim_profile": impl_meta.sim_profile,
                    "progress_stage": "Ready (local mock simulator)",
                },
            ),
        )
        self.store.update_endpoint_health(
            endpoint_id,
            status="healthy",
            latency_ms=latency_ms,
            error=None,
            served_model_id=detected_model or impl_meta.served_model_id,
        )
        self._processes[endpoint_id] = proc
        if temp_key in self._drain_tasks:
            self._drain_tasks[endpoint_id] = self._drain_tasks.pop(temp_key)

        job.endpoint_id = endpoint_id
        job.status = "succeeded"
        job.completed_at = utc_now_iso()
        job.logs.append(f"Mock simulator ready at {base_url} (endpoint_id={endpoint_id}, latency={latency_ms}ms)")
        self.store.save_deploy_job(job)

        refreshed = self.store.get_endpoint(endpoint_id)
        if refreshed is not None:
            await self._emit("endpoint_updated", refreshed.model_dump())
        await self._emit("deploy_updated", job.model_dump())

    async def _deploy_colab(
        self,
        job: DeployJob,
        req: DeployRequest,
        impl_meta: _ResolvedImplMeta,
        port: int,
        endpoint_id: str,
    ) -> None:
        script = self.repo_root / "scripts" / "deploy_impl.sh"
        if not script.is_file():
            raise RuntimeError(f"Deploy script not found: {script}")

        instance = req.instance_name or f"{impl_meta.impl_id}-{port}"
        cmd = [
            "bash",
            str(script),
            "--impl",
            impl_meta.impl_key,
            "--hardware",
            req.hardware_target,
            "--mode",
            "colab",
            "--port",
            str(port),
            "--instance",
            instance,
        ]
        if req.colab_runtime_endpoint:
            cmd.extend(["--colab-endpoint", req.colab_runtime_endpoint])
        if not req.build_cuda:
            cmd.append("--no-build-cuda")

        await self._append_job_log(
            job,
            f"Running Colab deployment: scripts/deploy_impl.sh --impl {impl_meta.impl_key} "
            f"--hardware {req.hardware_target} --port {port} --instance {instance}"
            + (f" --colab-endpoint {req.colab_runtime_endpoint}" if req.colab_runtime_endpoint else ""),
            endpoint_id=endpoint_id,
        )

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(self.repo_root),
            env=self._build_subprocess_env(),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        self._processes[f"deploy:{endpoint_id}"] = proc

        endpoint_url: str | None = None
        api_key = "EMPTY"
        last_lines: list[str] = []

        try:
            if proc.stdout is not None:
                while True:
                    raw = await proc.stdout.readline()
                    if not raw:
                        break
                    line = raw.decode("utf-8", errors="replace").rstrip()
                    if not line:
                        continue
                    last_lines.append(line)
                    if len(last_lines) > 25:
                        last_lines.pop(0)

                    if line.startswith("ENDPOINT_URL="):
                        endpoint_url = line.split("=", 1)[1].strip()
                    elif line.startswith("API_KEY="):
                        api_key = line.split("=", 1)[1].strip() or "EMPTY"

                    await self._append_job_log(job, line, endpoint_id=endpoint_id)

            rc = await proc.wait()
        finally:
            self._processes.pop(f"deploy:{endpoint_id}", None)

        if rc != 0:
            meaningful = [
                ln
                for ln in last_lines
                if not ln.startswith("===") and not ln.strip().startswith("(It will")
            ]
            err_tail = meaningful[-1] if meaningful else (last_lines[-1] if last_lines else f"exit code {rc}")
            joined = " ".join(last_lines).lower()
            hint = ""
            if "no active colab" in joined or "assign" in joined or "colab.research.google.com" in joined:
                hint = " — Connect an A100/H100 runtime at https://colab.research.google.com/ first, then retry Deploy."
            raise RuntimeError(f"Colab deployment failed: {err_tail}{hint}")

        if not endpoint_url:
            raise RuntimeError(
                "Colab deployment finished without reporting ENDPOINT_URL=... "
                "(Check Colab CLI auth/tunnel status in job logs.)"
            )

        ok, latency_ms, detected_model = await self._probe_models(
            endpoint_url, api_key=api_key, timeout_s=6.0
        )
        existing_ep = self.store.get_endpoint(endpoint_id, include_metrics=False)
        merged_meta = dict(existing_ep.metadata) if existing_ep and isinstance(existing_ep.metadata, dict) else {}
        merged_meta.update(
            {
                "deploy_job_id": job.id,
                "instance": instance,
                "port": port,
                "colab_runtime_endpoint": req.colab_runtime_endpoint,
                "progress_stage": "Serving on Google Colab GPU",
            }
        )
        self.store.update_endpoint(
            endpoint_id,
            EndpointUpdate(
                base_url=endpoint_url,
                api_key=api_key,
                served_model_id=detected_model or impl_meta.served_model_id,
                status="healthy" if ok else "degraded",
                metadata=merged_meta,
            ),
        )
        self.store.update_endpoint_health(
            endpoint_id,
            status="healthy" if ok else "degraded",
            latency_ms=latency_ms,
            error=None if ok else "Health check returned non-200 after startup",
            served_model_id=detected_model or impl_meta.served_model_id,
        )

        job.endpoint_id = endpoint_id
        job.status = "succeeded"
        job.completed_at = utc_now_iso()
        job.logs.append(f"Registered Colab GPU endpoint {endpoint_id} at {endpoint_url}")
        self.store.save_deploy_job(job)

        refreshed = self.store.get_endpoint(endpoint_id)
        if refreshed is not None:
            await self._emit("endpoint_updated", refreshed.model_dump())
        await self._emit("deploy_updated", job.model_dump())

    # ------------------------------------------------------------------
    # Boot Default Calibrated Simulators (Idempotent + Self-Healing)
    # ------------------------------------------------------------------

    async def _ensure_simulator_endpoint(
        self,
        *,
        name: str,
        impl_key: str,
        preferred_port: int,
        backend_type: str,
        hardware_target: str = "a100_40gb",
    ) -> Endpoint:
        impl_meta = self._resolve_impl(impl_key, "simulator")
        existing_eps = self.store.list_endpoints(
            logical_model=impl_meta.logical_model, include_metrics=False
        )
        existing = next(
            (
                ep
                for ep in existing_eps
                if ep.deploy_mode == "simulator" and ep.impl_key == impl_meta.impl_key
            ),
            None,
        )

        if existing is not None:
            ok, latency_ms, detected_model = await self._probe_models(
                existing.base_url, api_key=existing.api_key, timeout_s=1.0
            )
            if ok:
                self.store.update_endpoint(
                    existing.id,
                    EndpointUpdate(name=name, hardware_target=hardware_target),
                )
                self.store.update_endpoint_health(
                    existing.id,
                    status="healthy",
                    latency_ms=latency_ms,
                    error=None,
                    served_model_id=detected_model or existing.served_model_id,
                )
                return self.store.get_endpoint(existing.id) or existing

            # Existing DB simulator endpoint is stale/dead: restart it
            target_port = _extract_port(existing.base_url) or preferred_port
            if not _is_port_available(target_port):
                target_port = (
                    preferred_port
                    if _is_port_available(preferred_port)
                    else self.find_free_port()
                )
            self._reserved_ports.add(target_port)
            try:
                base_url = f"http://127.0.0.1:{target_port}/v1"
                proc = await self._spawn_simulator_process(
                    port=target_port,
                    impl_meta=impl_meta,
                    hardware_target=existing.hardware_target or hardware_target,
                )
                self._start_pipe_drainer(existing.id, proc)
                ready, latency_ms, detected_model = await self._wait_for_simulator_ready(
                    proc, base_url, timeout_s=10.0
                )
                if not ready:
                    await self._terminate_process(proc)
                    raise RuntimeError(
                        f"Failed to restart simulator for {impl_key} on port {target_port}"
                    )
                self._processes[existing.id] = proc
                meta = dict(existing.metadata)
                meta.update(
                    {
                        "pid": proc.pid,
                        "port": target_port,
                        "sim_profile": impl_meta.sim_profile,
                    }
                )
                self.store.update_endpoint(
                    existing.id,
                    EndpointUpdate(
                        name=name,
                        hardware_target=hardware_target,
                        base_url=base_url,
                        status="healthy",
                        metadata=meta,
                    ),
                )
                self.store.update_endpoint_health(
                    existing.id,
                    status="healthy",
                    latency_ms=latency_ms,
                    error=None,
                    served_model_id=detected_model or impl_meta.served_model_id,
                )
                refreshed = self.store.get_endpoint(existing.id) or existing
                await self._emit("endpoint_updated", refreshed.model_dump())
                return refreshed
            finally:
                self._reserved_ports.discard(target_port)

        # Fresh creation
        target_port = (
            preferred_port
            if (preferred_port not in self._reserved_ports and _is_port_available(preferred_port))
            else self.find_free_port()
        )
        self._reserved_ports.add(target_port)
        try:
            base_url = f"http://127.0.0.1:{target_port}/v1"
            proc = await self._spawn_simulator_process(
                port=target_port,
                impl_meta=impl_meta,
                hardware_target=hardware_target,
            )
            ready, latency_ms, detected_model = await self._wait_for_simulator_ready(
                proc, base_url, timeout_s=10.0
            )
            if not ready:
                await self._terminate_process(proc)
                raise RuntimeError(
                    f"Failed to boot default simulator for {impl_key} on port {target_port}"
                )

            ep = self.store.create_endpoint(
                EndpointCreate(
                    name=name,
                    logical_model=impl_meta.logical_model,
                    impl_key=impl_meta.impl_key,
                    impl_id=impl_meta.impl_id,
                    served_model_id=detected_model or impl_meta.served_model_id,
                    backend_type=backend_type,
                    hardware_target=hardware_target,
                    base_url=base_url,
                    api_key="EMPTY",
                    status="healthy",
                    managed=True,
                    deploy_mode="simulator",
                    metadata={
                        "pid": proc.pid,
                        "port": target_port,
                        "sim_profile": impl_meta.sim_profile,
                    },
                )
            )
            self.store.update_endpoint_health(
                ep.id,
                status="healthy",
                latency_ms=latency_ms,
                error=None,
                served_model_id=detected_model or impl_meta.served_model_id,
            )
            self._processes[ep.id] = proc
            self._start_pipe_drainer(ep.id, proc)
            refreshed = self.store.get_endpoint(ep.id) or ep
            await self._emit("endpoint_updated", refreshed.model_dump())
            return refreshed
        finally:
            self._reserved_ports.discard(target_port)

    async def boot_default_simulators(self) -> list[Endpoint]:
        """Idempotently start the two calibrated default mock simulators & ready-to-explore policy."""
        stock_ep = await self._ensure_simulator_endpoint(
            name="[MOCK SIM] Qwen3.5 Stock (vllm_stock)",
            impl_key="qwen35_35b_a3b/vllm_stock",
            preferred_port=8001,
            backend_type="vllm-stock",
            hardware_target="local_mock (a100_40gb)",
        )
        custom_ep = await self._ensure_simulator_endpoint(
            name="[MOCK SIM] Qwen3.5 Custom SM80 (custom_a)",
            impl_key="qwen35_35b_a3b/custom_a",
            preferred_port=8002,
            backend_type="vllm-custom",
            hardware_target="local_mock (a100_40gb)",
        )

        # Configure default 80/20 split + 100% shadow -> custom_a if no multi-endpoint policy exists
        policy = self.store.get_route_policy("qwen35_35b_a3b")
        if len(policy.splits) <= 1:
            updated_policy = self.store.upsert_route_policy(
                "qwen35_35b_a3b",
                RoutePolicyUpdate(
                    splits=[
                        RouteSplitTarget(endpoint_id=stock_ep.id, weight_pct=80.0),
                        RouteSplitTarget(endpoint_id=custom_ep.id, weight_pct=20.0),
                    ],
                    shadow=ShadowConfig(
                        enabled=True,
                        target_endpoint_id=custom_ep.id,
                        sample_pct=100.0,
                    ),
                ),
            )
            await self._emit("route_updated", updated_policy.model_dump())

        return [stock_ep, custom_ep]

    # ------------------------------------------------------------------
    # Stop & Shutdown
    # ------------------------------------------------------------------

    async def stop_endpoint(self, endpoint_id: str, *, kill_remote_vllm: bool = True) -> bool:
        """Stop an endpoint's local process/tunnel WITHOUT disconnecting the remote Colab VM."""
        ep = self.store.get_endpoint(endpoint_id, include_metrics=False)
        proc = self._processes.pop(endpoint_id, None)
        deploy_proc = self._processes.pop(f"deploy:{endpoint_id}", None)
        drain = self._drain_tasks.pop(endpoint_id, None)
        if drain is not None and not drain.done():
            drain.cancel()

        if proc is not None:
            await self._terminate_process(proc)
        if deploy_proc is not None:
            await self._terminate_process(deploy_proc)

        # For managed Colab endpoints: ONLY close the local SSH tunnel & optionally stop remote
        # vllm serve so VRAM is freed, NEVER calling `colab stop` (which disconnects the Colab VM!).
        if ep is not None and ep.deploy_mode == "colab" and ep.managed:
            instance = ep.metadata.get("instance") if isinstance(ep.metadata, dict) else None
            # Only kill remote vllm if this endpoint wasn't already failed/unreachable on a GPU now owned by someone else
            should_kill_vllm = kill_remote_vllm and ep.status in ("starting", "healthy", "degraded")
            colab_ctl = self.repo_root / "scripts" / "colab_ctl.sh"
            if isinstance(instance, str) and instance and colab_ctl.is_file():
                try:
                    stop_proc = await asyncio.create_subprocess_exec(
                        "bash",
                        str(colab_ctl),
                        "--instance",
                        instance,
                        "stop-local",
                        "1" if should_kill_vllm else "0",
                        cwd=str(self.repo_root),
                        env=self._build_subprocess_env(),
                        stdout=asyncio.subprocess.DEVNULL,
                        stderr=asyncio.subprocess.DEVNULL,
                    )
                    await asyncio.wait_for(stop_proc.wait(), timeout=15.0)
                except Exception:
                    pass

        if ep is None and proc is None and deploy_proc is not None:
            return True
        if ep is None and proc is None:
            return False

        if ep is not None:
            updated = self.store.update_endpoint(
                endpoint_id, EndpointUpdate(status="stopped")
            )
            if updated is not None:
                await self._emit("endpoint_updated", updated.model_dump())
        return True

    async def shutdown(self) -> None:
        """Cleanly terminate all spawned subprocesses and background tasks."""
        # Cancel pending deploy jobs
        tasks = list(self._job_tasks)
        for t in tasks:
            if not t.done():
                t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._job_tasks.clear()

        # Cancel pipe drainers
        drains = list(self._drain_tasks.values())
        for d in drains:
            if not d.done():
                d.cancel()
        if drains:
            await asyncio.gather(*drains, return_exceptions=True)
        self._drain_tasks.clear()

        # Terminate all managed simulator subprocesses
        procs = list(self._processes.values())
        self._processes.clear()
        if procs:
            await asyncio.gather(
                *(self._terminate_process(p) for p in procs),
                return_exceptions=True,
            )
