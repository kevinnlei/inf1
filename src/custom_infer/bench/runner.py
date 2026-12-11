"""Async load test orchestration manager for the custom-infer control plane.

Supports single-endpoint sweeps, deterministic same-seed A/B comparisons, and
Gateway route load tests with split-distribution and shadow telemetry capture.
"""

from __future__ import annotations

import asyncio
from collections import Counter
import inspect
from typing import Any

from custom_infer.bench.compare import compute_comparison
from custom_infer.bench.load_test import (
    build_prompt_cases,
    load_prompt_dataset,
    run_benchmark_sweep,
)
from custom_infer.core.schemas import (
    ControlPlaneEvent,
    Endpoint,
    LoadTestComparison,
    LoadTestConfig,
    LoadTestRun,
    utc_now_iso,
)
from custom_infer.core.store import ControlPlaneStore


def _format_endpoint_label(ep: Endpoint) -> str:
    if ep.impl_id and ep.impl_id not in ep.name:
        return f"{ep.name} ({ep.impl_id})"
    return ep.name


def _extract_report_from_run(run: LoadTestRun, slot: str = "a") -> dict[str, Any] | None:
    results = run.results
    if not isinstance(results, dict):
        return None
    if slot in results and isinstance(results[slot], dict):
        return results[slot]
    for fallback_key in ("a", "single", "gateway"):
        val = results.get(fallback_key)
        if isinstance(val, dict) and ("runs" in val or "summaries" in val):
            return val
    if "runs" in results or "summaries" in results:
        return results
    return None


def _aggregate_gateway_routing(report: dict[str, Any]) -> dict[str, Any]:
    routed_counts: Counter[str] = Counter()
    routed_impl_counts: Counter[str] = Counter()
    shadow_triggered = 0

    for level_run in report.get("runs", []):
        if not isinstance(level_run, dict):
            continue
        summary = level_run.get("summary")
        if isinstance(summary, dict):
            for ep_id, cnt in (summary.get("routed_counts") or {}).items():
                routed_counts[str(ep_id)] += int(cnt)
            shadow_triggered += int(summary.get("shadow_triggered_count") or 0)
        for req in level_run.get("requests", []):
            if not isinstance(req, dict):
                continue
            impl = req.get("routed_impl_id")
            if impl:
                routed_impl_counts[str(impl)] += 1

    return {
        "routed_counts": dict(routed_counts),
        "routed_impl_counts": dict(routed_impl_counts),
        "shadow_triggered": shadow_triggered,
    }


class LoadTestManager:
    """Manages queued, running, and completed load test runs backed by SQLite."""

    def __init__(
        self,
        store: ControlPlaneStore,
        gateway_base_url: str = "http://127.0.0.1:8080/v1",
        event_bus: Any | None = None,
    ) -> None:
        self.store = store
        self.gateway_base_url = gateway_base_url.rstrip("/")
        self.event_bus = event_bus
        self._tasks: dict[str, asyncio.Task[LoadTestRun]] = {}

    async def _emit(self, event: str, data: dict[str, Any]) -> None:
        if self.event_bus is None:
            return
        fn = (
            getattr(self.event_bus, "publish", None)
            or getattr(self.event_bus, "emit", None)
            or getattr(self.event_bus, "broadcast", None)
            or (self.event_bus if callable(self.event_bus) else None)
        )
        if fn is None:
            return
        try:
            sig = inspect.signature(fn)
            positional = [
                p
                for p in sig.parameters.values()
                if p.kind
                in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                )
            ]
            if len(positional) == 1:
                res = fn(ControlPlaneEvent(event=event, data=data))
            else:
                res = fn(event, data)
            if inspect.isawaitable(res):
                await res
        except Exception:
            # Telemetry / event bus failures must never break a benchmark run.
            pass

    def _prepare_run(
        self, config: LoadTestConfig
    ) -> tuple[LoadTestRun, Endpoint | None, Endpoint | None]:
        levels = [int(c) for c in config.concurrency_levels]
        if not levels or any(c <= 0 for c in levels):
            raise ValueError("concurrency_levels must contain at least one positive integer.")

        # Validate prompt dataset & profile upfront so bad configs fail synchronously.
        dataset_info = load_prompt_dataset(domain=config.domain)
        build_prompt_cases(
            config.prompt_profile,
            1,
            dataset=dataset_info.prompts,
            seed=config.seed,
        )

        ep_a: Endpoint | None = None
        ep_b: Endpoint | None = None
        endpoint_a_label: str | None = None
        endpoint_b_label: str | None = None
        logical_model = config.logical_model

        if config.mode == "single":
            if not config.endpoint_a_id:
                raise ValueError("endpoint_a_id is required for mode='single'.")
            ep_a = self.store.get_endpoint(config.endpoint_a_id, include_metrics=False)
            if ep_a is None:
                raise ValueError(f"Endpoint A not found: {config.endpoint_a_id}")
            endpoint_a_label = _format_endpoint_label(ep_a)
            logical_model = ep_a.logical_model or logical_model
            default_name = f"Single: {ep_a.name}"
        elif config.mode == "ab":
            if not config.endpoint_a_id or not config.endpoint_b_id:
                raise ValueError("Both endpoint_a_id and endpoint_b_id are required for mode='ab'.")
            ep_a = self.store.get_endpoint(config.endpoint_a_id, include_metrics=False)
            if ep_a is None:
                raise ValueError(f"Endpoint A not found: {config.endpoint_a_id}")
            ep_b = self.store.get_endpoint(config.endpoint_b_id, include_metrics=False)
            if ep_b is None:
                raise ValueError(f"Endpoint B not found: {config.endpoint_b_id}")
            endpoint_a_label = _format_endpoint_label(ep_a)
            endpoint_b_label = _format_endpoint_label(ep_b)
            logical_model = ep_a.logical_model or logical_model
            default_name = f"A/B: {ep_a.name} vs {ep_b.name}"
        elif config.mode == "gateway":
            if not logical_model or not logical_model.strip():
                raise ValueError("logical_model is required for mode='gateway'.")
            endpoint_a_label = f"Gateway ({logical_model})"
            default_name = f"Gateway: {logical_model}"
        else:
            raise ValueError(f"Unsupported load test mode: {config.mode!r}")

        run_name = config.name.strip() if config.name and config.name.strip() else default_name
        run = LoadTestRun(
            name=run_name,
            mode=config.mode,
            status="queued",
            logical_model=logical_model,
            config=config,
            endpoint_a_label=endpoint_a_label,
            endpoint_b_label=endpoint_b_label,
            progress_pct=0.0,
            progress_message="Queued",
        )
        self.store.save_load_test_run(run)
        return run, ep_a, ep_b

    async def _execute_run(
        self,
        run: LoadTestRun,
        ep_a: Endpoint | None,
        ep_b: Endpoint | None,
        *,
        reraise_cancel: bool = False,
    ) -> LoadTestRun:
        config = run.config
        run.status = "running"
        run.started_at = utc_now_iso()
        run.progress_pct = 0.0
        run.progress_message = "Starting load test..."
        self.store.save_load_test_run(run)
        await self._emit(
            "load_test_progress",
            {
                "run_id": run.id,
                "name": run.name,
                "mode": run.mode,
                "status": run.status,
                "progress_pct": run.progress_pct,
                "progress_message": run.progress_message,
            },
        )

        try:
            if config.mode == "single":
                assert ep_a is not None
                partial_runs_a: list[dict[str, Any]] = []

                async def _on_progress_single(
                    pct: float, message: str, partial_run: dict[str, Any] | None
                ) -> None:
                    scaled = round(min(99.0, pct * 0.99), 1)
                    run.progress_pct = scaled
                    run.progress_message = f"[{ep_a.name}] {message}"
                    if partial_run is not None:
                        partial_runs_a.append(partial_run)
                        run.results = {"a": {"runs": list(partial_runs_a)}}
                    self.store.save_load_test_run(run)
                    await self._emit(
                        "load_test_progress",
                        {
                            "run_id": run.id,
                            "status": run.status,
                            "progress_pct": run.progress_pct,
                            "progress_message": run.progress_message,
                            "partial_run": partial_run,
                        },
                    )

                report_a = await run_benchmark_sweep(
                    base_url=ep_a.base_url,
                    model=ep_a.served_model_id,
                    api_key=ep_a.api_key,
                    concurrency_levels=config.concurrency_levels,
                    requests_per_level=config.requests_per_level,
                    max_tokens=config.max_tokens,
                    prompt_profile=config.prompt_profile,
                    domain=config.domain,
                    thinking=config.thinking,
                    warmup=config.warmup,
                    temperature=config.temperature,
                    timeout_s=config.timeout_s,
                    seed=config.seed,
                    on_progress=_on_progress_single,
                )
                run.results = {"a": report_a}

            elif config.mode == "ab":
                assert ep_a is not None and ep_b is not None
                partial_runs_a: list[dict[str, Any]] = []
                partial_runs_b: list[dict[str, Any]] = []

                async def _on_progress_a(
                    pct: float, message: str, partial_run: dict[str, Any] | None
                ) -> None:
                    scaled = round(min(50.0, pct * 0.5), 1)
                    run.progress_pct = scaled
                    run.progress_message = f"[A: {ep_a.name}] {message}"
                    if partial_run is not None:
                        partial_runs_a.append(partial_run)
                        run.results = {"a": {"runs": list(partial_runs_a)}}
                    self.store.save_load_test_run(run)
                    await self._emit(
                        "load_test_progress",
                        {
                            "run_id": run.id,
                            "status": run.status,
                            "progress_pct": run.progress_pct,
                            "progress_message": run.progress_message,
                            "side": "a",
                            "partial_run": partial_run,
                        },
                    )

                report_a = await run_benchmark_sweep(
                    base_url=ep_a.base_url,
                    model=ep_a.served_model_id,
                    api_key=ep_a.api_key,
                    concurrency_levels=config.concurrency_levels,
                    requests_per_level=config.requests_per_level,
                    max_tokens=config.max_tokens,
                    prompt_profile=config.prompt_profile,
                    domain=config.domain,
                    thinking=config.thinking,
                    warmup=config.warmup,
                    temperature=config.temperature,
                    timeout_s=config.timeout_s,
                    seed=config.seed,
                    on_progress=_on_progress_a,
                )
                run.results = {"a": report_a}
                self.store.save_load_test_run(run)

                async def _on_progress_b(
                    pct: float, message: str, partial_run: dict[str, Any] | None
                ) -> None:
                    scaled = round(min(99.0, 50.0 + pct * 0.49), 1)
                    run.progress_pct = scaled
                    run.progress_message = f"[B: {ep_b.name}] {message}"
                    if partial_run is not None:
                        partial_runs_b.append(partial_run)
                        run.results = {
                            "a": report_a,
                            "b": {"runs": list(partial_runs_b)},
                        }
                    self.store.save_load_test_run(run)
                    await self._emit(
                        "load_test_progress",
                        {
                            "run_id": run.id,
                            "status": run.status,
                            "progress_pct": run.progress_pct,
                            "progress_message": run.progress_message,
                            "side": "b",
                            "partial_run": partial_run,
                        },
                    )

                report_b = await run_benchmark_sweep(
                    base_url=ep_b.base_url,
                    model=ep_b.served_model_id,
                    api_key=ep_b.api_key,
                    concurrency_levels=config.concurrency_levels,
                    requests_per_level=config.requests_per_level,
                    max_tokens=config.max_tokens,
                    prompt_profile=config.prompt_profile,
                    domain=config.domain,
                    thinking=config.thinking,
                    warmup=config.warmup,
                    temperature=config.temperature,
                    timeout_s=config.timeout_s,
                    seed=config.seed,
                    on_progress=_on_progress_b,
                )
                comparison = compute_comparison(
                    report_a,
                    report_b,
                    baseline_id=ep_a.id,
                    baseline_label=run.endpoint_a_label or ep_a.name,
                    candidate_id=ep_b.id,
                    candidate_label=run.endpoint_b_label or ep_b.name,
                )
                run.results = {"a": report_a, "b": report_b}
                run.comparison = comparison.model_dump()

            elif config.mode == "gateway":
                partial_runs_gw: list[dict[str, Any]] = []

                async def _on_progress_gw(
                    pct: float, message: str, partial_run: dict[str, Any] | None
                ) -> None:
                    scaled = round(min(99.0, pct * 0.99), 1)
                    run.progress_pct = scaled
                    run.progress_message = f"[Gateway: {config.logical_model}] {message}"
                    if partial_run is not None:
                        partial_runs_gw.append(partial_run)
                        run.results = {"a": {"runs": list(partial_runs_gw)}}
                    self.store.save_load_test_run(run)
                    await self._emit(
                        "load_test_progress",
                        {
                            "run_id": run.id,
                            "status": run.status,
                            "progress_pct": run.progress_pct,
                            "progress_message": run.progress_message,
                            "partial_run": partial_run,
                        },
                    )

                report_gw = await run_benchmark_sweep(
                    base_url=self.gateway_base_url,
                    model=config.logical_model,
                    api_key="EMPTY",
                    concurrency_levels=config.concurrency_levels,
                    requests_per_level=config.requests_per_level,
                    max_tokens=config.max_tokens,
                    prompt_profile=config.prompt_profile,
                    domain=config.domain,
                    thinking=config.thinking,
                    warmup=config.warmup,
                    temperature=config.temperature,
                    timeout_s=config.timeout_s,
                    seed=config.seed,
                    on_progress=_on_progress_gw,
                )
                gateway_routing = _aggregate_gateway_routing(report_gw)
                shadow_stats = self.store.get_shadow_stats(config.logical_model).model_dump()
                run.results = {
                    "a": report_gw,
                    "gateway_routing": gateway_routing,
                    "shadow_stats": shadow_stats,
                }

            run.status = "completed"
            run.progress_pct = 100.0
            run.progress_message = "Completed"
            run.completed_at = utc_now_iso()
            self.store.save_load_test_run(run)
            await self._emit(
                "load_test_completed",
                {
                    "run_id": run.id,
                    "name": run.name,
                    "mode": run.mode,
                    "status": run.status,
                    "logical_model": run.logical_model,
                    "comparison": run.comparison,
                },
            )
            return run

        except asyncio.CancelledError:
            run.status = "cancelled"
            run.progress_message = "Cancelled"
            run.completed_at = utc_now_iso()
            self.store.save_load_test_run(run)
            await self._emit(
                "load_test_failed",
                {
                    "run_id": run.id,
                    "name": run.name,
                    "mode": run.mode,
                    "status": run.status,
                    "error": "Cancelled",
                },
            )
            if reraise_cancel:
                raise
            return run

        except Exception as exc:
            run.status = "failed"
            run.error = str(exc)
            run.progress_message = f"Failed: {exc}"
            run.completed_at = utc_now_iso()
            self.store.save_load_test_run(run)
            await self._emit(
                "load_test_failed",
                {
                    "run_id": run.id,
                    "name": run.name,
                    "mode": run.mode,
                    "status": run.status,
                    "error": run.error,
                },
            )
            return run

    def start_run(self, config: LoadTestConfig) -> LoadTestRun:
        """Validate config, persist a queued run, and schedule background execution."""
        run, ep_a, ep_b = self._prepare_run(config)
        task = asyncio.create_task(
            self._execute_run(run, ep_a, ep_b, reraise_cancel=False),
            name=f"load_test_{run.id}",
        )
        self._tasks[run.id] = task
        task.add_done_callback(lambda _t, rid=run.id: self._tasks.pop(rid, None))
        return run

    async def run_sync(self, config: LoadTestConfig) -> LoadTestRun:
        """Execute a load test run inline in the current event loop and return the final run."""
        run, ep_a, ep_b = self._prepare_run(config)
        return await self._execute_run(run, ep_a, ep_b, reraise_cancel=True)

    def cancel_run(self, run_id: str) -> bool:
        """Cancel a queued or running load test by ID."""
        task = self._tasks.get(run_id)
        if task is not None and not task.done():
            task.cancel()
            existing = self.store.get_load_test_run(run_id)
            if existing is not None and existing.status in ("queued", "running"):
                existing.status = "cancelled"
                existing.progress_message = "Cancelling..."
                existing.completed_at = utc_now_iso()
                self.store.save_load_test_run(existing)
            return True

        existing = self.store.get_load_test_run(run_id)
        if existing is not None and existing.status in ("queued", "running"):
            existing.status = "cancelled"
            existing.progress_message = "Cancelled"
            existing.completed_at = utc_now_iso()
            self.store.save_load_test_run(existing)
            return True
        return False

    def compare_runs(self, baseline_run_id: str, candidate_run_id: str) -> LoadTestComparison:
        """Compare any two stored LoadTestRun records (including imported historical runs)."""
        base_run = self.store.get_load_test_run(baseline_run_id)
        if base_run is None:
            raise ValueError(f"Baseline load test run not found: {baseline_run_id}")
        cand_run = self.store.get_load_test_run(candidate_run_id)
        if cand_run is None:
            raise ValueError(f"Candidate load test run not found: {candidate_run_id}")

        base_report = _extract_report_from_run(base_run, slot="a")
        if base_report is None:
            raise ValueError(f"Baseline run {baseline_run_id!r} has no benchmark report data.")

        if baseline_run_id == candidate_run_id and isinstance(cand_run.results.get("b"), dict):
            cand_report = cand_run.results["b"]
            cand_label = cand_run.endpoint_b_label or f"{cand_run.name} (B)"
        else:
            cand_report = _extract_report_from_run(cand_run, slot="a")
            cand_label = cand_run.endpoint_a_label or cand_run.name

        if cand_report is None:
            raise ValueError(f"Candidate run {candidate_run_id!r} has no benchmark report data.")

        base_label = base_run.endpoint_a_label or base_run.name
        return compute_comparison(
            base_report,
            cand_report,
            baseline_id=base_run.id,
            baseline_label=base_label,
            candidate_id=cand_run.id,
            candidate_label=cand_label,
        )

    async def shutdown(self) -> None:
        """Cancel all active background load test tasks and wait for clean teardown."""
        tasks = list(self._tasks.values())
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._tasks.clear()
