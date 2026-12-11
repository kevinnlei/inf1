"""REST and SSE API route handlers for the custom-model-inferencing control plane."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from functools import wraps
import inspect
import json
import logging
import sqlite3
from typing import Any

from pydantic import BaseModel, Field, ValidationError
from sse_starlette.event import ServerSentEvent
from sse_starlette.sse import EventSourceResponse
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from custom_infer.control_plane.events import EventBus
from custom_infer.core.schemas import (
    DeployRequest,
    Endpoint,
    EndpointCreate,
    EndpointUpdate,
    LoadTestConfig,
    LogicalModelOverview,
    ModelImplInfo,
    PlaygroundRequest,
    RoutePolicy,
    RoutePolicyUpdate,
    utc_now_iso,
)
from custom_infer.core.store import ControlPlaneStore

logger = logging.getLogger(__name__)

API_VERSION = "0.2.0"
DEFAULT_LOGICAL_MODEL = "qwen35_35b_a3b"


class ScaffoldRequest(BaseModel):
    model_id: str = Field(min_length=1)
    impl_id: str = Field(min_length=1)
    from_impl_id: str | None = None


class LoadTestCompareRequest(BaseModel):
    baseline_id: str = Field(min_length=1)
    candidate_id: str = Field(min_length=1)


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


async def _parse_json_body(request: Request) -> dict[str, Any]:
    raw = await request.body()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON body: {exc.msg}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("Request body must be a JSON object")
    return parsed


def _parse_int_query(request: Request, name: str, default: int) -> int:
    raw = request.query_params.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Query parameter '{name}' must be an integer") from exc


def _not_found(detail: str) -> JSONResponse:
    return JSONResponse({"detail": detail}, status_code=404)


def _handle_api_errors(
    fn: Callable[[Request], Awaitable[Response]],
) -> Callable[[Request], Awaitable[Response]]:
    @wraps(fn)
    async def wrapper(request: Request) -> Response:
        try:
            return await fn(request)
        except ValidationError as exc:
            return JSONResponse({"detail": json.loads(exc.json())}, status_code=422)
        except (KeyError, LookupError, FileNotFoundError) as exc:
            detail = exc.args[0] if exc.args else str(exc) or "Resource not found"
            return JSONResponse({"detail": str(detail)}, status_code=404)
        except (FileExistsError, sqlite3.IntegrityError) as exc:
            return JSONResponse({"detail": str(exc)}, status_code=409)
        except ValueError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=400)

    return wrapper


def _list_impl_infos() -> list[ModelImplInfo]:
    from custom_infer.models.registry import list_impl_infos

    return list(list_impl_infos())


def _scaffold_impl(model_id: str, impl_id: str, from_impl_id: str | None) -> ModelImplInfo:
    from custom_infer.models.registry import list_impl_infos, scaffold_implementation

    result = scaffold_implementation(
        model_id,
        impl_id,
        from_impl_id=from_impl_id,
    )
    if isinstance(result, ModelImplInfo):
        return result
    if hasattr(result, "spec") and hasattr(result.spec, "to_info"):
        return result.spec.to_info()
    if isinstance(result, dict):
        return ModelImplInfo(**result)

    target_key = f"{model_id}/{impl_id}"
    for info in list_impl_infos():
        if info.key == target_key:
            return info
    raise LookupError(f"Scaffolded implementation not found: {target_key}")


# ---------------------------------------------------------------------------
# Health & Model Registry
# ---------------------------------------------------------------------------


@_handle_api_errors
async def api_health(request: Request) -> Response:
    store: ControlPlaneStore = request.app.state.store
    sim_mode = bool(getattr(request.app.state, "sim_mode", False))
    all_eps = store.list_endpoints(include_metrics=False)
    sim_count = sum(1 for e in all_eps if e.deploy_mode == "simulator")
    real_count = len(all_eps) - sim_count
    return JSONResponse(
        {
            "status": "ok",
            "version": API_VERSION,
            "sim_mode": sim_mode,
            "endpoints_count": len(all_eps),
            "real_endpoints_count": real_count,
            "simulator_endpoints_count": sim_count,
        }
    )


@_handle_api_errors
async def api_colab_status(request: Request) -> Response:
    deploy_manager = request.app.state.deploy_manager
    status = await _maybe_await(deploy_manager.get_colab_status())
    return JSONResponse(status.model_dump() if hasattr(status, "model_dump") else status)


@_handle_api_errors
async def api_list_implementations(request: Request) -> Response:
    infos = _list_impl_infos()
    return JSONResponse([info.model_dump() for info in infos])


@_handle_api_errors
async def api_scaffold_implementation(request: Request) -> Response:
    body = await _parse_json_body(request)
    req = ScaffoldRequest.model_validate(body)
    info = _scaffold_impl(req.model_id, req.impl_id, req.from_impl_id)
    event_bus: EventBus | None = getattr(request.app.state, "event_bus", None)
    if event_bus is not None:
        event_bus.publish("implementation_created", info.model_dump())
    return JSONResponse(info.model_dump(), status_code=201)


@_handle_api_errors
async def api_list_models(request: Request) -> Response:
    store: ControlPlaneStore = request.app.state.store
    impls = _list_impl_infos()
    endpoints = store.list_endpoints(include_metrics=True)
    policies = store.list_route_policies()

    model_ids: set[str] = {DEFAULT_LOGICAL_MODEL}
    impls_by_model: dict[str, list[ModelImplInfo]] = {}
    for info in impls:
        model_ids.add(info.model_id)
        impls_by_model.setdefault(info.model_id, []).append(info)

    endpoints_by_model: dict[str, list[Endpoint]] = {}
    for ep in endpoints:
        model_ids.add(ep.logical_model)
        endpoints_by_model.setdefault(ep.logical_model, []).append(ep)

    policies_by_model: dict[str, RoutePolicy] = {}
    for pol in policies:
        model_ids.add(pol.logical_model)
        policies_by_model[pol.logical_model] = pol

    ordered_models = sorted(
        model_ids,
        key=lambda m: (0 if m == DEFAULT_LOGICAL_MODEL else 1, m),
    )

    overviews: list[LogicalModelOverview] = []
    for lm in ordered_models:
        policy = policies_by_model.get(lm) or store.get_route_policy(lm)
        overviews.append(
            LogicalModelOverview(
                logical_model=lm,
                implementations=impls_by_model.get(lm, []),
                endpoints=endpoints_by_model.get(lm, []),
                policy=policy,
            )
        )
    return JSONResponse([ov.model_dump() for ov in overviews])


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@_handle_api_errors
async def api_list_endpoints(request: Request) -> Response:
    store: ControlPlaneStore = request.app.state.store
    logical_model = request.query_params.get("logical_model") or None
    endpoints = store.list_endpoints(logical_model=logical_model, include_metrics=True)
    return JSONResponse([ep.model_dump() for ep in endpoints])


@_handle_api_errors
async def api_create_endpoint(request: Request) -> Response:
    store: ControlPlaneStore = request.app.state.store
    event_bus: EventBus = request.app.state.event_bus
    gateway = getattr(request.app.state, "gateway", None)

    body = await _parse_json_body(request)
    payload = EndpointCreate.model_validate(body)
    ep = store.create_endpoint(payload)

    if gateway is not None and hasattr(gateway, "check_endpoint_health"):
        try:
            checked = await _maybe_await(gateway.check_endpoint_health(ep.id))
            if isinstance(checked, Endpoint):
                ep = checked
        except Exception:
            logger.debug("Immediate health check failed for endpoint %s", ep.id, exc_info=True)

    ep = store.get_endpoint(ep.id, include_metrics=True) or ep
    event_bus.publish("endpoint_updated", ep.model_dump())
    return JSONResponse(ep.model_dump(), status_code=201)


@_handle_api_errors
async def api_update_endpoint(request: Request) -> Response:
    store: ControlPlaneStore = request.app.state.store
    event_bus: EventBus = request.app.state.event_bus
    endpoint_id = request.path_params["id"]

    body = await _parse_json_body(request)
    patch = EndpointUpdate.model_validate(body)
    updated = store.update_endpoint(endpoint_id, patch)
    if updated is None:
        return _not_found(f"Endpoint not found: {endpoint_id}")

    event_bus.publish("endpoint_updated", updated.model_dump())
    return JSONResponse(updated.model_dump())


@_handle_api_errors
async def api_delete_endpoint(request: Request) -> Response:
    store: ControlPlaneStore = request.app.state.store
    event_bus: EventBus = request.app.state.event_bus
    deploy_manager = getattr(request.app.state, "deploy_manager", None)
    endpoint_id = request.path_params["id"]

    existing = store.get_endpoint(endpoint_id, include_metrics=False)
    if existing is None:
        return _not_found(f"Endpoint not found: {endpoint_id}")

    if existing.managed and deploy_manager is not None and hasattr(deploy_manager, "stop_endpoint"):
        try:
            await _maybe_await(deploy_manager.stop_endpoint(endpoint_id))
        except Exception:
            logger.warning("Failed to stop managed endpoint %s", endpoint_id, exc_info=True)

    deleted = store.delete_endpoint(endpoint_id)
    if not deleted:
        return _not_found(f"Endpoint not found: {endpoint_id}")

    event_bus.publish(
        "endpoint_updated",
        {
            "id": endpoint_id,
            "logical_model": existing.logical_model,
            "deleted": True,
        },
    )
    policy = store.get_route_policy(existing.logical_model)
    event_bus.publish("route_updated", policy.model_dump())
    return JSONResponse({"deleted": True})


@_handle_api_errors
async def api_check_endpoint_health(request: Request) -> Response:
    store: ControlPlaneStore = request.app.state.store
    gateway = request.app.state.gateway
    endpoint_id = request.path_params["id"]

    existing = store.get_endpoint(endpoint_id, include_metrics=False)
    if existing is None:
        return _not_found(f"Endpoint not found: {endpoint_id}")

    checked = await _maybe_await(gateway.check_endpoint_health(endpoint_id))
    if checked is None:
        return _not_found(f"Endpoint not found: {endpoint_id}")

    refreshed = store.get_endpoint(endpoint_id, include_metrics=True) or checked
    return JSONResponse(refreshed.model_dump())


@_handle_api_errors
async def api_clear_failed_endpoints(request: Request) -> Response:
    deploy_manager = request.app.state.deploy_manager
    cleared = await _maybe_await(deploy_manager.clear_failed_endpoints())
    return JSONResponse({"cleared": cleared})


@_handle_api_errors
async def api_list_routes(request: Request) -> Response:
    store: ControlPlaneStore = request.app.state.store
    policies = store.list_route_policies()
    return JSONResponse([p.model_dump() for p in policies])


@_handle_api_errors
async def api_get_route(request: Request) -> Response:
    store: ControlPlaneStore = request.app.state.store
    logical_model = request.path_params["logical_model"]
    policy = store.get_route_policy(logical_model)
    return JSONResponse(policy.model_dump())


@_handle_api_errors
async def api_put_route(request: Request) -> Response:
    store: ControlPlaneStore = request.app.state.store
    event_bus: EventBus = request.app.state.event_bus
    logical_model = request.path_params["logical_model"]

    body = await _parse_json_body(request)
    update = RoutePolicyUpdate.model_validate(body)
    policy = store.upsert_route_policy(logical_model, update)
    event_bus.publish("route_updated", policy.model_dump())
    return JSONResponse(policy.model_dump())


# ---------------------------------------------------------------------------
# Telemetry & Shadow Pairs
# ---------------------------------------------------------------------------


@_handle_api_errors
async def api_list_requests(request: Request) -> Response:
    store: ControlPlaneStore = request.app.state.store
    logical_model = request.query_params.get("logical_model") or None
    endpoint_id = request.query_params.get("endpoint_id") or None
    role = request.query_params.get("role") or None
    limit = _parse_int_query(request, "limit", 100)
    logs = store.list_request_logs(
        logical_model=logical_model,
        endpoint_id=endpoint_id,
        role=role,
        limit=limit,
    )
    return JSONResponse([log.model_dump() for log in logs])


@_handle_api_errors
async def api_list_shadow_pairs(request: Request) -> Response:
    store: ControlPlaneStore = request.app.state.store
    logical_model = request.query_params.get("logical_model") or None
    limit = _parse_int_query(request, "limit", 50)
    pairs = store.list_shadow_pairs(logical_model=logical_model, limit=limit)
    return JSONResponse([pair.model_dump() for pair in pairs])


@_handle_api_errors
async def api_shadow_stats(request: Request) -> Response:
    store: ControlPlaneStore = request.app.state.store
    logical_model = request.path_params["logical_model"]
    limit = _parse_int_query(request, "limit", 200)
    stats = store.get_shadow_stats(logical_model, limit=limit)
    return JSONResponse(stats.model_dump())


# ---------------------------------------------------------------------------
# Load Tests
# ---------------------------------------------------------------------------


@_handle_api_errors
async def api_list_load_tests(request: Request) -> Response:
    store: ControlPlaneStore = request.app.state.store
    limit = _parse_int_query(request, "limit", 50)
    runs = store.list_load_test_runs(limit=limit)
    return JSONResponse([r.model_dump() for r in runs])


@_handle_api_errors
async def api_start_load_test(request: Request) -> Response:
    load_test_manager = request.app.state.load_test_manager
    body = await _parse_json_body(request)
    cfg = LoadTestConfig.model_validate(body)
    run = await _maybe_await(load_test_manager.start_run(cfg))
    return JSONResponse(run.model_dump(), status_code=201)


@_handle_api_errors
async def api_get_load_test(request: Request) -> Response:
    store: ControlPlaneStore = request.app.state.store
    run_id = request.path_params["id"]
    run = store.get_load_test_run(run_id)
    if run is None:
        return _not_found(f"Load test run not found: {run_id}")
    return JSONResponse(run.model_dump())


@_handle_api_errors
async def api_delete_load_test(request: Request) -> Response:
    store: ControlPlaneStore = request.app.state.store
    load_test_manager = getattr(request.app.state, "load_test_manager", None)
    run_id = request.path_params["id"]

    existing = store.get_load_test_run(run_id)
    if existing is None:
        return _not_found(f"Load test run not found: {run_id}")

    if (
        existing.status in ("queued", "running")
        and load_test_manager is not None
        and hasattr(load_test_manager, "cancel_run")
    ):
        try:
            await _maybe_await(load_test_manager.cancel_run(run_id))
        except Exception:
            logger.warning("Failed to cancel load test run %s", run_id, exc_info=True)

    deleted = store.delete_load_test_run(run_id)
    if not deleted:
        return _not_found(f"Load test run not found: {run_id}")
    return JSONResponse({"deleted": True})


@_handle_api_errors
async def api_compare_load_tests(request: Request) -> Response:
    load_test_manager = request.app.state.load_test_manager
    body = await _parse_json_body(request)
    req = LoadTestCompareRequest.model_validate(body)
    comparison = await _maybe_await(
        load_test_manager.compare_runs(req.baseline_id, req.candidate_id)
    )
    return JSONResponse(comparison.model_dump())


# ---------------------------------------------------------------------------
# Deployment & Simulators
# ---------------------------------------------------------------------------


@_handle_api_errors
async def api_start_deploy(request: Request) -> Response:
    deploy_manager = request.app.state.deploy_manager
    body = await _parse_json_body(request)
    req = DeployRequest.model_validate(body)
    job = await _maybe_await(deploy_manager.start_deploy(req))
    return JSONResponse(job.model_dump(), status_code=201)


@_handle_api_errors
async def api_list_deploy_jobs(request: Request) -> Response:
    store: ControlPlaneStore = request.app.state.store
    limit = _parse_int_query(request, "limit", 30)
    jobs = store.list_deploy_jobs(limit=limit)
    return JSONResponse([j.model_dump() for j in jobs])


@_handle_api_errors
async def api_get_deploy_job(request: Request) -> Response:
    store: ControlPlaneStore = request.app.state.store
    job_id = request.path_params["id"]
    job = store.get_deploy_job(job_id)
    if job is None:
        return _not_found(f"Deploy job not found: {job_id}")
    return JSONResponse(job.model_dump())


@_handle_api_errors
async def api_deploy_sim_pair(request: Request) -> Response:
    store: ControlPlaneStore = request.app.state.store
    event_bus: EventBus = request.app.state.event_bus
    deploy_manager = request.app.state.deploy_manager

    eps = await _maybe_await(deploy_manager.boot_default_simulators())
    logical_models: set[str] = set()
    for ep in eps:
        logical_models.add(ep.logical_model)
        event_bus.publish("endpoint_updated", ep.model_dump())

    for lm in sorted(logical_models or {DEFAULT_LOGICAL_MODEL}):
        policy = store.get_route_policy(lm)
        event_bus.publish("route_updated", policy.model_dump())

    return JSONResponse({"endpoints": [ep.model_dump() for ep in eps]})


@_handle_api_errors
async def api_stop_simulators(request: Request) -> Response:
    deploy_manager = request.app.state.deploy_manager
    purged = await _maybe_await(deploy_manager.purge_simulators())
    return JSONResponse({"purged": purged})


@_handle_api_errors
async def api_playground(request: Request) -> Response:
    gateway = request.app.state.gateway
    body = await _parse_json_body(request)
    req = PlaygroundRequest.model_validate(body)
    resp = await _maybe_await(gateway.run_playground(req))
    return JSONResponse(resp.model_dump())


async def api_events(request: Request) -> Response:
    event_bus: EventBus = request.app.state.event_bus

    async def event_generator() -> AsyncIterator[dict[str, str]]:
        subscription = event_bus.subscribe()
        try:
            async for ev in subscription:
                if await request.is_disconnected():
                    break
                yield {
                    "event": ev.event,
                    "data": json.dumps(ev.data, default=str),
                }
        finally:
            await subscription.aclose()

    return EventSourceResponse(
        event_generator(),
        ping=15,
        ping_message_factory=lambda: ServerSentEvent(
            event="ping",
            data=json.dumps({"timestamp": utc_now_iso()}),
        ),
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


def build_api_routes() -> list[Route]:
    """Return the complete list of Starlette Route definitions for /api/*."""
    return [
        Route("/api/health", api_health, methods=["GET"]),
        Route("/api/colab/status", api_colab_status, methods=["GET"]),
        Route("/api/implementations", api_list_implementations, methods=["GET"]),
        Route("/api/implementations/scaffold", api_scaffold_implementation, methods=["POST"]),
        Route("/api/models", api_list_models, methods=["GET"]),
        Route("/api/endpoints", api_list_endpoints, methods=["GET"]),
        Route("/api/endpoints", api_create_endpoint, methods=["POST"]),
        Route("/api/endpoints/clear-failed", api_clear_failed_endpoints, methods=["POST"]),
        Route("/api/endpoints/{id:str}", api_update_endpoint, methods=["PATCH"]),
        Route("/api/endpoints/{id:str}", api_delete_endpoint, methods=["DELETE"]),
        Route("/api/endpoints/{id:str}/health", api_check_endpoint_health, methods=["POST"]),
        Route("/api/routes", api_list_routes, methods=["GET"]),
        Route("/api/routes/{logical_model:str}", api_get_route, methods=["GET"]),
        Route("/api/routes/{logical_model:str}", api_put_route, methods=["PUT"]),
        Route("/api/requests", api_list_requests, methods=["GET"]),
        Route("/api/shadow-pairs", api_list_shadow_pairs, methods=["GET"]),
        Route("/api/shadow-stats/{logical_model:str}", api_shadow_stats, methods=["GET"]),
        Route("/api/load-tests", api_list_load_tests, methods=["GET"]),
        Route("/api/load-tests", api_start_load_test, methods=["POST"]),
        Route("/api/load-tests/compare", api_compare_load_tests, methods=["POST"]),
        Route("/api/load-tests/{id:str}", api_get_load_test, methods=["GET"]),
        Route("/api/load-tests/{id:str}", api_delete_load_test, methods=["DELETE"]),
        Route("/api/deploy", api_start_deploy, methods=["POST"]),
        Route("/api/deploy/jobs", api_list_deploy_jobs, methods=["GET"]),
        Route("/api/deploy/jobs/{id:str}", api_get_deploy_job, methods=["GET"]),
        Route("/api/deploy/sim-pair", api_deploy_sim_pair, methods=["POST"]),
        Route("/api/deploy/stop-sims", api_stop_simulators, methods=["POST"]),
        Route("/api/playground", api_playground, methods=["POST"]),
        Route("/api/events", api_events, methods=["GET"]),
    ]
