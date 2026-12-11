"""Starlette ASGI application factory and CLI entrypoint for the control plane."""

from __future__ import annotations

import argparse
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import inspect
import json
import logging
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, Response
from starlette.routing import Route
import uvicorn

from custom_infer.control_plane.api import API_VERSION, build_api_routes
from custom_infer.control_plane.events import EventBus
from custom_infer.core.store import ControlPlaneStore
from custom_infer.hardware import find_repo_root

logger = logging.getLogger(__name__)


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


def _load_gateway_router() -> type[Any]:
    try:
        from custom_infer.gateway import GatewayRouter

        return GatewayRouter
    except ImportError:
        from custom_infer.gateway.router import GatewayRouter

        return GatewayRouter


def _load_load_test_manager() -> type[Any]:
    try:
        from custom_infer.bench import LoadTestManager

        return LoadTestManager
    except ImportError:
        try:
            from custom_infer.bench.manager import LoadTestManager

            return LoadTestManager
        except ImportError:
            from custom_infer.bench.runner import LoadTestManager

            return LoadTestManager


def _load_deployment_manager() -> type[Any]:
    try:
        from custom_infer.deploy import DeploymentManager

        return DeploymentManager
    except ImportError:
        from custom_infer.deploy.manager import DeploymentManager

        return DeploymentManager


async def _v1_models(request: Request) -> Response:
    gateway = request.app.state.gateway
    return await _maybe_await(gateway.handle_models(request))


async def _v1_chat_completions(request: Request) -> Response:
    gateway = request.app.state.gateway
    return await _maybe_await(gateway.handle_chat_completions(request))


def _unbuilt_landing_html() -> str:
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>custom-infer Control Plane</title>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: #0b1020;
      color: #e5e7eb;
      margin: 0;
      padding: 3rem 1.5rem;
    }}
    main {{
      max-width: 720px;
      margin: 0 auto;
      background: #121a30;
      border: 1px solid #263252;
      border-radius: 12px;
      padding: 2rem;
    }}
    h1 {{ margin-top: 0; font-size: 1.5rem; color: #f9fafb; }}
    code {{
      background: #0b1020;
      padding: 0.15rem 0.4rem;
      border-radius: 4px;
      color: #93c5fd;
    }}
    ul {{ line-height: 1.8; }}
    a {{ color: #60a5fa; }}
  </style>
</head>
<body>
  <main>
    <h1>custom-infer Control Plane v{API_VERSION}</h1>
    <p>The control plane API and OpenAI-compatible gateway are running, but <code>web/dist</code> has not been built yet.</p>
    <p>Build the UI with <code>cd web &amp;&amp; npm install &amp;&amp; npm run build</code>, or run Vite in dev mode on <code>http://127.0.0.1:5173</code>.</p>
    <ul>
      <li><a href="/api/health">/api/health</a> &mdash; Health &amp; status</li>
      <li><a href="/api/models">/api/models</a> &mdash; Logical models, implementations, endpoints, and routing policies</li>
      <li><a href="/api/endpoints">/api/endpoints</a> &mdash; Registered inference endpoints</li>
      <li><a href="/v1/models">/v1/models</a> &mdash; OpenAI-compatible gateway model list</li>
    </ul>
  </main>
</body>
</html>
"""


def _build_spa_handler(web_dist_dir: Path | None = None):
    def _resolve_dist_dir() -> Path:
        return (web_dist_dir or (find_repo_root() / "web" / "dist")).resolve()

    async def serve_spa(request: Request) -> Response:
        rel_path = request.path_params.get("path", "").lstrip("/")

        # Never serve SPA fallback for unknown API or OpenAI gateway routes.
        if (
            rel_path == "api"
            or rel_path.startswith("api/")
            or rel_path == "v1"
            or rel_path.startswith("v1/")
        ):
            return JSONResponse({"detail": "Not found"}, status_code=404)

        dist_dir = _resolve_dist_dir()
        index_html = dist_dir / "index.html"
        if dist_dir.is_dir() and index_html.is_file():
            if rel_path:
                candidate = (dist_dir / rel_path).resolve()
                try:
                    is_inside = candidate.is_relative_to(dist_dir)
                except ValueError:
                    is_inside = False
                if is_inside and candidate.is_file():
                    return FileResponse(candidate)
                if rel_path.startswith("assets/"):
                    return JSONResponse({"detail": "Asset not found"}, status_code=404)
            return FileResponse(index_html)

        accept = request.headers.get("accept", "")
        if "application/json" in accept and "text/html" not in accept:
            return JSONResponse(
                {
                    "name": "custom-infer control plane",
                    "version": API_VERSION,
                    "status": "ok",
                    "ui_built": False,
                    "message": "Frontend not built yet. Run `cd web && npm install && npm run build` or start Vite on http://127.0.0.1:5173.",
                    "endpoints": {
                        "health": "/api/health",
                        "models": "/api/models",
                        "endpoints": "/api/endpoints",
                        "events": "/api/events",
                        "openai_models": "/v1/models",
                        "openai_chat": "/v1/chat/completions",
                    },
                }
            )
        return HTMLResponse(_unbuilt_landing_html())

    return serve_spa


async def _validation_exception_handler(request: Request, exc: Exception) -> Response:
    assert isinstance(exc, ValidationError)
    return JSONResponse({"detail": json.loads(exc.json())}, status_code=422)


async def _value_error_handler(request: Request, exc: Exception) -> Response:
    return JSONResponse({"detail": str(exc)}, status_code=400)


async def _lookup_error_handler(request: Request, exc: Exception) -> Response:
    detail = exc.args[0] if exc.args else str(exc) or "Resource not found"
    return JSONResponse({"detail": str(detail)}, status_code=404)


def create_app(
    *,
    db_path: str | Path | None = None,
    sim_mode: bool = False,
    enable_health_loop: bool = True,
    import_benchmarks: bool = True,
    gateway_base_url: str | None = None,
) -> Starlette:
    """Create and configure the control-plane Starlette ASGI application."""
    resolved_gateway_url = (gateway_base_url or "http://127.0.0.1:8080/v1").rstrip("/")

    @asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        GatewayRouter = _load_gateway_router()
        LoadTestManager = _load_load_test_manager()
        DeploymentManager = _load_deployment_manager()

        resolved_db_path = db_path
        if resolved_db_path is None and sim_mode:
            run_dir = find_repo_root() / ".run"
            run_dir.mkdir(parents=True, exist_ok=True)
            resolved_db_path = run_dir / "control_plane_sim.db"

        store = ControlPlaneStore(resolved_db_path)
        bus = EventBus()
        gateway = GatewayRouter(
            store,
            event_bus=bus,
            enable_health_loop=enable_health_loop,
        )
        load_test_manager = LoadTestManager(
            store,
            gateway_base_url=resolved_gateway_url,
            event_bus=bus,
        )
        deploy_manager = DeploymentManager(store, event_bus=bus)

        app.state.store = store
        app.state.event_bus = bus
        app.state.gateway = gateway
        app.state.load_test_manager = load_test_manager
        app.state.deploy_manager = deploy_manager
        app.state.sim_mode = sim_mode
        app.state.gateway_base_url = resolved_gateway_url

        try:
            if import_benchmarks:
                store.import_benchmark_jsons()
            await _maybe_await(deploy_manager.reconcile_on_startup(sim_mode=sim_mode))
            if sim_mode:
                await _maybe_await(deploy_manager.boot_default_simulators())
            elif enable_health_loop:
                # Probe any persisted real endpoints immediately before serving so UI state is 100% truthful
                await _maybe_await(gateway.health_monitor.check_all())
            await _maybe_await(gateway.start())
            yield
        finally:
            for name, fn in (
                ("load_test_manager.shutdown", load_test_manager.shutdown),
                ("deploy_manager.shutdown", deploy_manager.shutdown),
                ("gateway.stop", gateway.stop),
            ):
                try:
                    await _maybe_await(fn())
                except Exception:
                    logger.warning("Error during %s", name, exc_info=True)
            try:
                bus.close()
            except Exception:
                logger.warning("Error closing event bus", exc_info=True)
            try:
                store.close()
            except Exception:
                logger.warning("Error closing control plane store", exc_info=True)

    spa_handler = _build_spa_handler()

    routes: list[Route] = [
        *build_api_routes(),
        Route("/v1/models", _v1_models, methods=["GET"]),
        Route("/v1/chat/completions", _v1_chat_completions, methods=["POST"]),
        Route("/", spa_handler, methods=["GET", "HEAD"]),
        Route("/{path:path}", spa_handler, methods=["GET", "HEAD"]),
    ]

    middleware = [
        Middleware(
            CORSMiddleware,
            allow_origins=["http://127.0.0.1:5173", "http://localhost:5173", "*"],
            allow_credentials=False,
            allow_methods=["*"],
            allow_headers=["*"],
        ),
    ]

    exception_handlers = {
        ValidationError: _validation_exception_handler,
        ValueError: _value_error_handler,
        KeyError: _lookup_error_handler,
        LookupError: _lookup_error_handler,
    }

    return Starlette(
        debug=False,
        routes=routes,
        middleware=middleware,
        lifespan=lifespan,
        exception_handlers=exception_handlers,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="custom-infer-server",
        description="Run the custom-model-inferencing control plane & OpenAI gateway.",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host address (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Bind port (default: 8080)",
    )
    parser.add_argument(
        "--sim",
        action="store_true",
        help="Boot the default local baseline + custom simulator endpoints on startup",
    )
    parser.add_argument(
        "--db",
        default=None,
        help="Optional SQLite database file path (default: .run/control_plane.db)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    connect_host = "127.0.0.1" if args.host in ("0.0.0.0", "::", "") else args.host
    gateway_base_url = f"http://{connect_host}:{args.port}/v1"
    app = create_app(
        db_path=args.db,
        sim_mode=args.sim,
        gateway_base_url=gateway_base_url,
    )
    uvicorn.run(app, host=args.host, port=args.port)
    return 0
