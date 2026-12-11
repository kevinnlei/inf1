"""Background and on-demand health monitoring for inference endpoints."""

from __future__ import annotations

import asyncio
import inspect
import logging
import time
from typing import Any

import httpx

from custom_infer.core.schemas import Endpoint, EndpointStatus
from custom_infer.core.store import ControlPlaneStore

logger = logging.getLogger(__name__)


def auth_headers(api_key: str | None) -> dict[str, str]:
    """Build Authorization header when an endpoint configures a real API key."""
    if api_key is None:
        return {}
    token = api_key.strip()
    if not token or token.upper() == "EMPTY":
        return {}
    return {"Authorization": f"Bearer {token}"}


async def emit_event(event_bus: Any | None, event: str, data: dict[str, Any]) -> None:
    """Publish an event to an optional sync or async event bus without failing callers."""
    if event_bus is None:
        return
    publish = getattr(event_bus, "publish", None)
    if not callable(publish):
        return
    try:
        result = publish(event, data)
        if inspect.isawaitable(result):
            await result
    except Exception:
        logger.debug("Event bus publish failed for %s", event, exc_info=True)


def _extract_first_model_id(payload: Any) -> str | None:
    """Extract the first served model ID from an OpenAI GET /models JSON response."""
    if not isinstance(payload, dict):
        return None
    items = payload.get("data")
    if not isinstance(items, list) or not items:
        return None
    first = items[0]
    if isinstance(first, dict):
        model_id = first.get("id")
        if isinstance(model_id, str) and model_id.strip():
            return model_id.strip()
    return None


class HealthMonitor:
    """Periodically probes registered endpoints via GET /models and updates store health."""

    def __init__(
        self,
        store: ControlPlaneStore,
        client: httpx.AsyncClient | None,
        event_bus: Any | None = None,
        interval_s: float = 15.0,
    ) -> None:
        self.store = store
        self.client = client
        self.event_bus = event_bus
        self.interval_s = max(1.0, float(interval_s))
        self._task: asyncio.Task[None] | None = None
        self._stop_event: asyncio.Event | None = None

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    async def check_endpoint(self, endpoint: Endpoint) -> Endpoint:
        """Probe a single endpoint via GET {base_url}/models and persist health state."""
        url = f"{endpoint.base_url.rstrip('/')}/models"
        headers = auth_headers(endpoint.api_key)
        start = time.perf_counter()

        status: EndpointStatus = "unreachable"
        latency_ms: float | None = None
        error: str | None = None
        served_model_id: str | None = None

        owns_client = self.client is None or self.client.is_closed
        client = (
            httpx.AsyncClient(timeout=httpx.Timeout(5.0, connect=5.0))
            if owns_client
            else self.client
        )
        assert client is not None

        try:
            resp = await client.get(url, headers=headers, timeout=5.0)
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
            if resp.status_code == 200:
                status = "healthy"
                error = None
                try:
                    served_model_id = _extract_first_model_id(resp.json())
                except Exception:
                    served_model_id = None
            else:
                status = "degraded"
                snippet = resp.text.strip().replace("\n", " ")[:160]
                error = f"HTTP {resp.status_code}: {snippet}" if snippet else f"HTTP {resp.status_code}"
        except (httpx.HTTPError, OSError) as exc:
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
            status = "unreachable"
            error = f"{type(exc).__name__}: {exc}"
        except Exception as exc:
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
            status = "unreachable"
            error = f"{type(exc).__name__}: {exc}"
        finally:
            if owns_client:
                await client.aclose()

        updated = self.store.update_endpoint_health(
            endpoint.id,
            status=status,
            latency_ms=latency_ms,
            error=error,
            served_model_id=served_model_id,
        )
        result = updated if updated is not None else endpoint.model_copy(
            update={
                "status": status,
                "last_health_latency_ms": latency_ms,
                "last_error": error,
                "served_model_id": served_model_id or endpoint.served_model_id,
            }
        )
        await emit_event(self.event_bus, "endpoint_updated", result.model_dump())
        return result

    async def check_all(self) -> list[Endpoint]:
        """Probe all non-stopped endpoints concurrently."""
        endpoints = self.store.list_endpoints(include_metrics=False)
        if not endpoints:
            return []

        results: list[Endpoint] = []
        active: list[Endpoint] = []
        active_indices: list[int] = []
        for idx, ep in enumerate(endpoints):
            results.append(ep)
            if ep.status == "stopped":
                continue
            # Do not overwrite an in-progress deployment ("starting") with "unreachable"
            # while its deploy job is still queued or running.
            if ep.status == "starting":
                job_id = ep.metadata.get("deploy_job_id") if isinstance(ep.metadata, dict) else None
                if isinstance(job_id, str) and job_id:
                    job = self.store.get_deploy_job(job_id)
                    if job is not None and job.status in ("queued", "running"):
                        continue
            active.append(ep)
            active_indices.append(idx)

        if not active:
            return results

        checked = await asyncio.gather(*(self.check_endpoint(ep) for ep in active))
        for idx, ep in zip(active_indices, checked):
            results[idx] = ep
        return results

    def start(self) -> None:
        """Start the background periodic health probe loop."""
        if self.running:
            return
        self._stop_event = asyncio.Event()
        self._task = asyncio.create_task(self._run_loop(), name="gateway-health-monitor")

    async def _run_loop(self) -> None:
        assert self._stop_event is not None
        while not self._stop_event.is_set():
            try:
                await self.check_all()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Health monitor cycle failed")
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self.interval_s)
            except asyncio.TimeoutError:
                continue

    async def stop(self) -> None:
        """Stop the background periodic health probe loop cleanly."""
        if self._stop_event is not None:
            self._stop_event.set()
        task = self._task
        self._task = None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        self._stop_event = None
