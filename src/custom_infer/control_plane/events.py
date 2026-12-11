"""Async pub/sub event bus for control-plane Server-Sent Events (SSE).

Supports multiple concurrent SSE subscribers with bounded per-subscriber queues
and thread-safe / async-safe publishing so background threads and coroutines can
emit live updates without unbounded memory growth.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
import threading
from typing import Any

from pydantic import BaseModel

from custom_infer.core.schemas import ControlPlaneEvent

_STOP = object()


def _enqueue_drop_oldest(
    queue: asyncio.Queue[ControlPlaneEvent | object],
    item: ControlPlaneEvent | object,
) -> None:
    """Push item into a bounded asyncio.Queue, evicting the oldest item if full."""
    if queue.full():
        try:
            queue.get_nowait()
        except asyncio.QueueEmpty:
            pass
    try:
        queue.put_nowait(item)
    except asyncio.QueueFull:
        # Rare race if queue filled again between get_nowait and put_nowait
        try:
            queue.get_nowait()
            queue.put_nowait(item)
        except (asyncio.QueueEmpty, asyncio.QueueFull):
            pass


class _Subscription(AsyncIterator[ControlPlaneEvent]):
    """Bounded async iterator + async context manager for a single EventBus subscriber."""

    def __init__(self, bus: EventBus, maxsize: int) -> None:
        self._bus = bus
        self._queue: asyncio.Queue[ControlPlaneEvent | object] = asyncio.Queue(maxsize=maxsize)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._registered = False
        self._closed = False
        try:
            self._loop = asyncio.get_running_loop()
            self._bus._register(self._loop, self._queue)
            self._registered = True
        except RuntimeError:
            # Created outside a running loop; register on first __aiter__ / __anext__.
            pass

    def _ensure_registered(self) -> None:
        if not self._registered and not self._closed:
            self._loop = asyncio.get_running_loop()
            self._bus._register(self._loop, self._queue)
            self._registered = True

    def __aiter__(self) -> _Subscription:
        self._ensure_registered()
        return self

    async def __anext__(self) -> ControlPlaneEvent:
        if self._closed:
            raise StopAsyncIteration
        self._ensure_registered()
        try:
            item = await self._queue.get()
        except asyncio.CancelledError:
            self.close()
            raise
        if item is _STOP:
            self.close()
            raise StopAsyncIteration
        assert isinstance(item, ControlPlaneEvent)
        return item

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            if self._registered and self._loop is not None:
                self._bus._unregister(self._loop, self._queue)
                self._registered = False

    async def aclose(self) -> None:
        self.close()

    async def __aenter__(self) -> _Subscription:
        self._ensure_registered()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class EventBus:
    """Thread-safe and async-safe fan-out event bus for control-plane SSE streams."""

    def __init__(self, maxsize: int = 200) -> None:
        self._maxsize = max(1, int(maxsize))
        self._lock = threading.RLock()
        self._subscribers: set[tuple[asyncio.AbstractEventLoop, asyncio.Queue[ControlPlaneEvent | object]]] = set()
        self._closed = False

    @property
    def subscriber_count(self) -> int:
        with self._lock:
            return len(self._subscribers)

    def _register(
        self,
        loop: asyncio.AbstractEventLoop,
        queue: asyncio.Queue[ControlPlaneEvent | object],
    ) -> None:
        with self._lock:
            if self._closed:
                _enqueue_drop_oldest(queue, _STOP)
                return
            self._subscribers.add((loop, queue))

    def _unregister(
        self,
        loop: asyncio.AbstractEventLoop,
        queue: asyncio.Queue[ControlPlaneEvent | object],
    ) -> None:
        with self._lock:
            self._subscribers.discard((loop, queue))

    def subscribe(self) -> AsyncIterator[ControlPlaneEvent]:
        """Return an async iterator (also usable via `async with`) yielding ControlPlaneEvents."""
        return _Subscription(self, maxsize=self._maxsize)

    def _dispatch(self, item: ControlPlaneEvent | object) -> None:
        with self._lock:
            targets = list(self._subscribers)
        if not targets:
            return

        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        stale: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[ControlPlaneEvent | object]]] = []
        for loop, queue in targets:
            if loop.is_closed():
                stale.append((loop, queue))
                continue
            if running_loop is loop:
                _enqueue_drop_oldest(queue, item)
            else:
                try:
                    loop.call_soon_threadsafe(_enqueue_drop_oldest, queue, item)
                except RuntimeError:
                    stale.append((loop, queue))

        if stale:
            with self._lock:
                for entry in stale:
                    self._subscribers.discard(entry)

    def publish(self, event: str, data: dict[str, Any] | BaseModel | None = None) -> ControlPlaneEvent:
        """Publish an event to all active subscribers. Safe to call from any thread or coroutine."""
        if isinstance(data, BaseModel):
            payload = data.model_dump()
        elif data is None:
            payload = {}
        else:
            payload = dict(data)

        msg = ControlPlaneEvent(event=event, data=payload)
        self._dispatch(msg)
        return msg

    def close(self) -> None:
        """Close the bus and wake all active subscribers so SSE streams terminate cleanly."""
        with self._lock:
            self._closed = True
        self._dispatch(_STOP)
        with self._lock:
            self._subscribers.clear()
