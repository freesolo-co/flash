"""Best-effort, batched delivery of routed request rows to the backend.

``record`` never blocks and never raises: rows go into a bounded in-memory queue and a background
task posts them in batches of at most 100 to ``/api/routing/internal/requests``. A full queue or a
failed batch drops rows (counted and logged) rather than slowing or failing serving.
"""

import asyncio
import contextlib
import logging
from typing import Any

import httpx

logger = logging.getLogger(__name__)
MAX_BATCH_ROWS = 100
MAX_QUEUED_ROWS = 10_000
FLUSH_INTERVAL_SECONDS = 1.0
_POST_TIMEOUT_SECONDS = 10.0
_CLOSE_TIMEOUT_SECONDS = 5.0


class RouterRequestLog:
    def __init__(
        self,
        backend_url: str,
        internal_key: str,
        *,
        client: httpx.AsyncClient | None = None,
        max_queued: int = MAX_QUEUED_ROWS,
        flush_interval_seconds: float = FLUSH_INTERVAL_SECONDS,
    ) -> None:
        self._url = f"{backend_url.rstrip('/')}/api/routing/internal/requests"
        self._client = client or httpx.AsyncClient(timeout=_POST_TIMEOUT_SECONDS)
        self._headers = {"Authorization": f"Bearer {internal_key}"}
        self._queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=max_queued)
        self._flush_interval = flush_interval_seconds
        self._worker: asyncio.Task[None] | None = None
        # rows taken off the queue for the next batch; flushed on close if the worker is cancelled.
        self._pending: list[dict[str, Any]] = []
        self.dropped = 0

    def record(self, row: dict[str, Any]) -> None:
        try:
            loop = asyncio.get_running_loop()
            self._queue.put_nowait(row)
            if self._worker is None or self._worker.done():
                self._worker = loop.create_task(self._run())
        except asyncio.QueueFull:
            self.dropped += 1
            if self.dropped % 100 == 1:
                logger.warning("router_request_log_full dropped=%d", self.dropped)
        except Exception as exc:  # logging must never fail a request
            self.dropped += 1
            logger.warning("router_request_log_error kind=%s", type(exc).__name__)

    def _take_batch(self) -> list[dict[str, Any]]:
        batch, self._pending = self._pending, []
        while len(batch) < MAX_BATCH_ROWS and not self._queue.empty():
            batch.append(self._queue.get_nowait())
        return batch

    async def _post(self, batch: list[dict[str, Any]]) -> None:
        try:
            response = await self._client.post(
                self._url, json={"requests": batch}, headers=self._headers
            )
            response.raise_for_status()
        except Exception as exc:
            self.dropped += len(batch)
            logger.warning(
                "router_request_log_post_failed rows=%d kind=%s", len(batch), type(exc).__name__
            )

    async def _run(self) -> None:
        while True:
            self._pending.append(await self._queue.get())
            await asyncio.sleep(self._flush_interval)
            await self._post(self._take_batch())
            while self._queue.qsize() >= MAX_BATCH_ROWS:
                await self._post(self._take_batch())

    async def flush(self) -> None:
        while batch := self._take_batch():
            await self._post(batch)

    async def aclose(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
            with contextlib.suppress(BaseException):
                await self._worker
        with contextlib.suppress(Exception):
            await asyncio.wait_for(self.flush(), timeout=_CLOSE_TIMEOUT_SECONDS)
        await self._client.aclose()
