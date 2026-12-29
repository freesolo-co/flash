"""Best-effort, batched delivery of routed request rows to the backend.

``record`` never blocks and never raises: rows go into a bounded in-memory queue and a background
task posts them in batches of at most 100 to ``/api/routing/internal/requests``. A full queue or a
failed batch drops rows (counted and logged) rather than slowing or failing serving.

The queue is bounded in bytes as well as rows: a payload larger than the backend stores
(``MAX_STORED_PAYLOAD_BYTES``) is logged as null, and batches are cut at ``MAX_BATCH_BYTES``.
"""

import asyncio
import contextlib
import json
import logging
from typing import Any

import httpx

logger = logging.getLogger(__name__)
MAX_BATCH_ROWS = 100
MAX_QUEUED_ROWS = 10_000
# the backend stores a request/response payload larger than this (as JSON) as null.
MAX_STORED_PAYLOAD_BYTES = 512 * 1024
MAX_QUEUED_BYTES = 256 * 1024 * 1024
MAX_BATCH_BYTES = 8 * 1024 * 1024
_PAYLOAD_FIELDS = ("request_payload", "response_payload")
# allowance for a row's non-payload columns.
_ROW_OVERHEAD_BYTES = 2048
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
        max_queued_bytes: int = MAX_QUEUED_BYTES,
        flush_interval_seconds: float = FLUSH_INTERVAL_SECONDS,
    ) -> None:
        self._url = f"{backend_url.rstrip('/')}/api/routing/internal/requests"
        self._client = client or httpx.AsyncClient(timeout=_POST_TIMEOUT_SECONDS)
        self._headers = {"Authorization": f"Bearer {internal_key}"}
        # (row, estimated JSON bytes) pairs.
        self._queue: asyncio.Queue[tuple[dict[str, Any], int]] = asyncio.Queue(maxsize=max_queued)
        self._max_queued_bytes = max_queued_bytes
        self._queued_bytes = 0
        self._flush_interval = flush_interval_seconds
        self._worker: asyncio.Task[None] | None = None
        # rows taken off the queue for the next batch; flushed on close if the worker is cancelled.
        self._pending: list[tuple[dict[str, Any], int]] = []
        self.dropped = 0

    def _full(self) -> None:
        self.dropped += 1
        if self.dropped % 100 == 1:
            logger.warning("router_request_log_full dropped=%d", self.dropped)

    def record(self, row: dict[str, Any]) -> None:
        try:
            loop = asyncio.get_running_loop()
            row, size = _bounded(row)
            if self._queued_bytes + size > self._max_queued_bytes:
                self._full()
                return
            self._queue.put_nowait((row, size))
            self._queued_bytes += size
            if self._worker is None or self._worker.done():
                self._worker = loop.create_task(self._run())
        except asyncio.QueueFull:
            self._full()
        except Exception as exc:  # logging must never fail a request
            self.dropped += 1
            logger.warning("router_request_log_error kind=%s", type(exc).__name__)

    def _take_batch(self) -> list[dict[str, Any]]:
        taken, self._pending = self._pending, []
        size = sum(item[1] for item in taken)
        while len(taken) < MAX_BATCH_ROWS and not self._queue.empty():
            item = self._queue.get_nowait()
            self._queued_bytes -= item[1]
            if taken and size + item[1] > MAX_BATCH_BYTES:
                self._pending.append(item)  # opens the next batch
                break
            taken.append(item)
            size += item[1]
        return [row for row, _ in taken]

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
            if not self._pending:
                item = await self._queue.get()
                self._queued_bytes -= item[1]
                self._pending.append(item)
            await asyncio.sleep(self._flush_interval)
            await self._post(self._take_batch())
            while self._pending or self._queue.qsize() >= MAX_BATCH_ROWS:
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


def _json_size(value: Any) -> int:
    # Match httpx's JSON encoder: a bad row must not poison a whole batch.
    return len(
        json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    )


def _bounded(row: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """The row with oversized payloads nulled (as the backend would store them), and its size."""
    metadata = {k: v for k, v in row.items() if k not in _PAYLOAD_FIELDS}
    # Leave room for the two field names, nulls, delimiters and batch envelope.
    size = max(_ROW_OVERHEAD_BYTES, _json_size(metadata) + 128)
    for name in _PAYLOAD_FIELDS:
        if row.get(name) is None:
            continue
        payload_size = _json_size(row[name])
        if payload_size > MAX_STORED_PAYLOAD_BYTES:
            row = {**row, name: None}
        else:
            size += payload_size
    return row, size
