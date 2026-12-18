"""Engine-side producer for the internal cancellable stream channel."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import queue as stdlib_queue
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any, Protocol, TypeVar

from flash.serving.src.stream_channel import _tasks
from flash.serving.src.stream_channel.protocol import (
    CLEANUP_SECONDS,
    CONTROL_PARTITION,
    CONTROL_POLL_SECONDS,
    DATA_PARTITION,
    PARTITION_TTL_SECONDS,
    ChannelErrorCode,
    ControlEnvelope,
    ControlSequenceValidator,
    DataEnvelope,
    StreamChannelError,
    TerminalManifest,
)

_T = TypeVar("_T")
logger = logging.getLogger(__name__)

# Token events are coalesced into one queue write of up to DELIVERY_EVENTS envelopes, held at most
# DELIVERY_SECONDS (as deepinfer's DELIVERY_TOKENS/DELIVERY_SECONDS). Each event keeps its own
# envelope and sequence, so the consumer sees the exact same stream. Everything up to and
# including the first delta, and every non-token event (ready, choice_finished, error, final),
# is written at once together with whatever is buffered before it.
DELIVERY_EVENTS = 16
DELIVERY_SECONDS = 0.05
_BATCHED_EVENT_TYPES = frozenset({"delta", "usage_progress"})
_NOT_READY = object()


class StreamGenerateOwner(Protocol):
    """The engine surface `stream_generate_call` drives on the replica."""

    engine: Any

    def _replica_identifier(self) -> str: ...

    def _stream_generate(
        self,
        payload_dict: dict[str, Any],
        record_dict: dict[str, Any] | None = None,
        expected_checkpoint: str | None = None,
        generation_id: str | None = None,
        *,
        pre_generate_check: Callable[[], Awaitable[None]] | None = None,
        resume: dict[str, Any] | None = None,
    ) -> AsyncIterator[dict[str, Any]]: ...


class _UnsettledGuardedOperation(Exception):
    def __init__(self, cause: BaseException) -> None:
        self.cause = cause
        super().__init__(str(cause))


async def _join_task(task: asyncio.Task[Any]) -> None:
    await _tasks.join_task(task, CLEANUP_SECONDS)


async def _stop_task(task: asyncio.Task[Any]) -> None:
    await _tasks.stop_task(task, CLEANUP_SECONDS)


async def _bounded_operation(operation: Awaitable[_T], timeout_seconds: float) -> _T:
    return await _tasks.bounded(operation, timeout_seconds, CLEANUP_SECONDS)


async def _finish_cleanup(operation: Awaitable[Any]) -> asyncio.CancelledError | None:
    return await _tasks.finish_cleanup(operation, CLEANUP_SECONDS)


class _LeaseWatch:
    def __init__(
        self,
        queue: Any,
        *,
        generation_id: str,
        invocation_nonce: str,
        function_call_id: str,
    ) -> None:
        self._queue = queue
        self._validator = ControlSequenceValidator(
            generation_id=generation_id,
            invocation_nonce=invocation_nonce,
            function_call_id=function_call_id,
        )
        self._latest: ControlEnvelope | None = None
        self._task: asyncio.Task[None] | None = None
        self._closed_error: BaseException | None = None
        self._consume_lock = asyncio.Lock()

    async def _consume(
        self,
        *,
        block: bool = True,
        timeout: float | None = None,  # noqa: ASYNC109
    ) -> bool:
        async with self._consume_lock:
            options: dict[str, Any] = {"partition": CONTROL_PARTITION}
            if not block:
                options["block"] = False
            elif timeout is not None:
                options["timeout"] = timeout
            local_timeout = (timeout or CONTROL_POLL_SECONDS) + CLEANUP_SECONDS
            try:
                raw = await _bounded_operation(
                    self._queue.get.aio(**options),
                    local_timeout,
                )
            except stdlib_queue.Empty:
                return False
            except TimeoutError as exc:
                logger.warning(
                    "Stream control read timed out: initial=%s budget_seconds=%s",
                    self._latest is None,
                    local_timeout,
                )
                raise StreamChannelError(
                    ChannelErrorCode.CHANNEL_FAULT,
                    "control channel read timed out",
                ) from exc
            if raw is None:
                return False
            self._latest = self._validator.accept(raw)
            return True

    async def admit(self) -> None:
        consumed = await self._consume(timeout=CONTROL_POLL_SECONDS)
        if not consumed:
            logger.warning("Stream admission failed: initial control lease is missing")
            raise StreamChannelError(ChannelErrorCode.CHANNEL_FAULT, "initial lease is missing")
        while self._latest is not None and self._latest.function_call_id is None:
            if await self._consume(block=False):
                continue
            if not await self._consume(timeout=CONTROL_POLL_SECONDS):
                self.check()
        while await self._consume(block=False):
            pass
        self.check()
        self._task = asyncio.create_task(self._run())

    async def _run(self) -> None:
        while True:
            await self.refresh_and_check()
            await self._consume(timeout=CONTROL_POLL_SECONDS)

    async def refresh_and_check(self) -> None:
        while await self._consume(block=False):
            pass
        self.check()

    def check(self) -> None:
        if self._closed_error is not None:
            raise self._closed_error
        task = self._task
        if task is not None and task.done() and not task.cancelled():
            exception = task.exception()
            if exception is not None:
                raise exception
            raise StreamChannelError(ChannelErrorCode.CHANNEL_FAULT, "lease watcher stopped")
        latest = self._latest
        if latest is None:
            raise StreamChannelError(ChannelErrorCode.CHANNEL_FAULT, "lease is missing")
        if latest.kind == "cancel":
            raise StreamChannelError(ChannelErrorCode.CANCELLED, "stream cancelled")
        if time.time() >= latest.lease_deadline_unix:
            raise StreamChannelError(ChannelErrorCode.LEASE_EXPIRED, "stream lease expired")

    async def guarded(
        self,
        operation: Awaitable[_T],
        *,
        abort: Callable[[], Awaitable[None]] | None = None,
        require_settled: bool = False,
    ) -> _T:
        operation_task = asyncio.ensure_future(operation)

        async def stop_operation() -> bool:
            operation_task.cancel()
            if abort is not None:
                with contextlib.suppress(Exception):
                    await _bounded_operation(abort(), CLEANUP_SECONDS)
            await _join_task(operation_task)
            return operation_task.done()

        try:
            self.check()
            if self._task is None:
                raise StreamChannelError(
                    ChannelErrorCode.CHANNEL_FAULT, "lease watcher is not running"
                )
        except Exception as exc:
            settled = await stop_operation()
            if require_settled and not settled:
                raise _UnsettledGuardedOperation(exc) from exc
            raise
        try:
            done, _ = await asyncio.wait(
                {operation_task, self._task},
                return_when=asyncio.FIRST_COMPLETED,
            )
        except asyncio.CancelledError:
            await stop_operation()
            raise
        if operation_task in done:
            return await operation_task
        await stop_operation()
        exception = self._task.exception()
        if exception is None:
            exception = StreamChannelError(ChannelErrorCode.CHANNEL_FAULT, "lease watcher stopped")
        if require_settled:
            raise _UnsettledGuardedOperation(exception) from exception
        raise exception

    async def close(self) -> None:
        if self._task is None:
            if self._closed_error is None:
                self._closed_error = StreamChannelError(
                    ChannelErrorCode.CHANNEL_FAULT, "lease watcher is closed"
                )
            return
        task = self._task
        if task.done() and not task.cancelled():
            self._closed_error = task.exception()
        if self._closed_error is None:
            self._closed_error = StreamChannelError(
                ChannelErrorCode.CHANNEL_FAULT, "lease watcher is closed"
            )
        self._task = None
        await _stop_task(task)


async def _close_stream(stream: Any) -> None:
    close = getattr(stream, "aclose", None)
    if close is None:
        return
    result = close()
    if inspect.isawaitable(result):
        await result


async def _abort_generation(owner: StreamGenerateOwner, generation_id: str) -> None:
    result = owner.engine.abort(generation_id)
    if inspect.isawaitable(result):
        await result


async def _put_data(queue: Any, envelope: DataEnvelope) -> None:
    await queue.put.aio(
        envelope.to_dict(),
        partition=DATA_PARTITION,
        partition_ttl=PARTITION_TTL_SECONDS,
    )


async def _put_data_batch(queue: Any, envelopes: list[DataEnvelope]) -> None:
    if len(envelopes) == 1:
        await _put_data(queue, envelopes[0])
        return
    await queue.put_many.aio(
        [envelope.to_dict() for envelope in envelopes],
        partition=DATA_PARTITION,
        partition_ttl=PARTITION_TTL_SECONDS,
    )


async def _next_event(stream: AsyncIterator[dict[str, Any]]) -> dict[str, Any]:
    return await anext(stream)


async def _await_next(task: asyncio.Task[Any], timeout: float | None) -> Any:  # noqa: ASYNC109
    """The next stream event, or _NOT_READY after ``timeout``; the read keeps running."""
    try:
        done, _ = await asyncio.wait({task}, timeout=timeout)
    except asyncio.CancelledError:
        task.cancel()
        raise
    if not done:
        return _NOT_READY
    return task.result()


class _EventWriter:
    """Writes one generation's events to the data partition, in order, one sequence each.

    Token events are coalesced (see DELIVERY_EVENTS); everything else is written at once together
    with whatever is buffered before it.
    """

    def __init__(
        self,
        queue: Any,
        lease: _LeaseWatch,
        abort: Callable[[], Awaitable[None]],
        *,
        generation_id: str,
        invocation_nonce: str,
        function_call_id: str,
        engine_replica_id: str,
    ) -> None:
        self._queue = queue
        self._lease = lease
        self._abort = abort
        self._generation_id = generation_id
        self._invocation_nonce = invocation_nonce
        self._function_call_id = function_call_id
        self._engine_replica_id = engine_replica_id
        self._loop = asyncio.get_running_loop()
        self._flush_at = 0.0
        self._content_delivered = False
        self.sequence = 0  # next sequence to write; the count of events written so far
        self.pending: list[dict[str, Any]] = []  # events read but not yet written, in order

    def flush_wait(self) -> float | None:
        """Seconds until buffered events are due, or None when nothing is buffered."""
        return max(0.0, self._flush_at - self._loop.time()) if self.pending else None

    def _envelope(self, offset: int, **fields: Any) -> DataEnvelope:
        return DataEnvelope(
            generation_id=self._generation_id,
            invocation_nonce=self._invocation_nonce,
            function_call_id=self._function_call_id,
            engine_replica_id=self._engine_replica_id,
            sequence=self.sequence + offset,
            **fields,
        )

    def _envelopes(self, events: list[dict[str, Any]], *, final: bool) -> list[DataEnvelope]:
        return [
            self._envelope(
                offset, kind="event", terminal=final and event.get("type") == "final", event=event
            )
            for offset, event in enumerate(events)
        ]

    async def flush(self) -> None:
        # Taken out of pending first: a write that fails is never attempted again. Its sequences
        # are spent even then, since the queue may have stored it: a later error must not reuse
        # them (the router accepts that error after a gap, never a repeated sequence).
        batch = self.pending[:]
        self.pending.clear()
        envelopes = self._envelopes(batch, final=True)
        self.sequence += len(batch)
        await self._lease.guarded(
            _put_data_batch(self._queue, envelopes),
            abort=self._abort,
            require_settled=True,
        )

    async def add(self, event: dict[str, Any]) -> bool:
        """Buffer or write one event; True once the final event has been written."""
        self.pending.append(event)
        kind = event.get("type")
        if kind == "final":
            await self.flush()
            return True
        if not self._content_delivered or kind not in _BATCHED_EVENT_TYPES:
            self._content_delivered = self._content_delivered or kind == "delta"
            await self.flush()
        elif len(self.pending) >= DELIVERY_EVENTS:
            await self.flush()
        elif len(self.pending) == 1:
            self._flush_at = self._loop.time() + DELIVERY_SECONDS
        return False

    async def publish_error(self, code: ChannelErrorCode) -> None:
        """Write the unwritten events, then the terminal error; raises if that write fails."""
        # Events read but never written still carry usage the router bills on failure.
        unwritten = self._envelopes(self.pending, final=False)
        self.sequence += len(unwritten)
        self.pending.clear()
        envelope = self._envelope(0, kind="error", terminal=True, error_code=code)
        await _bounded_operation(
            _put_data_batch(self._queue, [*unwritten, envelope]),
            CONTROL_POLL_SECONDS,
        )
        self.sequence += 1


def _channel_failure_code(
    exc: Exception, generation_started: bool, event_count: int
) -> ChannelErrorCode:
    if not isinstance(exc, StreamChannelError):
        return ChannelErrorCode.ENGINE_ERROR
    # Stable codes and phase only: never log prompts, queue contents or credentials.
    logger.warning(
        "Stream channel failed: code=%s generation_started=%s events=%s",
        exc.code.value,
        generation_started,
        event_count,
    )
    return exc.code


async def stream_generate_call(
    owner: StreamGenerateOwner,
    payload_dict: dict[str, Any],
    record_dict: dict[str, Any] | None,
    expected_checkpoint: str | None,
    generation_id: str,
    dispatch_deadline_unix: float,
    queue_id: str,
    invocation_nonce: str,
    resume: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one exact generation behind a leased queue channel."""
    import modal

    queue = modal.Queue.from_id(queue_id)
    function_call_id = modal.current_function_call_id()
    if not function_call_id:
        raise StreamChannelError(ChannelErrorCode.CHANNEL_FAULT, "function call id is unavailable")
    engine_replica_id = owner._replica_identifier()
    lease = _LeaseWatch(
        queue,
        generation_id=generation_id,
        invocation_nonce=invocation_nonce,
        function_call_id=function_call_id,
    )
    stream = None
    generation_may_have_started = False
    abort_attempted = False
    terminal_kind = "error"
    completed = False
    next_event: asyncio.Task[dict[str, Any]] | None = None

    async def pre_generate_check() -> None:
        nonlocal generation_may_have_started
        await lease.refresh_and_check()
        if time.time() >= dispatch_deadline_unix:
            raise StreamChannelError(
                ChannelErrorCode.DISPATCH_DEADLINE,
                "dispatch deadline expired before generation",
            )
        generation_may_have_started = True

    async def abort_if_started() -> None:
        nonlocal abort_attempted
        if not generation_may_have_started or completed or abort_attempted:
            return
        abort_attempted = True
        with contextlib.suppress(Exception):
            await _abort_generation(owner, generation_id)

    writer = _EventWriter(
        queue,
        lease,
        abort_if_started,
        generation_id=generation_id,
        invocation_nonce=invocation_nonce,
        function_call_id=function_call_id,
        engine_replica_id=engine_replica_id,
    )
    try:
        await lease.admit()
        if time.time() >= dispatch_deadline_unix:
            raise StreamChannelError(
                ChannelErrorCode.DISPATCH_DEADLINE,
                "dispatch deadline expired before hydration",
            )
        lease.check()
        stream = owner._stream_generate(
            payload_dict,
            record_dict,
            expected_checkpoint,
            generation_id,
            pre_generate_check=pre_generate_check,
            **({"resume": resume} if resume else {}),
        )
        while True:
            if next_event is None:
                next_event = asyncio.create_task(_next_event(stream))
            # With nothing buffered there is no flush deadline, so guard the read task itself: an
            # extra task layer here delays the next data write by a loop hop, and a cancel that
            # lands meanwhile is then seen before the write instead of during it.
            wait = writer.flush_wait()
            read = next_event if wait is None else _await_next(next_event, wait)
            try:
                event = await lease.guarded(read, abort=abort_if_started)
            except StopAsyncIteration:
                next_event = None
                break
            if event is _NOT_READY:
                await writer.flush()
                continue
            next_event = None
            if await writer.add(event):
                terminal_kind = "event"
                break
        if writer.pending:
            await writer.flush()
        if terminal_kind != "event":
            raise StreamChannelError(
                ChannelErrorCode.ENGINE_ERROR, "stream ended without final event"
            )
        completed = True
    except asyncio.CancelledError:
        raise
    except _UnsettledGuardedOperation as exc:
        raise exc.cause from None
    except Exception as exc:
        code = _channel_failure_code(exc, generation_may_have_started, writer.sequence)
        try:
            await writer.publish_error(code)
        except Exception:
            raise StreamChannelError(
                ChannelErrorCode.CHANNEL_FAULT,
                "failed to publish terminal channel error",
            ) from exc
        if not isinstance(exc, StreamChannelError):
            raise
    finally:
        cleanup_cancellation: asyncio.CancelledError | None = None
        if next_event is not None:
            # A read still in flight must stop before the generator can be closed; one that
            # refuses is retained (its result consumed), as guarded() does for its operation.
            # Cancel it once only: a read that guarded() already cancelled is just joined.
            if not next_event.done() and not next_event.cancelling():
                next_event.cancel()
            cleanup_cancellation = await _finish_cleanup(_join_task(next_event))
        if stream is not None:
            close_cancellation = await _finish_cleanup(_close_stream(stream))
            cleanup_cancellation = cleanup_cancellation or close_cancellation
        abort_cancellation = await _finish_cleanup(abort_if_started())
        cleanup_cancellation = cleanup_cancellation or abort_cancellation
        lease_cancellation = await _finish_cleanup(lease.close())
        cleanup_cancellation = cleanup_cancellation or lease_cancellation
        if cleanup_cancellation is not None:
            raise cleanup_cancellation

    manifest = TerminalManifest(
        generation_id=generation_id,
        invocation_nonce=invocation_nonce,
        function_call_id=function_call_id,
        engine_replica_id=engine_replica_id,
        final_sequence=writer.sequence - 1,
        terminal_kind=terminal_kind,
        event_count=writer.sequence,
    )
    return manifest.to_dict()
