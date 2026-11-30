"""Worker HTTP I/O that cannot strand a pooled connection, plus the pool's leak check.

Production, 2026-11-30: a reserved proxy held 83 sockets to its worker in CLOSE_WAIT and every
request failed with ``httpx.PoolTimeout``. Two httpcore behaviours under cancellation leak a
connection, and both hold its pool slot (and socket) forever:

1. httpcore returns a connection to its pool inside anyio *shielded* cancel scopes. Those stop
   anyio cancellation but not a native ``Task.cancel()`` (``asyncio.timeout``, a cancelled Modal
   input, ``lease_task.cancel()``). A native cancel that lands inside that release (e.g. while a
   fully read response is being closed) leaves the connection ACTIVE and its request queued.
   ``run`` therefore executes each operation in its own task inside an anyio cancel scope and
   turns the caller's cancellation into cancelling that scope, which the shields do respect.
2. A cancellation (of either kind) that lands after a new connection's TLS handshake but before
   its first request starts leaves it in state NEW: never available, never idle, never expired,
   so the pool neither reuses nor closes it. ``reap`` closes such orphans, which no pool request
   holds, before every request.

The worker closes its end of a leaked connection, which is why the sockets sat in CLOSE_WAIT.
"""

import asyncio
import contextlib
import logging

import anyio

logger = logging.getLogger(__name__)

# How long a cancelled caller waits for the abandoned operation to release its connection. The
# release itself is bounded by httpx timeouts; the wait only makes a prompt cleanup observable.
RELEASE_GRACE_SECONDS = 5.0

# Abandoned operations still releasing their connection; held so they are never garbage collected.
_releasing: set[asyncio.Task] = set()


def releasing():
    """How many abandoned operations are still releasing their connection."""
    return len(_releasing)


def _retain(task, discard):
    _releasing.add(task)

    def finished(done):
        _releasing.discard(done)
        if done.cancelled() or done.exception() is not None:
            return
        if discard is not None:
            # The operation completed as its caller gave up (e.g. a streamed response arrived
            # after the cancel): nobody else will ever close what it produced.
            _retain(asyncio.ensure_future(run(discard, done.result(), cancellable=False)), None)

    task.add_done_callback(finished)


async def run(operation, *args, discard=None, cancellable=True):
    """``await operation(*args)`` without exposing httpx to the caller's native cancellation.

    On cancellation the operation is stopped through its anyio scope when ``cancellable`` (a
    request in flight), or left to finish when not (closing a response), and the caller's
    ``CancelledError`` is re-raised. ``discard(result)`` closes a result that arrives anyway.
    """
    scope = anyio.CancelScope()

    async def isolated():
        with scope:
            return await operation(*args)
        raise asyncio.CancelledError  # only reached when this scope was cancelled

    task = asyncio.ensure_future(isolated())
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        if cancellable:
            scope.cancel()
        _retain(task, discard)
        # A second cancellation here only stops the wait; the task is retained and finishes.
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.wait({task}, timeout=RELEASE_GRACE_SECONDS)
        raise


def _pool(client):
    return getattr(getattr(client, "_transport", None), "_pool", None)


def _orphans(pool):
    """Open connections no pool request holds that are neither idle nor closed (see 2.)."""
    held = {id(request.connection) for request in pool._requests}
    return [
        connection
        for connection in pool._connections
        if id(connection) not in held and not connection.is_idle() and not connection.is_closed()
    ]


async def reap(client):
    """Close orphaned connections so they free their pool slot and socket. Returns the count.

    Runs between requests on one event loop, so a connection being set up or used is always
    held by its pool request here; only a stranded one is unheld.
    """
    pool = _pool(client)
    if pool is None:  # an injected test transport has no connection pool
        return 0
    try:
        with pool._optional_thread_lock:
            orphans = _orphans(pool)
            for connection in orphans:
                pool._connections.remove(connection)
    except AttributeError:  # an httpcore without these internals: nothing to reap
        logger.warning("httpcore pool internals changed; orphaned connections are not reaped")
        return 0
    if orphans:
        # One non-cancellable operation for the whole batch: the orphans are already out of the
        # pool, so if a cancelled caller stopped this loop part-way, nothing would ever close the
        # rest. ``run`` keeps the batch running to completion after the caller gives up.
        await run(_close_all, orphans, cancellable=False)
    return len(orphans)


async def _close_all(connections):
    for connection in connections:
        with contextlib.suppress(Exception):
            await connection.aclose()


def stats(client):
    """Connections in a client's pool: total, idle, in use (an orphan counts as in use)."""
    pool = _pool(client)
    if pool is None:
        return None
    connections = list(pool.connections)
    idle = sum(connection.is_idle() for connection in connections)
    return {"connections": len(connections), "idle": idle, "in_use": len(connections) - idle}
