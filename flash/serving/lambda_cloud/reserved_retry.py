"""Retry a reserved H100 request once on another GPU when its worker fails it before any output.

Production, 2026-11-30: the vLLM engine on reserved slots 3 and 7 died (``EngineDeadError``)
three times in 80 minutes. Requests in flight failed with the engine, and Docker's restart of
the worker container then refused connections for the 2-3 minutes it took to reload the model;
the watchdog (one probe every 120 s, two failures to quarantine) caught up only as the worker came
back. Routers kept sending requests to the dead slot: about 1,150 of 1,224 serving WorkerErrors in
20 minutes were ``Lambda worker connection failed``.

A request whose worker failed it before any output (``WorkerError.retryable``, set by
``transport``) now runs once more on another routable slot:

- **retried**: the connection to the worker could not be opened (nothing was sent); the worker
  answered HTTP 5xx other than 504 (its engine failed the request); the connection broke after
  the request was sent but before a full response arrived; a stream that failed before its first
  event (an engine error line, a broken connection or an early end).
- **never retried**: timeouts after the worker accepted the request (504, or a read timeout:
  retrying would double a long wait), HTTP 4xx and validation errors, client cancellation
  (``CancelledError`` is not an ``Exception``), and any stream once an event reached the router.

Where it goes: a checkpoint to the next routable slot in its rendezvous order (workers load an
adapter on first use from the forwarded record), a base-model request to the least-loaded other
slot, a preferred model (27B) to another healthy slot or else its on-demand pool. With no other
routable slot the original error stands. At most one retry per request.

Billing: usage is recorded only by the router's HTTP layer, from the result (``generate``) or
from the first stream event onwards, under the request's one generation id. A failed attempt
returns neither, so a retried request is billed once, for the attempt that served it.

``FLASH_RESERVED_RETRY_ON_FAILURE`` (``1`` by default, ``0`` disables) is validated at import, so
an invalid value fails the deploy and router boot.
"""

import contextlib
import os

from .reserved_routing import _setting

RETRY_ENV = "FLASH_RESERVED_RETRY_ON_FAILURE"


def retry_on_failure(environ):
    """Whether retries are on, from ``environ``; an invalid value raises, failing router boot."""
    return _setting(environ, RETRY_ENV, True, {"0": False, "1": True}.get, lambda v: True, "0 or 1")


RETRY_ON_FAILURE = retry_on_failure(os.environ)


class NoRetrySlot(LookupError):
    """No routable slot other than the failed one is left for a retry."""


def retryable(exc):
    """Whether ``exc`` is a worker failure before any output. Duck-typed: the WorkerError
    arrives unpickled from the proxy's Modal call."""
    return getattr(exc, "retryable", False) is True


def in_flight(view, slot):
    """Count a generation on ``slot`` in ``view``'s router-local load; a no-op without a view
    or for a non-reserved engine (``slot`` None)."""
    return view.track(slot) if view is not None else contextlib.nullcontext()


async def _retries(view, model, slot, exc):
    """Whether a request that failed on ``slot`` with ``exc`` runs once more elsewhere."""
    return (
        RETRY_ON_FAILURE
        and view is not None
        and slot is not None
        and retryable(exc)
        and await view.can_retry(model, slot)
    )


async def _rerouted(view, routed, model, record, failed, exc):
    """(engine, slot) for the retry; re-raises ``exc`` when only the failed slot is left."""
    try:
        engine, slot = await routed(model, record, avoid=failed)
    except NoRetrySlot:
        raise exc from None
    view.note_retry(failed, slot, exc)
    return engine, slot


async def call(view, routed, model, record, run):
    """``await run(engine)`` on the routed engine, once more on another slot if the worker failed
    it before any output. ``routed(model, record, avoid=slot)`` -> (engine, slot or None)."""
    engine, slot = await routed(model, record)
    try:
        with in_flight(view, slot):
            return await run(engine)
    except Exception as exc:
        if not await _retries(view, model, slot, exc):
            raise
        failed, engine, slot = slot, *await _rerouted(view, routed, model, record, slot, exc)
    with in_flight(view, slot):
        result = await run(engine)
    view.retry_ok[failed] += 1
    return result


async def stream(view, routed, model, record, open_stream):
    """Yield the events of ``open_stream(engine)``; a worker failure before the first event
    reached the router runs once more on another slot with a fresh stream."""
    engine, slot = await routed(model, record)
    failed = None
    for attempt in range(2):
        events = open_stream(engine)
        received = False
        try:
            with in_flight(view, slot):
                async for event in events:
                    if not received and failed is not None:
                        view.retry_ok[failed] += 1
                    received = True
                    yield event
            return
        except Exception as exc:
            if attempt or received or not await _retries(view, model, slot, exc):
                raise
            failed, error = slot, exc
        finally:
            close = getattr(events, "aclose", None)
            if close is not None:
                await close()
        engine, slot = await _rerouted(view, routed, model, record, failed, error)
