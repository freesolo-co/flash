"""Router-local fast failover off a reserved worker that refuses connections.

Production, 2026-11-30: the vLLM engine on reserved slots 3 and 7 died (``EngineDeadError``)
three times in 80 minutes; each time Docker restarted the worker container, which refused
connections for the 2-3 minutes it took to reload the model. The watchdog probes every
``WATCHDOG_PERIOD_SECONDS`` and quarantines only after two failed probes, so it marked a slot
failed at most once, as the worker was coming back, while routers kept sending it requests: 1,157
of 1,224 serving WorkerErrors in 20 minutes were ``Lambda worker connection failed``.

Each router now reacts to its own evidence:

- **Exclusion.** A *connection* failure from a slot (``WorkerError.connect_failed``: the TCP
  connect or TLS handshake to the worker failed or timed out, so no request was sent) excludes
  that slot from this router's routing for ``FLASH_RESERVED_FAILOVER_SECONDS``. A timeout after
  the worker accepted the request, an HTTP error status or a failed stream is not one. The
  exclusion lifts when the window ends, or earlier when the watchdog publishes a passing probe
  taken after the failure. The watchdog's quarantine stays authoritative and applies first; an
  exclusion only narrows its routable set, and fails open the same way: a model served only by
  its slots (9B Base) still routes among them when every one is excluded, and a preferred model
  (27B) goes to its on-demand pool.
- **One retry.** The failed request reached no worker, so it is retried once on the next
  routable slot (a checkpoint's next slot in its rendezvous order: workers load an adapter on
  first use from the forwarded record) or, for a preferred model without another healthy slot,
  on its on-demand pool. Nothing is retried after a worker accepted a request, and a stream only
  before its first event.

``FLASH_RESERVED_FAILOVER_SECONDS`` (default 30, 0..300) is validated at import, so an invalid
value fails the deploy and router boot; 0 turns off both the exclusion and the retry.
"""

import os
import time
from collections import Counter

from .reserved_routing import _setting

FAILOVER_ENV = "FLASH_RESERVED_FAILOVER_SECONDS"


def failover_seconds(environ):
    """The exclusion window from ``environ``; an invalid value raises, failing router boot."""
    return _setting(
        environ, FAILOVER_ENV, 30, int, lambda v: 0 <= v <= 300, "an integer in [0, 300]"
    )


FAILOVER_SECONDS = failover_seconds(os.environ)


def connection_failed(exc):
    """Whether ``exc`` is a worker connection failure, i.e. the request never left the router.
    Duck-typed: the WorkerError arrives unpickled from the proxy's Modal call."""
    return getattr(exc, "connect_failed", False) is True


def probed_healthy_since(raw, since):
    """Whether the watchdog state ``raw`` records a passing probe completed after ``since``
    (wall-clock seconds)."""
    if not isinstance(raw, dict):
        return False
    checked_at = raw.get("checked_at")
    return (
        raw.get("healthy") is True
        and raw.get("failures") == 0
        and raw.get("busy_since") is None
        and isinstance(checked_at, (int, float))
        and checked_at > since
    )


class Exclusions:
    """Slots this router excluded after a connection failure, and the failovers it made."""

    def __init__(self, seconds=None, *, clock=time.monotonic, wall=time.time):
        self.seconds = FAILOVER_SECONDS if seconds is None else seconds
        self._clock, self._wall = clock, wall
        self._until = {}  # slot -> clock() deadline
        self._since = {}  # slot -> wall time of its last connection failure
        self.failovers = Counter()  # failed slot -> requests failed over, this window

    def exclude(self, slot):
        """Exclude ``slot`` for the window (restarted by each further failure)."""
        if not self.seconds:
            return
        fresh = slot not in self._until
        self._until[slot] = self._clock() + self.seconds
        self._since[slot] = self._wall()
        if fresh:
            print(
                f"reserved H100 slot {slot} excluded by this router for {self.seconds}s: "
                "worker connection failed",
                flush=True,
            )

    def active(self, states):
        """The excluded slots, after lifting the expired ones and those that passed a newer
        watchdog probe (``states``: the watchdog's slot states)."""
        now = self._clock()
        for slot in list(self._until):
            if now >= self._until[slot]:
                reason = f"after {self.seconds}s"
            elif probed_healthy_since(states.get(slot), self._since[slot]):
                reason = "on a newer passing watchdog probe"
            else:
                continue
            del self._until[slot], self._since[slot]
            print(f"reserved H100 slot {slot} re-admitted by this router {reason}", flush=True)
        return set(self._until)


def in_flight(view, slot):
    """Count a generation on ``slot`` in ``view``'s router-local load; a no-op without a view
    or for a non-reserved engine (``slot`` None)."""
    import contextlib

    return view.track(slot) if view is not None else contextlib.nullcontext()


async def _fails_over(view, model, slot, exc, *, retry):
    """Exclude ``slot`` if ``exc`` is a connection failure; True when the request should be
    retried elsewhere (``retry``: it is still on its first attempt)."""
    if view is None or slot is None or not connection_failed(exc):
        return False
    view.exclusions.exclude(slot)
    if not retry or not view.exclusions.seconds or not await view.has_failover(model, slot):
        return False
    view.exclusions.failovers[slot] += 1
    return True


async def call(view, routed, model, record, run):
    """``await run(engine)`` on the routed engine; on a connection failure from a reserved slot,
    once more on the next routable one. ``routed(model, record, avoid=slot)`` -> (engine, slot)."""
    engine, slot = await routed(model, record)
    for attempt in range(2):
        try:
            with in_flight(view, slot):
                return await run(engine)
        except Exception as exc:
            if not await _fails_over(view, model, slot, exc, retry=attempt == 0):
                raise
        engine, slot = await routed(model, record, avoid=slot)
    raise AssertionError("unreachable: the second attempt returns or raises")


async def stream(view, routed, model, record, open_stream):
    """Yield the events of ``open_stream(engine)``; a connection failure before the first event
    from a reserved slot retries once on the next routable one with a fresh stream."""
    engine, slot = await routed(model, record)
    for attempt in range(2):
        events = open_stream(engine)
        received = False
        try:
            with in_flight(view, slot):
                async for event in events:
                    received = True
                    yield event
            return
        except Exception as exc:
            if received or not await _fails_over(view, model, slot, exc, retry=attempt == 0):
                raise
        finally:
            close = getattr(events, "aclose", None)
            if close is not None:
                await close()
        engine, slot = await routed(model, record, avoid=slot)
