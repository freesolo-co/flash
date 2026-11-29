"""Load-aware slot choice for the reserved H100 fleet (pure: no I/O, no Modal).

Load is the router-local count of generations in flight per slot (``SlotLoad``). Every
router container counts only its own dispatches, so each balances its share of the traffic;
no shared state is read on the request path.

- **Checkpoint requests** use consistent hashing with bounded loads (Mirrokni, Thorup and
  Zadimorghaddam, 2018) over the checkpoint's rendezvous order: the first usable slot in that
  order whose in-flight count is below ``bound``. Under light load a checkpoint therefore stays
  on its first slot (so each engine holds about 1/N of the adapters, well under its 16 LoRA
  slots); only a slot over the bound spills its excess to the next slots in the same order,
  which keeps the spill set stable too.
- **Base-model requests** have no adapter to keep warm and go to the least-loaded usable slot,
  ties broken by rotation.

The bound is ``max(LOAD_FLOOR, ceil((1 + epsilon) * (in_flight + 1) / usable_slots))``. A
floor above 1 keeps a checkpoint on its first slot until that slot holds ``LOAD_FLOOR``
generations, trading evenness for fewer adapter loads. On the 2026-11-29 live trace
(``scripts/simulate_reserved_routing.py``) the plain bound (floor 1) was the most even and had
the lowest p95 queueing even with 1 s adapter loads, with at most 14 adapters per slot, so the
floor defaults to 1.
"""

import contextlib
import math
import os
from collections import Counter

ROUTING_MODES = ("legacy", "balanced")


def _setting(environ, name, default, parse, valid, expected):
    raw = (environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        value = parse(raw)
    except ValueError:
        value = None
    if value is None or not valid(value):
        raise ValueError(f"{name}={raw!r} is invalid: expected {expected}")
    return value


def settings(environ):
    """(mode, epsilon, floor) from ``environ``; an invalid value raises, failing router boot.

    - ``FLASH_RESERVED_ROUTING``: ``legacy`` (default; the pre-load-aware router) or
      ``balanced`` (this module's policy). Load is counted and logged in both modes.
    - ``FLASH_RESERVED_LOAD_EPSILON``: spill once a slot holds more than (1 + epsilon) x the
      average in-flight load (default 0.1).
    - ``FLASH_RESERVED_LOAD_FLOOR``: ... but never below this many in-flight generations
      (default 1: no floor).
    """
    return (
        _setting(
            environ,
            "FLASH_RESERVED_ROUTING",
            "legacy",
            str.lower,
            lambda v: v in ROUTING_MODES,
            " or ".join(ROUTING_MODES),
        ),
        _setting(
            environ,
            "FLASH_RESERVED_LOAD_EPSILON",
            0.1,
            float,
            lambda v: math.isfinite(v) and 0 <= v <= 10,
            "a number in [0, 10]",
        ),
        _setting(
            environ,
            "FLASH_RESERVED_LOAD_FLOOR",
            1,
            int,
            lambda v: 1 <= v <= 64,
            "an integer in [1, 64]",
        ),
    )


ROUTING, LOAD_EPSILON, LOAD_FLOOR = settings(os.environ)


class SlotLoad:
    """Generations this router has in flight per slot; decremented on every exit path."""

    def __init__(self):
        self._counts = Counter()

    def __getitem__(self, slot):
        return self._counts.get(slot, 0)

    def snapshot(self):
        return {slot: n for slot, n in self._counts.items() if n}

    @contextlib.contextmanager
    def track(self, slot):
        """Count one generation on ``slot`` for the body; None (not a reserved slot) is a no-op."""
        if slot is None:
            yield
            return
        self._counts[slot] += 1
        try:
            yield
        finally:  # errors, timeouts and cancellation alike
            self._counts[slot] -= 1
            if self._counts[slot] <= 0:
                del self._counts[slot]


def load_bound(load, usable, *, epsilon=None, floor=None):
    """The in-flight count at which a slot stops taking new checkpoint requests."""
    epsilon = LOAD_EPSILON if epsilon is None else epsilon
    floor = LOAD_FLOOR if floor is None else floor
    total = sum(load[s] for s in usable) + 1  # counting the request being placed
    return max(floor, math.ceil((1 + epsilon) * total / len(usable)), 1)


def bounded_slot(order, usable, load, *, epsilon=None, floor=None):
    """The first usable slot in ``order`` under the load bound.

    Some usable slot is always under it (the least loaded is below the average), so the loop
    only falls through on an empty ``usable``, which callers never pass.
    """
    usable = set(usable)
    candidates = [s for s in order if s in usable]
    bound = load_bound(load, candidates, epsilon=epsilon, floor=floor)
    for slot in candidates:
        if load[slot] < bound:
            return slot
    return candidates[0]


def least_loaded(usable, load, turn=0):
    """The usable slot with the fewest in-flight generations; ties rotate with ``turn``."""
    usable = list(usable)
    offset = turn % len(usable)
    rotated = usable[offset:] + usable[:offset]
    return min(rotated, key=lambda s: load[s])
