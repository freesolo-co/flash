"""Probation for an engine replica restored from a Modal memory snapshot.

A restore proves one greedy token before the container admits inputs (``_prove_generation``), but
the 2026-12-16 snapshot canary saw a restored H100 container wake in 3.5 s, pass that proof, and
then sit for two minutes without completing the request it was started for; Modal ran the request
on a new container only after the stuck one was terminated. Nothing in the container's logs showed
where the request was held, so this module does not guess at a cause. It bounds the cost instead:
until the replica finishes its first generation, a background task watches for two signs that it
cannot serve, and removes the container so Modal starts a fresh one (the scale-to-zero fallback's
next cold start is itself a ~15 s restore).

- No input reached our code within ``INPUT_DEADLINE_SECONDS`` of the restore. A fallback container
  is started for queued demand and the serving host sets a 60 s idle window, so a restored replica
  that sees no input at all for this long is either stuck behind Modal's input delivery or idle
  past its window. Either way draining it costs nothing.
- A generation is in flight, yet the engine has taken no scheduler step for
  ``PROGRESS_DEADLINE_SECONDS``. Time spent downloading an adapter also takes no steps, so a stall
  alone proves nothing: the guard then runs a one-token probe, and only a probe that cannot finish
  within ``PROBE_TIMEOUT_SECONDS`` counts as a wedged engine.

The guard ends after the first finished generation or after ``PROBATION_SECONDS``; from then on the
replica is treated like any other, and the liveness monitor handles a dead EngineCore.
"""

import asyncio
import os
import time
from collections.abc import Awaitable, Callable
from typing import Any

INPUT_DEADLINE_SECONDS = 120.0
PROGRESS_DEADLINE_SECONDS = 90.0
PROBE_TIMEOUT_SECONDS = 30.0
PROBATION_SECONDS = 900.0
POLL_SECONDS = 5.0


def _remove_container(engine: Any, reason: str) -> None:
    """Stop taking inputs and exit, so Modal places queued and retried work on a new container."""
    print(
        f"serving: restored {engine.base_model} replica failed probation ({reason}); "
        "exiting so a fresh container takes its work",
        flush=True,
    )
    try:
        from modal.experimental import stop_fetching_inputs

        stop_fetching_inputs()
    finally:
        os._exit(1)


async def _engine_responds(engine: Any) -> bool:
    try:
        async with asyncio.timeout(PROBE_TIMEOUT_SECONDS):
            await engine._prove_generation()
    except Exception:
        return False
    return True


async def watch_restored_replica(
    engine: Any,
    *,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    remove: Callable[[Any, str], None] = _remove_container,
) -> str:
    """Watch one restored replica until it serves; returns how probation ended."""
    started = clock()
    progress_mark: tuple[int, float] | None = None  # (engine steps, when last seen to change)
    while True:
        await sleep(POLL_SECONDS)
        now = clock()
        if engine._replica_generations_finished:
            return "passed"
        if now - started >= PROBATION_SECONDS:
            return "expired"
        if not engine._replica_inputs_seen:
            if now - started >= INPUT_DEADLINE_SECONDS:
                remove(engine, f"no input arrived within {INPUT_DEADLINE_SECONDS:.0f}s")
                return "removed"
            continue
        if engine._replica_in_flight_requests <= 0:
            progress_mark = None
            continue
        steps = engine.engine_stats.steps
        if progress_mark is None or progress_mark[0] != steps:
            progress_mark = (steps, now)
            continue
        if now - progress_mark[1] < PROGRESS_DEADLINE_SECONDS:
            continue
        if not await _engine_responds(engine):
            remove(engine, f"no engine progress for {PROGRESS_DEADLINE_SECONDS:.0f}s")
            return "removed"
        progress_mark = (engine.engine_stats.steps, clock())
