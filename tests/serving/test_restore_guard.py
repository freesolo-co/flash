"""Probation of replicas restored from a memory snapshot (restore_guard)."""

import asyncio
from types import SimpleNamespace

from flash.serving.src.engine import restore_guard
from flash.serving.src.engine.restore_guard import (
    INPUT_DEADLINE_SECONDS,
    POLL_SECONDS,
    PROBATION_SECONDS,
    PROGRESS_DEADLINE_SECONDS,
    watch_restored_replica,
)


class _Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def _replica(**state):
    replica = SimpleNamespace(
        base_model="Qwen/Qwen3.5-9B-Base",
        _replica_inputs_seen=0,
        _replica_generations_finished=0,
        _replica_in_flight_requests=0,
        engine_stats=SimpleNamespace(steps=0),
        probes=0,
        probe_ok=True,
    )
    replica.__dict__.update(state)

    async def _prove_generation():
        replica.probes += 1
        if not replica.probe_ok:
            await asyncio.sleep(3600)
        replica.engine_stats.steps += 1

    replica._prove_generation = _prove_generation
    return replica


def _watch(replica, clock, removed, on_tick=None):
    async def sleep(seconds):
        clock.now += seconds
        if on_tick is not None:
            on_tick(clock.now)

    return watch_restored_replica(
        replica,
        clock=clock,
        sleep=sleep,
        remove=lambda engine, reason: removed.append(reason),
    )


def test_passes_once_the_first_generation_finishes():
    replica, clock, removed = _replica(), _Clock(), []

    def tick(now):
        if now >= 30:
            replica._replica_inputs_seen = 1
            replica._replica_generations_finished = 1

    assert asyncio.run(_watch(replica, clock, removed, tick)) == "passed"
    assert removed == []
    assert clock.now < INPUT_DEADLINE_SECONDS


def test_removes_a_replica_that_never_receives_an_input():
    replica, clock, removed = _replica(), _Clock(), []

    assert asyncio.run(_watch(replica, clock, removed)) == "removed"
    assert removed == [f"no input arrived within {INPUT_DEADLINE_SECONDS:.0f}s"]
    assert INPUT_DEADLINE_SECONDS <= clock.now < INPUT_DEADLINE_SECONDS + POLL_SECONDS


def test_an_input_that_is_not_a_generation_keeps_the_replica():
    replica, clock, removed = _replica(_replica_inputs_seen=1), _Clock(), []

    assert asyncio.run(_watch(replica, clock, removed)) == "expired"
    assert removed == []
    assert clock.now >= PROBATION_SECONDS


def test_stalled_engine_that_fails_the_probe_is_removed(monkeypatch):
    monkeypatch.setattr(restore_guard, "PROBE_TIMEOUT_SECONDS", 0.01)
    replica = _replica(_replica_inputs_seen=1, _replica_in_flight_requests=1, probe_ok=False)
    clock, removed = _Clock(), []

    assert asyncio.run(_watch(replica, clock, removed)) == "removed"
    assert removed == [f"no engine progress for {PROGRESS_DEADLINE_SECONDS:.0f}s"]
    assert replica.probes == 1


def test_stall_with_a_responsive_engine_keeps_waiting():
    # An adapter download takes no scheduler steps; the probe shows the engine still works.
    replica = _replica(_replica_inputs_seen=1, _replica_in_flight_requests=1)
    clock, removed = _Clock(), []

    def tick(now):
        if now >= 3 * PROGRESS_DEADLINE_SECONDS:
            replica._replica_generations_finished = 1

    assert asyncio.run(_watch(replica, clock, removed, tick)) == "passed"
    assert removed == []
    assert replica.probes >= 1


def test_steady_engine_steps_never_probe():
    replica = _replica(_replica_inputs_seen=1, _replica_in_flight_requests=1)
    clock, removed = _Clock(), []

    def tick(now):
        replica.engine_stats.steps += 1
        if now >= 4 * PROGRESS_DEADLINE_SECONDS:
            replica._replica_generations_finished = 1

    assert asyncio.run(_watch(replica, clock, removed, tick)) == "passed"
    assert replica.probes == 0
    assert removed == []


def test_remove_container_stops_inputs_then_exits(monkeypatch):
    import modal.experimental

    calls = []
    monkeypatch.setattr(modal.experimental, "stop_fetching_inputs", lambda: calls.append("stop"))
    monkeypatch.setattr(restore_guard.os, "_exit", lambda code: calls.append(("exit", code)))

    restore_guard._remove_container(SimpleNamespace(base_model="m"), "why")

    assert calls == ["stop", ("exit", 1)]
