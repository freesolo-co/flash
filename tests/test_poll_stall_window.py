"""Training stall detection: liveness-ping progress age on reattach and slow-step windows."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from flash.providers._lifecycle.instances import poll_instance as pi
from flash.providers._lifecycle.instances import stall_window as sw

STALL, GRACE = 1500.0, 3000.0


def make(launch_ago, heartbeats):
    now = time.time()
    launch = now - launch_ago
    queue = list(heartbeats)
    ctx = SimpleNamespace(
        adapter=SimpleNamespace(launch_ts=launch, current_attempt=0),
        artifacts=SimpleNamespace(last_hb_key=None),
        say=lambda _msg: None,
        heartbeat_reader=lambda: queue.pop(0) if queue else None,
        stall_after_s=STALL,
        setup_grace_s=GRACE,
        stalled_unless_terminal=lambda detail, *a: SimpleNamespace(ok=False, detail=detail),
    )
    state = pi._PollState(
        last_status="running",
        last_progress=launch,
        became_running=True,
        running_since=launch,
        observed_running_since=now,
        seen_training_hb=False,
        seen_fresh_hb=False,
        liveness_seen=True,
        liveness_absent_polls=0,
        missing_streak=0,
    )
    return ctx, state, now


def hb(stage, step, ago, now, **extra):
    return {"stage": stage, "step": step, "ts": now - ago, "attempt": 0, **extra}


def stalled(ctx, state):
    return pi._classify_running_stall(ctx, state, "running")


def test_reattach_on_a_liveness_ping_dates_progress_from_the_ping_not_vm_start():
    """flash-1796773708 attempt 0: reattached at 01:23:30, VM up since 23:54, last real progress
    ~990 s earlier; the poll dated progress from VM start and failed it 4 s after reattaching."""
    ctx, state, now = make(5400, [])
    ping = hb("rl_step", 9, 30, now, liveness=True, progress_age_s=960.0)
    ctx.heartbeat_reader = lambda: ping
    pi._process_heartbeat(ctx, state)
    assert state.last_progress == pytest.approx(now - 990, abs=2)
    assert stalled(ctx, state) is None


def test_a_resumed_baseline_ping_keeps_setup_grace():
    """Codex #2073: a resumed attempt's baseline pings carry the restored step before any update in
    this attempt, so they must not tighten setup grace to the training limit."""
    ctx, state, now = make(2000, [])
    ping = hb("rl_step", 52, 0, now, liveness=True, progress_age_s=1600.0)
    ctx.heartbeat_reader = lambda: ping
    pi._process_heartbeat(ctx, state)
    assert not state.seen_training_hb
    assert stalled(ctx, state) is None  # 1600 s < 3000 s setup grace


def test_a_wedged_worker_pinging_alive_still_stalls():
    ctx, state, now = make(5400, [])
    state.seen_training_hb = True  # an earlier staged rl_step heartbeat
    for age in (1400.0, 1500.0, 1600.0):
        ping = hb("rl_step", 9, 0, now, liveness=True, progress_age_s=age)
        ctx.heartbeat_reader = lambda ping=ping: ping
        ctx.artifacts.last_hb_key = None
        pi._process_heartbeat(ctx, state)
    # the first ping credited progress 1400 s ago; later pings never move it forward
    assert state.last_progress == pytest.approx(now - 1400, abs=2)
    state.last_progress -= 200  # time passes with no real progress
    result = stalled(ctx, state)
    assert result is not None
    assert "limit 1500s" in result.detail


@pytest.mark.parametrize("age", [None, -5, float("nan"), True, "10"])
def test_a_ping_without_a_valid_progress_age_credits_nothing(age):
    ctx, state, now = make(5400, [])
    payload = hb("rl_step", 9, 0, now, liveness=True)
    if age is not None:
        payload["progress_age_s"] = age
    ctx.heartbeat_reader = lambda: payload
    before = state.last_progress
    pi._process_heartbeat(ctx, state)
    assert state.last_progress == before


def test_a_setup_ping_keeps_the_setup_grace():
    ctx, state, now = make(600, [])
    ping = hb("rl_initializing", 0, 0, now, liveness=True, progress_age_s=10.0)
    ctx.heartbeat_reader = lambda: ping
    pi._process_heartbeat(ctx, state)
    assert not state.seen_training_hb


def feed(ctx, state, now, gaps_ago):
    for ago in gaps_ago:
        payload = hb("rl_step", 1 + len(gaps_ago), ago, now)
        ctx.heartbeat_reader = lambda payload=payload: payload
        pi._process_heartbeat(ctx, state)


def test_slow_steps_widen_the_training_window():
    """flash-1796773708 attempt 1: ~1540 s steps, killed at 1503 s, step 11 arrived 20 s later."""
    ctx, state, now = make(20000, [])
    feed(ctx, state, now, [3100, 1560])  # one 1540 s step observed
    assert state.longest_training_gap == pytest.approx(1540)
    state.last_progress = now - 1600
    assert sw.training_stall_limit(ctx.stall_after_s, state) == pytest.approx(3080)
    assert stalled(ctx, state) is None


def test_fast_runs_keep_the_flat_limit():
    ctx, state, now = make(20000, [])
    feed(ctx, state, now, [400, 300, 200])
    assert sw.training_stall_limit(ctx.stall_after_s, state) == STALL
    state.last_progress = now - 1600
    assert stalled(ctx, state) is not None


def test_the_widened_window_is_capped():
    ctx, state, now = make(40000, [])
    feed(ctx, state, now, [30000, 100])
    assert sw.training_stall_limit(ctx.stall_after_s, state) == sw.TRAINING_STALL_MAX_FACTOR * STALL
    state.last_progress = now - 4600
    assert stalled(ctx, state) is not None
