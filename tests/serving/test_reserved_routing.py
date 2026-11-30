"""Load-aware reserved H100 routing and its simulator."""

import asyncio
import importlib
import json
import math
from types import SimpleNamespace

import pytest

from flash.serving.lambda_cloud import reserved
from flash.serving.lambda_cloud import reserved_routing as rr
from flash.serving.lambda_cloud import reserved_watchdog as wd

BASE, LARGE = reserved.MODEL, reserved.LARGE_MODEL
FLEET = reserved.slots_for(BASE)


class MemoryStore(dict):
    async def get(self, key):
        return super().get(key)

    async def put(self, key, value):
        self[key] = value


def ckpt(name):
    return SimpleNamespace(org_id="org", model_id=name, serve_base_model=False)


def view(states=None, configured=FLEET, clock=None):
    store = MemoryStore({wd.CONFIGURED_KEY: list(configured), **(states or {})})
    if clock is None:
        return wd.HealthView(store, reserved.SLOT_MODELS)
    return wd.HealthView(store, reserved.SLOT_MODELS, clock=clock)


@pytest.fixture
def default_bound(monkeypatch):
    monkeypatch.setattr(rr, "LOAD_EPSILON", 0.1)
    monkeypatch.setattr(rr, "LOAD_FLOOR", 4)


# --- settings -------------------------------------------------------------------------------


def test_settings_default_to_the_simulated_bound():
    assert rr.settings({}) == (0.1, 4)
    assert rr.settings({"FLASH_RESERVED_LOAD_FLOOR": ""}) == (0.1, 4)  # empty repo var
    env = {"FLASH_RESERVED_LOAD_EPSILON": "0.25", "FLASH_RESERVED_LOAD_FLOOR": " 8 "}
    assert rr.settings(env) == (0.25, 8)
    assert not hasattr(rr, "ROUTING")  # one policy; no mode switch left


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("FLASH_RESERVED_LOAD_EPSILON", "-0.1"),
        ("FLASH_RESERVED_LOAD_EPSILON", "nan"),
        ("FLASH_RESERVED_LOAD_EPSILON", "x"),
        ("FLASH_RESERVED_LOAD_FLOOR", "0"),
        ("FLASH_RESERVED_LOAD_FLOOR", "2.5"),
    ],
)
def test_an_invalid_setting_fails_at_import(monkeypatch, name, value):
    assert name in _runtime_names()
    with pytest.raises(ValueError, match=name):
        rr.settings({name: value})
    monkeypatch.setenv(name, value)
    try:
        with pytest.raises(ValueError, match=name):
            importlib.reload(rr)  # what the router (and the deploy) does at boot
    finally:
        monkeypatch.delenv(name)
        importlib.reload(rr)


def _runtime_names():
    import re
    from pathlib import Path

    source = Path("flash/serving/app/modal_app.py").read_text()
    workflow = Path(".github/workflows/deploy-modal.yml").read_text()
    names = set(re.findall(r'"(FLASH_RESERVED_[A-Z_]+)"', source))
    # Forwarded into the router's runtime secret and set from repo variables by the deploy job.
    for name in names:
        assert f"{name}: ${{{{ vars.{name} }}}}" in workflow
    return names


# --- counters and the bound -----------------------------------------------------------------


def test_slot_load_is_decremented_on_errors_and_cancellation():
    load = rr.SlotLoad()
    with load.track(3):
        assert load[3] == 1

        def fail():
            with load.track(3):
                assert load[3] == 2
                raise RuntimeError("worker failed")

        with pytest.raises(RuntimeError):
            fail()
        assert load[3] == 1
    assert load[3] == 0
    assert load.snapshot() == {}

    async def cancelled():
        entered = asyncio.Event()

        async def generation():
            with load.track(5):
                entered.set()
                await asyncio.sleep(60)

        task = asyncio.create_task(generation())
        await entered.wait()
        assert load[5] == 1
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(cancelled())
    assert load[5] == 0
    with load.track(None):  # an on-demand engine: nothing counted
        assert load.snapshot() == {}


def test_bound_is_epsilon_over_the_average_with_a_floor():
    load = {1: 10, 2: 10, 3: 0, 4: 0}
    # (20 + 1) / 4 * 1.1 = 5.775 -> 6, above the floor 4
    assert rr.load_bound(load, [1, 2, 3, 4], epsilon=0.1, floor=4) == 6
    assert rr.load_bound({1: 0, 2: 0}, [1, 2], epsilon=0.1, floor=4) == 4
    assert rr.load_bound({1: 0}, [1], epsilon=0.0, floor=1) == 1
    # first slot in the order under the bound
    assert rr.bounded_slot([2, 1, 3, 4], [1, 2, 3, 4], load, epsilon=0.1, floor=4) == 3
    assert rr.bounded_slot([3, 1], [1, 3], {1: 0, 3: 3}, epsilon=0.1, floor=4) == 3
    assert rr.least_loaded([1, 2, 3], {1: 2, 2: 1, 3: 1}) == 2
    assert rr.least_loaded([1, 2, 3], {1: 2, 2: 1, 3: 1}, turn=2) == 3  # ties rotate


# --- HealthView routing ---------------------------------------------------------------------


def _hold(v, model, record, n):
    """Route ``n`` concurrent generations and keep them in flight; returns (slots, exit)."""
    import contextlib

    stack = contextlib.ExitStack()

    async def go():
        picked = []
        for _ in range(n):
            slot = await v.route(model, record)
            stack.enter_context(v.track(slot))
            picked.append(slot)
        return picked

    return asyncio.run(go()), stack


def test_a_checkpoint_stays_on_its_first_slot_until_it_has_floor_in_flight(default_bound):
    assert rr.LOAD_FLOOR == rr.settings({})[1] == 4  # the default
    v = view()
    record = ckpt("flash-1/step-10")
    order = wd.affinity_order("org/flash-1/step-10", FLEET)
    # Sequential requests (each finished before the next) never spill.
    picks = [asyncio.run(v.route(BASE, record)) for _ in range(50)]
    assert set(picks) == {order[0]}
    # Concurrent: the first slot takes `floor` before the next slot in its order gets one.
    held, stack = _hold(v, BASE, record, rr.LOAD_FLOOR + 1)
    assert held == [order[0]] * rr.LOAD_FLOOR + [order[1]]
    stack.close()
    assert v.loads.snapshot() == {}


def _adapter_copies(v, n_checkpoints, concurrent):
    stacks, per_slot = [], {}
    for i in range(n_checkpoints):
        held, stack = _hold(v, BASE, ckpt(f"flash-{i}/step-1"), concurrent)
        stacks.append(stack)
        for slot in held:
            per_slot.setdefault(slot, set()).add(i)
    for stack in stacks:
        stack.close()
    return sum(map(len, per_slot.values())), max(map(len, per_slot.values()))


def test_small_bursts_keep_adapter_copies_bounded(default_bound, monkeypatch):
    """12 checkpoints with 3 concurrent requests each (36 in flight on the 5-slot fleet, ~7 per
    slot as the 8-slot version of this test had). With the floor bursts share slots and adapter
    copies stay well under max_loras; without it more requests load their own copy."""
    copies, per_slot = _adapter_copies(view(), 12, 3)
    assert copies <= 24
    assert per_slot <= 8  # well under max_loras = 16
    monkeypatch.setattr(rr, "LOAD_FLOOR", 1)
    no_floor, _ = _adapter_copies(view(), 12, 3)
    assert no_floor >= copies + 4


def test_a_hot_checkpoint_spills_along_its_order_and_cold_ones_stay(default_bound):
    v = view()
    hot, cold = ckpt("hot/step-1"), ckpt("cold/step-1")
    order = wd.affinity_order("org/hot/step-1", FLEET)
    held, stack = _hold(v, BASE, hot, 60)
    per_slot = {s: held.count(s) for s in set(held)}
    # 60 in flight over the fleet: bound ceil(1.1 * 61 / N) -> spread over all but at most one
    # slot, filled in the checkpoint's own hash order, none over the bound.
    assert len(per_slot) >= len(FLEET) - 1
    assert max(per_slot.values()) <= math.ceil(1.1 * 60 / len(FLEET))
    assert held[: rr.LOAD_FLOOR] == [order[0]] * rr.LOAD_FLOOR
    assert held[rr.LOAD_FLOOR] == order[1]  # the spill goes to the next slot in its order
    summary = v.log_summary(60)
    assert sum(summary["picks"].values()) == 60
    assert sum(summary["spills"].values()) > 0
    assert sum(summary["in_flight"].values()) == 60
    stack.close()
    # Once the burst drains, a cold checkpoint is back on its own first slot.
    cold_first = wd.affinity_order("org/cold/step-1", FLEET)[0]
    assert asyncio.run(v.route(BASE, cold)) == cold_first


def test_two_hot_checkpoints_are_not_capped_at_their_home_slots(default_bound):
    """Only two checkpoints deployed, both busy: each spills past its 3 home (registration)
    slots, so together they use the whole fleet rather than at most 6 slots."""
    v = view()
    a, a_stack = _hold(v, BASE, ckpt("only-a/step-1"), 40)
    b, b_stack = _hold(v, BASE, ckpt("only-b/step-1"), 40)
    for key, held in (("org/only-a/step-1", a), ("org/only-b/step-1", b)):
        assert len(set(held)) > wd.HOME_SLOTS
        assert set(wd.home_slots(key, FLEET, FLEET)) < set(held)
    assert set(a) | set(b) == set(FLEET)
    a_stack.close()
    b_stack.close()


def test_base_model_requests_go_to_the_least_loaded_slot(default_bound):
    v = view()
    held, stack = _hold(v, BASE, ckpt("hot/step-1"), 4)  # 4 on the hot checkpoint's slot
    assert len(set(held)) == 1
    hot_slot = held[0]
    base, base_stack = _hold(v, BASE, None, 4 * len(FLEET) - 4)  # 4 per slot in total
    counts = {s: base.count(s) + held.count(s) for s in FLEET}
    assert set(counts.values()) == {4}  # perfectly even, the hot slot got no base requests
    assert hot_slot not in base
    stack.close()
    base_stack.close()


def test_routing_skips_quarantined_slots_and_fails_open(default_bound):
    down = wd.SlotState(healthy=False).dump()
    record = ckpt("flash-9/step-1")
    order = wd.affinity_order("org/flash-9/step-1", FLEET)
    v = view({order[0]: down})
    held, stack = _hold(v, BASE, record, 30)
    assert order[0] not in held
    assert held[0] == order[1]
    base, base_stack = _hold(v, BASE, None, 20)
    assert order[0] not in base
    stack.close()
    base_stack.close()
    every = view(dict.fromkeys(FLEET, down))
    assert asyncio.run(every.route(BASE, record)) == order[0]  # fails open, same order
    assert asyncio.run(every.route(BASE)) in FLEET


def test_routing_keeps_the_27b_preferred_slot_semantics(default_bound, reserved_27b_slot):
    # Production declares no 27B slot; the fixture adds one so the preferred path stays covered.
    slot = reserved_27b_slot
    ok, down = wd.SlotState().dump(), wd.SlotState(healthy=False, failures=2).dump()
    record = ckpt("flash-27b/step-5")
    v = view({slot: ok}, configured=[*FLEET, slot])
    assert asyncio.run(v.route(LARGE, record)) == slot
    assert asyncio.run(v.route(LARGE)) == slot
    v = view({slot: down}, configured=[*FLEET, slot])
    assert asyncio.run(v.route(LARGE, record)) is None  # its on-demand pool, never fail open


def _routing_lines(capsys):
    out = capsys.readouterr().out.splitlines()
    return [json.loads(x.split(": ", 1)[1]) for x in out if "reserved H100 routing" in x]


def test_each_routing_summary_covers_one_window(capsys, default_bound):
    now = [0.0]
    v = view(clock=lambda: now[0])
    asyncio.run(v.route(BASE))
    now[0] = 60.0
    assert v.flush()["seconds"] == 60
    # An idle window logs nothing but still starts a new window, so the first line after a
    # long gap covers only its own window, not the gap.
    now[0] = 7200.0
    assert v.flush() is None
    now[0] = 7230.0
    asyncio.run(v.route(BASE))
    now[0] = 7260.0
    lines = [v.flush()]
    assert lines[0]["seconds"] == 60
    assert sum(lines[0]["picks"].values()) == 1
    assert [x["seconds"] for x in _routing_lines(capsys)] == [60, 60]
    # A window that only holds a long stream still logs its in-flight count.
    with v.track(3):
        now[0] = 7320.0
        assert v.flush()["in_flight"] == {3: 1}


def test_the_routing_summary_is_flushed_periodically(capsys, monkeypatch, default_bound):
    monkeypatch.setattr(wd, "ROUTING_LOG_SECONDS", 0.01)
    v = view()

    async def serve():
        await v.route(BASE)
        await asyncio.sleep(0.05)  # several windows; only the first routed traffic

    asyncio.run(serve())
    lines = _routing_lines(capsys)
    assert len(lines) == 1
    assert "mode" not in lines[0]
    assert sum(lines[0]["picks"].values()) == 1


def test_routing_helpers_reject_an_empty_slot_set():
    with pytest.raises(ValueError, match="usable"):
        rr.load_bound({}, [])
    with pytest.raises(ValueError, match="usable"):
        rr.bounded_slot([1, 2], [3], {})
    with pytest.raises(ValueError, match="usable"):
        rr.least_loaded([], {})


# --- simulator --------------------------------------------------------------------------------


def test_simulated_balanced_routing_beats_round_robin_on_spread_and_queueing():
    from scripts.simulate_reserved_routing import (
        Balanced,
        RoundRobin,
        simulate,
        synthetic_trace,
    )

    trace = synthetic_trace(seed=3, seconds=60.0)
    baseline = simulate(trace, RoundRobin(), 10)
    balanced = simulate(trace, Balanced(0.1, 1), 10)
    assert balanced["util_max_min"] < baseline["util_max_min"]
    assert balanced["util_std"] < baseline["util_std"]
    assert balanced["wait_p95"] <= baseline["wait_p95"]
    assert max(balanced["adapters"]) <= 2 * 16  # distinct adapters seen, not resident


def test_the_watchdog_records_each_workers_reported_load():
    async def call(path, body=None):
        if path == "/health":
            return {
                "ok": True,
                "base_model": BASE,
                "running": 5,
                "waiting": 2,
                "in_flight": 7,
                "engine_stats": {"kv_cache_usage": 0.4, "preemptions": 0},
                "adapters": 12,  # not a load field: not copied
            }
        return {"text": "1"}

    observed = {}
    status = asyncio.run(wd.probe_status(SimpleNamespace(call=call), BASE, observed))
    assert status == (wd.OK, "")
    assert observed == {
        "running": 5,
        "waiting": 2,
        "in_flight": 7,
        "engine_stats": {"kv_cache_usage": 0.4, "preemptions": 0},
    }


def test_the_simulator_handles_degenerate_traces(tmp_path):
    from scripts.simulate_reserved_routing import Balanced, Request, simulate

    with pytest.raises(ValueError, match="non-empty"):
        simulate([], Balanced(0.1, 4), 2)
    one_time = [Request(0.0, None, 100, 5), Request(0.0, "org/a", 100, 1)]
    result = simulate(one_time, Balanced(0.1, 4), 2)
    assert all(0 < u <= 1 for u in result["util"] if u)
    trace = tmp_path / "rows.json"
    trace.write_text(json.dumps([{"base_model": "other/model"}]))
    import subprocess
    import sys

    run = subprocess.run(
        [sys.executable, "scripts/simulate_reserved_routing.py", "--trace", str(trace)],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": "."},
    )
    assert run.returncode == 2
    assert "has no Qwen/Qwen3.5-9B-Base rows" in run.stderr
