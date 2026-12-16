"""Adapter-affinity routing for the on-demand Lambda pool (flash.serving.vm.affinity)."""

import asyncio
import importlib.util
import math
import time
from pathlib import Path
from types import SimpleNamespace

from flash.serving.vm import affinity
from flash.serving.vm.lambda_pool import LambdaPool, Replica

MODEL = "Qwen/Qwen3.5-9B-Base"
REV, OLD = "a" * 40, "b" * 40
KEY = "org/ckpt"
ROOT = Path(__file__).resolve().parents[2]


def make_pool(*owners, revision=REV):
    pool = LambdaPool(MODEL, SimpleNamespace(revision=REV))
    for owner in owners:
        add(pool, owner, revision)
    return pool


def add(pool, owner, revision=REV, in_flight=0):
    replica = Replica(owner, MODEL, revision, {"cert": "", "token": ""})
    replica.ready, replica.launched, replica.in_flight = True, True, in_flight
    pool.replicas[owner] = replica
    return replica


def home(key, owners):
    return affinity.affinity_order(key, sorted(owners))


def test_affinity_key_is_org_and_model_and_none_for_base():
    assert affinity.affinity_key(SimpleNamespace(org_id="o", model_id="m")) == "o/m"
    record = SimpleNamespace(org_id="o", model_id="m", serve_base_model=True)
    assert affinity.affinity_key(record) is None
    assert affinity.affinity_key(None) is None


def test_checkpoint_sticks_to_its_home_worker():
    owners = [f"w{i}" for i in range(6)]
    pool = make_pool(*owners)
    for key in (KEY, "org/other", "org2/x"):
        picks = {pool._pick(key=key).owner for _ in range(20)}  # nothing in flight: never spills
        assert picks == {home(key, owners)[0]}


def test_base_requests_stay_least_loaded():
    pool = make_pool("a", "b", "c")
    pool.replicas["a"].in_flight, pool.replicas["b"].in_flight = 3, 1
    pool.replicas["c"].in_flight = 2
    assert pool._pick().owner == "b"


def test_hot_checkpoint_spills_in_hash_order_and_stays_bounded():
    owners = [f"w{i}" for i in range(4)]
    pool = make_pool(*owners)
    order = home(KEY, owners)
    for _ in range(affinity.LOAD_FLOOR):
        replica = pool._pick(key=KEY)
        assert replica.owner == order[0]
        replica.in_flight += 1
    assert pool._pick(key=KEY).owner == order[1]  # spill target is the next in its stable order
    for _ in range(100):  # one hot adapter alone: load stays within the bound everywhere
        pool._pick(key=KEY).in_flight += 1
    loads = [r.in_flight for r in pool.replicas.values()]
    assert sum(loads) == 104
    assert max(loads) <= math.ceil((1 + affinity.LOAD_EPSILON) * sum(loads) / len(owners))
    assert min(loads) > 0


def test_full_home_spills_and_all_full_waits():
    pool = make_pool("a", "b")
    first = home(KEY, ["a", "b"])[0]
    pool.replicas[first].in_flight = pool.capacity
    assert pool._pick(key=KEY).owner != first
    for replica in pool.replicas.values():
        replica.in_flight = pool.capacity
    assert pool._pick(key=KEY) is None


def test_join_moves_only_keys_to_the_new_worker_and_leave_only_its_keys():
    keys = [f"org/ckpt-{i}" for i in range(2000)]
    owners = [f"w{i}" for i in range(4)]
    pool = make_pool(*owners)
    before = {k: pool._pick(key=k).owner for k in keys}
    add(pool, "w4")
    after = {k: pool._pick(key=k).owner for k in keys}
    moved = [k for k in keys if before[k] != after[k]]
    assert all(after[k] == "w4" for k in moved)
    assert 0.12 < len(moved) / len(keys) < 0.28  # about 1/5
    del pool.replicas["w1"]
    left = {k: pool._pick(key=k).owner for k in keys}
    assert all(left[k] == after[k] for k in keys if after[k] != "w1")
    assert all(left[k] != "w1" for k in keys)


def test_draining_unhealthy_and_avoided_workers_are_skipped():
    owners = ["a", "b", "c"]
    pool = make_pool(*owners)
    first, second, third = home(KEY, owners)
    pool.replicas[first].retiring = True  # draining: finishes its requests, takes no new ones
    assert pool._pick(key=KEY).owner == second
    pool.replicas[second].ready = False  # failed /health
    assert pool._pick(key=KEY).owner == third
    assert pool._pick(avoid=third, key=KEY) is None  # the retry never returns to the failed one


def test_current_release_is_preferred_and_old_release_only_overflows():
    pool = make_pool("new1", "new2")
    owners = ["new1", "new2", "old"]
    key = next(f"org/k{i}" for i in range(1000) if home(f"org/k{i}", owners)[0] == "old")
    add(pool, "old", revision=OLD)
    assert pool._pick(key=key).owner == home(key, ["new1", "new2"])[0]
    for owner in ("new1", "new2"):
        pool.replicas[owner].in_flight = pool.capacity
    assert pool._pick(key=key).owner == "old"


def test_acquire_routes_checkpoints_by_affinity():
    async def go():
        owners = ["a", "b", "c"]
        pool = make_pool(*owners)
        async with pool.acquire(time.monotonic() + 1, key=KEY) as replica:
            assert replica.owner == home(KEY, owners)[0]
            assert replica.in_flight == 1
        assert pool.affinity.picks[replica.owner] == 1

    asyncio.run(go())


def test_simulated_zipf_mix_raises_adapter_cache_hits():
    spec = importlib.util.spec_from_file_location(
        "simulate_adapter_affinity", ROOT / "scripts" / "simulate_adapter_affinity.py"
    )
    sim = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sim)
    common = {"workers": 4, "requests": 20_000, "utilization": 0.5, "seed": 1}
    before = sim.simulate(affinity=False, **common)
    after = sim.simulate(affinity=True, **common)
    assert after["gpu_hit"] > before["gpu_hit"] + 0.1
    assert after["miss"] < before["miss"] / 2
    assert after["rejected"] == before["rejected"] == 0
    # Bounded load: affinity costs little peak concentration against least-loaded.
    assert after["peak_in_flight"] <= 1.3 * before["peak_in_flight"]


def test_pick_counters_are_reported_and_forgotten_with_the_worker():
    pool = make_pool("a", "b")
    owner = pool._pick(key=KEY).owner
    assert pool.affinity.picks[owner] == 1
    pool.affinity.forget(owner)
    assert owner not in pool.affinity.picks
    assert owner not in pool.affinity.spills
