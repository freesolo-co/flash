"""Adapter-affinity routing for the on-demand Lambda pool."""

import asyncio
import math
import time
from types import SimpleNamespace

from flash.serving.vm import reserved
from flash.serving.vm.lambda_pool import LambdaPool, Replica

MODEL = "Qwen/Qwen3.5-9B-Base"
REV = "a" * 40
KEY = "org/ckpt"


def make_pool(*owners):
    pool = LambdaPool(MODEL, SimpleNamespace(revision=REV))
    for owner in owners:
        add(pool, owner)
    return pool


def add(pool, owner, revision=REV):
    replica = Replica(owner, MODEL, revision, {"cert": "", "token": ""})
    replica.ready = replica.launched = True
    pool.replicas[owner] = replica
    return replica


def home(key, owners):
    return reserved.affinity_order(key, sorted(owners))


def test_checkpoint_sticks_to_home_then_spills_in_hash_order_within_the_bound():
    owners = [f"w{i}" for i in range(4)]
    pool = make_pool(*owners)
    order = home(KEY, owners)
    for _ in range(reserved.LOAD_FLOOR):
        replica = pool._pick(key=KEY)
        assert replica.owner == order[0]
        replica.in_flight += 1
    assert pool._pick(key=KEY).owner == order[1]
    for _ in range(100):
        pool._pick(key=KEY).in_flight += 1
    loads = [r.in_flight for r in pool.replicas.values()]
    assert max(loads) <= math.ceil((1 + reserved.LOAD_EPSILON) * sum(loads) / len(owners))
    assert pool.affinity.spills[order[1]] > 0


def test_base_requests_stay_least_loaded_and_all_full_waits():
    pool = make_pool("a", "b", "c")
    for owner, load in zip("abc", (3, 1, 2), strict=True):
        pool.replicas[owner].in_flight = load
    assert pool._pick().owner == "b"
    for replica in pool.replicas.values():
        replica.in_flight = pool.capacity
    assert pool._pick(key=KEY) is None


def test_join_moves_only_keys_to_the_new_worker():
    keys = [f"org/ckpt-{i}" for i in range(2000)]
    pool = make_pool(*[f"w{i}" for i in range(4)])
    before = {k: pool._pick(key=k).owner for k in keys}
    add(pool, "w4")
    moved = [k for k in keys if pool._pick(key=k).owner != before[k]]
    assert all(pool._pick(key=k).owner == "w4" for k in moved)
    assert 0.12 < len(moved) / len(keys) < 0.28  # about 1/5


def test_unroutable_and_avoided_workers_are_skipped():
    owners = ["a", "b", "c"]
    pool = make_pool(*owners)
    first, second, third = home(KEY, owners)
    pool.replicas[first].retiring = True
    pool.replicas[second].ready = False
    assert pool._pick(key=KEY).owner == third
    assert pool._pick(avoid=third, key=KEY) is None


def test_old_release_takes_only_overflow():
    pool = make_pool("new1", "new2")
    key = next(
        k for i in range(1000) if home(k := f"org/k{i}", ["new1", "new2", "old"])[0] == "old"
    )
    add(pool, "old", revision="b" * 40)
    assert pool._pick(key=key).owner != "old"
    for owner in ("new1", "new2"):
        pool.replicas[owner].in_flight = pool.capacity
    assert pool._pick(key=key).owner == "old"


def test_acquire_routes_by_affinity_and_release_forgets_counters():
    async def go():
        owners = ["a", "b", "c"]
        pool = make_pool(*owners)
        async with pool.acquire(time.monotonic() + 1, key=KEY) as replica:
            assert replica.owner == home(KEY, owners)[0]
        assert pool.affinity.picks[replica.owner] == 1
        await pool._release(replica)
        assert replica.owner not in pool.affinity.picks

    asyncio.run(go())
