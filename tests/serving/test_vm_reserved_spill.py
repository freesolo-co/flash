"""Reserved 9B Base overflow spill: a sustained overflow of the exclusive reserved slots sends
requests that find every slot full to Modal instead of queueing them."""

import asyncio
import time
from types import SimpleNamespace

from flash.serving.vm import lambda_pool, reserved
from flash.serving.vm.lambda_pool import LambdaPool
from tests.serving.test_vm_reserved import REV, FakeTransport, make_host, records, run


def _pool():
    return LambdaPool(reserved.MODEL, SimpleNamespace(revision=REV, shutting_down=False))


def test_spill_needs_a_sustained_overflow_and_a_full_fleet():
    after, gap = lambda_pool.SPILL_AFTER_SECONDS, lambda_pool.SPILL_GAP_SECONDS

    async def go():
        pool = _pool()
        assert not pool.should_spill(now=0)  # not exclusive
        await pool.sync_reserved(records(1, 2), FakeTransport)
        for r in pool._reserved():
            r.in_flight = pool.capacity
        assert not pool.should_spill(now=0)  # no overflow episode yet
        pool.note_overflow(now=0)
        pool.note_overflow(now=10)
        assert not pool.should_spill(now=20)  # waiting, but only for 20 s
        pool.note_overflow(now=25)
        assert pool.should_spill(now=after)
        # spilled requests keep the episode open, so waiting never resumes mid-overflow
        later = after + gap - 1
        assert pool.should_spill(now=later)
        assert pool.should_spill(now=later + gap - 1)
        assert pool.spilled == 3
        # a free sequence on any slot keeps the request on the reserved fleet
        pool._reserved()[0].in_flight -= 1
        assert not pool.should_spill(now=later + gap)
        pool._reserved()[0].in_flight += 1
        # a quiet gap ends the episode; the next one must last SPILL_AFTER_SECONDS again
        quiet = later + 10 * gap
        assert not pool.should_spill(now=quiet)
        pool.note_overflow(now=quiet + 1)
        assert not pool.should_spill(now=quiet + 2)

    run(go())


def test_waiting_for_a_full_reserved_fleet_opens_an_overflow_episode():
    async def go():
        pool = _pool()
        await pool.sync_reserved(records(1), FakeTransport)
        (only,) = pool._reserved()
        only.in_flight = pool.capacity

        async def waiter():
            async with pool.acquire(time.monotonic() + 5) as replica:
                return replica.reserved_slot

        task = asyncio.create_task(waiter())
        await asyncio.sleep(0.05)
        assert pool._overflow_since is not None
        only.in_flight -= 1
        await pool._notify()
        assert await task == 1

    run(go())


def test_on_demand_pools_never_spill():
    async def go():
        pool = _pool()
        pool.note_overflow(now=0)
        assert not pool.should_spill(now=lambda_pool.SPILL_AFTER_SECONDS)

    run(go())


def test_host_spills_9b_base_to_modal_only_during_sustained_overflow(tmp_path):
    async def go():
        host = make_host(tmp_path)
        lp = host.pools[reserved.MODEL]
        await lp.sync_reserved(records(1), FakeTransport)
        calls = []

        class Remote:
            @staticmethod
            async def aio(*args):
                calls.append(args)
                return {"via": "modal"}

        engine = SimpleNamespace(generate=SimpleNamespace(remote=Remote))
        host._modal_engine = lambda model: engine
        host._body = lambda payload, rec, checkpoint: {
            "payload": {},
            "record": {},
            "generation_id": "g",
        }
        record = SimpleNamespace(org_id="org", model_id="ckpt", serve_base_model=False)
        payload = SimpleNamespace(generation_id="g")
        assert await host.generate(reserved.MODEL, payload, record) == {"via": "10.0.0.1"}
        (only,) = lp._reserved()
        only.in_flight = lp.capacity
        assert not lp.should_spill(reserved.affinity_key(record))  # no episode yet
        now = time.monotonic()
        for age in range(lambda_pool.SPILL_AFTER_SECONDS, -1, -5):  # 30 s of overflow, no gap
            lp.note_overflow(now - age)
        assert await host.generate(reserved.MODEL, payload, record) == {"via": "modal"}
        assert len(calls) == 1
        assert host.status()["pools"][reserved.MODEL]["spilled_to_modal"] == 1

    run(go())
