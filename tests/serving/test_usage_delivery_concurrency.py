"""Bounded settlement must preserve leases, failure isolation and shutdown."""

import asyncio

import httpx
import pytest

from flash.serving.src.accounting.usage_outbox import (
    DEFAULT_DELIVERY_CONCURRENCY,
    DELIVERY_CONCURRENCY_ENV,
    DurableUsageOutbox,
    UsageOutboxError,
    delivery_concurrency_from_env,
)
from tests.serving.test_usage_outbox import _claimed_row, _outbox_settings, _QueuedClient


class SettlementClient:
    def __init__(self, *, fail_ack=False):
        self.rows = [_claimed_row(outbox_id=f"outbox-{i}") for i in range(8)]
        self.claimed = False
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.delivered = asyncio.Event()
        self.active = 0
        self.peak = 0
        self.acks = []
        self.rescheduled = []
        self.fail_ack = fail_ack
        self.claim_count = 0

    async def post(self, url, *, headers, json):
        status, result = 200, []
        if url.endswith("/claim_serving_usage_batch"):
            self.claim_count += 1
            assert json["p_limit"] == 8
            result = [] if self.claimed else self.rows
            self.claimed = True
        elif url.endswith("/durable"):
            self.active += 1
            self.peak = max(self.peak, self.active)
            if self.active == 8:
                self.entered.set()
            try:
                await self.release.wait()
            finally:
                self.active -= 1
            result = {
                "usageId": "usage-" + json["outboxId"],
                "ledgerId": None,
                "priceVersion": "captured-v1",
                "exactCostMicroUsd": 0,
                "billedCents": 0,
                "replay": False,
            }
        elif url.endswith("/acknowledge_serving_usage_delivered"):
            if self.fail_ack and json["p_outbox_id"] == "outbox-0":
                status = 400
            else:
                self.acks.append(json["p_outbox_id"])
                if len(self.acks) == 8:
                    self.delivered.set()
        elif url.endswith("/reschedule_serving_usage"):
            assert self.active == 0, "Delivery must end before releasing its lease"
            self.rescheduled.append(json["p_outbox_id"])
        return httpx.Response(status, json=result, request=httpx.Request("POST", url))


@pytest.mark.parametrize("shutdown_during_delivery", [False, True])
def test_bounded_batch_delivers_or_releases_every_lease(shutdown_during_delivery):
    async def run():
        client = SettlementClient()
        outbox = DurableUsageOutbox(
            _outbox_settings(),
            client=client,
            worker_id="worker",
            poll_seconds=60,
            delivery_concurrency=8,
        )
        await outbox.start()
        await asyncio.wait_for(client.entered.wait(), 1)
        assert len(outbox._active_leases) == 8
        assert client.claim_count == 1
        if not shutdown_during_delivery:
            client.release.set()
            await asyncio.wait_for(client.delivered.wait(), 1)
        await outbox.aclose()
        assert client.peak == 8
        assert client.active == 0
        assert not outbox._active_leases
        expected = {row["id"] for row in client.rows}
        assert set(client.rescheduled if shutdown_during_delivery else client.acks) == expected
        assert len(client.rescheduled) + len(client.acks) == 8

    asyncio.run(run())


def test_one_permanent_failure_does_not_orphan_other_settlements():
    async def run():
        client = SettlementClient(fail_ack=True)
        outbox = DurableUsageOutbox(
            _outbox_settings(),
            client=client,
            worker_id="worker",
            poll_seconds=60,
            delivery_concurrency=8,
        )
        await outbox.start()
        await asyncio.wait_for(client.entered.wait(), 1)
        client.release.set()
        await asyncio.wait_for(outbox._worker, 1)
        assert len(client.acks) == 7
        assert client.claim_count == 1
        with pytest.raises(UsageOutboxError, match="background_failure"):
            outbox.assert_healthy()
        with pytest.raises(UsageOutboxError, match="shutdown_failed"):
            await outbox.aclose()
        assert client.rescheduled == ["outbox-0"]
        assert client.active == 0

    asyncio.run(run())


@pytest.mark.parametrize("code", ["serving_usage_lease_lost", "serving_usage_identity_mismatch"])
def test_lease_loss_is_not_a_permanent_billing_conflict(code):
    async def run():
        client = _QueuedClient([(409, {"detail": {"code": code}}), (200, None)])
        outbox = DurableUsageOutbox(_outbox_settings(), client=client, worker_id="worker")
        row = _claimed_row()
        await outbox._deliver(row)
        assert not outbox._active_leases
        if code == "serving_usage_lease_lost":
            assert len(client.calls) == 1
            # Shutdown cannot reschedule work that now belongs to a different owner.
            await outbox.aclose()
            assert len(client.calls) == 1
        else:
            assert client.calls[1][0].endswith("/quarantine_serving_usage")
            assert client.calls[1][1]["p_reason"] == "permanent_http_409"

    asyncio.run(run())


@pytest.mark.parametrize(
    "body", [None, [], {"detail": None}, {"detail": []}, {"code": "serving_usage_lease_lost"}]
)
def test_malformed_conflict_response_does_not_bypass_quarantine(body):
    async def run():
        client = _QueuedClient([(409, body), (200, None)])
        outbox = DurableUsageOutbox(_outbox_settings(), client=client, worker_id="worker")
        await outbox._deliver(_claimed_row())
        assert client.calls[1][0].endswith("/quarantine_serving_usage")
        assert not outbox._active_leases

    asyncio.run(run())


def _settlement_result(outbox_id):
    return {
        "usageId": "usage-" + outbox_id,
        "ledgerId": None,
        "priceVersion": "captured-v1",
        "exactCostMicroUsd": 0,
        "billedCents": 0,
        "replay": False,
    }


class BacklogClient:
    """An outbox with `backlog` pending rows; settlements of `slow_ids` block until released."""

    def __init__(self, backlog, *, slow_ids=()):
        self.pending = [f"outbox-{i}" for i in range(backlog)]
        self.slow_ids = set(slow_ids)
        self.release_slow = asyncio.Event()
        self.claims = []
        self.recoveries = 0
        self.active = 0
        self.peak = 0
        self.acks = []
        self.rescheduled = []

    async def post(self, url, *, headers, json):
        status, result = 200, []
        if url.endswith("/recover_stale_serving_generations"):
            self.recoveries += 1
        elif url.endswith("/claim_serving_usage_batch"):
            self.claims.append(json["p_limit"])
            batch, self.pending = self.pending[: json["p_limit"]], self.pending[json["p_limit"] :]
            result = [_claimed_row(outbox_id=outbox_id) for outbox_id in batch]
        elif url.endswith("/durable"):
            self.active += 1
            self.peak = max(self.peak, self.active)
            try:
                if json["outboxId"] in self.slow_ids:
                    await self.release_slow.wait()
                else:
                    await asyncio.sleep(0)
            finally:
                self.active -= 1
            result = _settlement_result(json["outboxId"])
        elif url.endswith("/acknowledge_serving_usage_delivered"):
            self.acks.append(json["p_outbox_id"])
        elif url.endswith("/reschedule_serving_usage"):
            assert self.active == 0, "Delivery must end before releasing its lease"
            self.rescheduled.append(json["p_outbox_id"])
        return httpx.Response(status, json=result, request=httpx.Request("POST", url))


def test_slow_settlement_does_not_hold_back_the_rest_of_the_backlog():
    async def run():
        # one settlement hangs; the old drainer waited for it before claiming anything else.
        client = BacklogClient(40, slow_ids={"outbox-0"})
        outbox = DurableUsageOutbox(
            _outbox_settings(),
            client=client,
            worker_id="worker",
            poll_seconds=60,
            delivery_concurrency=4,
        )
        await outbox.start()
        for _ in range(200):
            if len(client.acks) == 39:
                break
            await asyncio.sleep(0)
        assert len(client.acks) == 39
        assert "outbox-0" not in client.acks
        assert client.peak <= 4
        assert all(limit <= 4 for limit in client.claims)
        assert outbox._active_leases == {"outbox-0"}
        await outbox.aclose()
        assert client.rescheduled == ["outbox-0"]
        assert not outbox._active_leases

    asyncio.run(run())


def test_concurrency_bounds_claims_and_settlements_in_flight():
    async def run():
        client = BacklogClient(100, slow_ids={f"outbox-{i}" for i in range(100)})
        outbox = DurableUsageOutbox(
            _outbox_settings(),
            client=client,
            worker_id="worker",
            poll_seconds=60,
            delivery_concurrency=12,
        )
        await outbox.start()
        for _ in range(50):
            await asyncio.sleep(0)
        # every slot is busy and nothing finishes: one full claim, no over-claiming.
        assert client.claims == [12]
        assert client.peak == 12
        assert len(outbox._active_leases) == 12
        client.release_slow.set()
        for _ in range(2000):
            if len(client.acks) == 100:
                break
            await asyncio.sleep(0)
        assert sorted(client.acks) == sorted(f"outbox-{i}" for i in range(100))
        assert client.peak == 12
        # refills wait for a quarter of the slots, so the backlog is claimed in batches.
        assert all(3 <= limit <= 12 for limit in client.claims)
        await outbox.aclose()
        assert client.rescheduled == []

    asyncio.run(run())


def test_stale_generation_recovery_runs_on_its_interval_not_per_claim():
    async def run():
        now = [1000.0]
        client = BacklogClient(64)
        outbox = DurableUsageOutbox(
            _outbox_settings(),
            client=client,
            worker_id="worker",
            poll_seconds=60,
            delivery_concurrency=4,
            recovery_interval_seconds=30.0,
            monotonic=lambda: now[0],
        )
        await outbox.start()
        for _ in range(500):
            if len(client.acks) == 64:
                break
            await asyncio.sleep(0)
        assert len(client.acks) == 64
        assert len(client.claims) >= 16
        # start() recovered once; none of the claims since re-ran the sweep.
        assert client.recoveries == 1
        now[0] += 30.0
        outbox._wake.set()
        for _ in range(20):
            await asyncio.sleep(0)
        assert client.recoveries == 2
        await outbox.aclose()

    asyncio.run(run())


def test_delivery_concurrency_env_defaults_and_rejects_malformed_values():
    assert delivery_concurrency_from_env({}) == DEFAULT_DELIVERY_CONCURRENCY
    assert delivery_concurrency_from_env({DELIVERY_CONCURRENCY_ENV: " "}) == (
        DEFAULT_DELIVERY_CONCURRENCY
    )
    assert delivery_concurrency_from_env({DELIVERY_CONCURRENCY_ENV: "48"}) == 48
    for bad in ("0", "65", "-1", "abc", "8.5"):
        with pytest.raises(UsageOutboxError, match="usage_delivery_concurrency_invalid"):
            delivery_concurrency_from_env({DELIVERY_CONCURRENCY_ENV: bad})


@pytest.mark.parametrize("bad", [0, 65, True, 8.0])
def test_outbox_rejects_out_of_range_concurrency(bad):
    with pytest.raises(UsageOutboxError, match="usage_delivery_concurrency_invalid"):
        DurableUsageOutbox(
            _outbox_settings(), client=SettlementClient(), worker_id="w", delivery_concurrency=bad
        )
