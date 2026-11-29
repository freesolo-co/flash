"""Release-first claims and batched $0 settlement in the durable usage drainer."""

import asyncio

import httpx
import pytest

from flash.serving.src.accounting.usage_outbox import DurableUsageOutbox, UsageOutboxError
from flash.serving.src.store.settings import Settings
from tests.serving.test_usage_outbox import _claimed_row, _outbox_settings

_RELEASE = "a" * 40


def _release_settings() -> Settings:
    return _outbox_settings().model_copy(update={"deployment_sha": _RELEASE})


def _agent_row(outbox_id):
    return {
        **_claimed_row(outbox_id=outbox_id),
        "traffic_principal_kind": "trusted_internal",
        "billing_attribution_explicit": True,
        "traffic_source": "training_agent",
    }


class DrainClient:
    """Serves one claim of `rows`, then empty claims; records every RPC and settlement."""

    def __init__(self, rows, *, release_claim=200, batch=200, settled=None):
        self.rows = list(rows)
        self.release_claim = release_claim
        self.batch = batch
        self.settled = settled
        self.calls = []
        self.durable = []
        self.acks = []
        self.done = asyncio.Event()

    def _claim(self):
        rows, self.rows = self.rows, []
        return rows

    async def post(self, url, *, headers, json):
        name = url.rsplit("/", 1)[-1]
        self.calls.append((name, json))
        status, result = 200, []
        if name == "claim_serving_usage_release_batch":
            status = self.release_claim
            result = self._claim() if status == 200 else {"code": "PGRST202"}
        elif name == "claim_serving_usage_batch":
            result = self._claim()
        elif name == "settle_nonbilling_serving_usage_batch":
            status = self.batch
            ids = json["p_outbox_ids"] if self.settled is None else self.settled
            result = [{"outbox_id": outbox_id} for outbox_id in ids] if status == 200 else {}
        elif name == "durable":
            self.durable.append(json["outboxId"])
            result = {
                "usageId": json["outboxId"],
                "ledgerId": None,
                "priceVersion": "captured-v1",
                "exactCostMicroUsd": 0,
                "billedCents": 0,
                "replay": False,
            }
        elif name == "acknowledge_serving_usage_delivered":
            self.acks.append(json["p_outbox_id"])
        return httpx.Response(status, json=result, request=httpx.Request("POST", url))

    def names(self, name):
        return [payload for call, payload in self.calls if call == name]


async def _drain(client, settings, *, until):
    outbox = DurableUsageOutbox(settings, client=client, worker_id="worker", poll_seconds=0.01)
    await outbox.start()
    for _ in range(500):
        if until(client, outbox):
            break
        await asyncio.sleep(0.001)
    await outbox.aclose()
    return outbox


def test_claims_prefer_the_routers_own_deployment_and_release():
    async def run():
        client = DrainClient([_claimed_row(outbox_id="outbox-1")])
        await _drain(client, _release_settings(), until=lambda c, _o: c.acks)
        claim = client.names("claim_serving_usage_release_batch")[0]
        assert claim["p_serving_deployment_id"] == "deployment-1"
        assert claim["p_serving_release"] == _RELEASE
        assert claim["p_worker_id"] == "worker"
        assert not client.names("claim_serving_usage_batch")
        assert client.acks == ["outbox-1"]

    asyncio.run(run())


def test_missing_release_claim_rpc_falls_back_to_the_global_claim_for_good():
    async def run():
        client = DrainClient([_claimed_row(outbox_id="outbox-1")], release_claim=404)
        outbox = await _drain(
            client,
            _release_settings(),
            until=lambda c, _o: len(c.names("claim_serving_usage_batch")) > 2,
        )
        assert len(client.names("claim_serving_usage_release_batch")) == 1
        assert client.acks == ["outbox-1"]
        assert outbox._background_error is None

    asyncio.run(run())


def test_release_claim_server_error_is_not_mistaken_for_a_missing_rpc():
    async def run():
        client = DrainClient([], release_claim=503)
        await _drain(
            client,
            _release_settings(),
            until=lambda c, _o: len(c.names("claim_serving_usage_release_batch")) > 1,
        )
        assert not client.names("claim_serving_usage_batch")

    asyncio.run(run())


def test_without_a_release_identity_claims_stay_global():
    async def run():
        client = DrainClient([_claimed_row(outbox_id="outbox-1")])
        await _drain(client, _outbox_settings(), until=lambda c, _o: c.acks)
        assert not client.names("claim_serving_usage_release_batch")

    asyncio.run(run())


def test_agent_rows_settle_in_one_rpc_and_billable_rows_per_row():
    async def run():
        rows = [_agent_row(f"agent-{i}") for i in range(5)] + [_claimed_row(outbox_id="billable")]
        client = DrainClient(rows)
        outbox = await _drain(
            client,
            _release_settings(),
            until=lambda c, _o: c.acks and c.names("settle_nonbilling_serving_usage_batch"),
        )
        batches = client.names("settle_nonbilling_serving_usage_batch")
        assert batches == [
            {"p_worker_id": "worker", "p_outbox_ids": [f"agent-{i}" for i in range(5)]}
        ]
        assert client.durable == ["billable"]
        assert client.acks == ["billable"]
        assert not outbox._active_leases

    asyncio.run(run())


def test_rows_the_batch_does_not_settle_go_through_the_backend():
    async def run():
        rows = [_agent_row("agent-0"), _agent_row("agent-1")]
        client = DrainClient(rows, settled=["agent-0", "not-requested"])
        outbox = await _drain(client, _release_settings(), until=lambda c, _o: c.acks)
        assert client.durable == ["agent-1"]
        assert client.acks == ["agent-1"]
        assert not outbox._active_leases

    asyncio.run(run())


@pytest.mark.parametrize(("status", "disables"), [(404, True), (503, False)])
def test_failed_batch_settles_every_row_per_row(status, disables):
    async def run():
        client = DrainClient([_agent_row("agent-0"), _agent_row("agent-1")], batch=status)
        outbox = await _drain(client, _release_settings(), until=lambda c, _o: len(c.acks) == 2)
        assert sorted(client.durable) == ["agent-0", "agent-1"]
        assert sorted(client.acks) == ["agent-0", "agent-1"]
        assert outbox._batch_zero_settlement is not disables
        assert outbox._background_error is None

    asyncio.run(run())


class BlockingFallbackClient:
    """`backlog` agent rows; the batch RPC answers 503, so every row falls back to the backend."""

    def __init__(self, backlog, *, fail_ack=()):
        self.pending = [f"agent-{i}" for i in range(backlog)]
        self.fail_ack = set(fail_ack)
        self.release = asyncio.Event()
        self.active = 0
        self.peak = 0
        self.acks = []
        self.rescheduled = []

    async def post(self, url, *, headers, json):
        name = url.rsplit("/", 1)[-1]
        status, result = 200, []
        if name in {"claim_serving_usage_release_batch", "claim_serving_usage_batch"}:
            batch, self.pending = self.pending[: json["p_limit"]], self.pending[json["p_limit"] :]
            result = [_agent_row(outbox_id) for outbox_id in batch]
        elif name == "settle_nonbilling_serving_usage_batch":
            status, result = 503, {}
        elif name == "durable":
            self.active += 1
            self.peak = max(self.peak, self.active)
            try:
                if json["outboxId"] not in self.fail_ack:
                    await self.release.wait()
            finally:
                self.active -= 1
            result = {
                "usageId": json["outboxId"],
                "ledgerId": None,
                "priceVersion": "captured-v1",
                "exactCostMicroUsd": 0,
                "billedCents": 0,
                "replay": False,
            }
        elif name == "acknowledge_serving_usage_delivered":
            if json["p_outbox_id"] in self.fail_ack:
                status, result = 400, {}
            else:
                self.acks.append(json["p_outbox_id"])
        elif name == "reschedule_serving_usage":
            assert self.active == 0, "a lease was released under a running delivery"
            self.rescheduled.append(json["p_outbox_id"])
        return httpx.Response(status, json=result, request=httpx.Request("POST", url))


async def _settle_ticks(ticks=200):
    for _ in range(ticks):
        await asyncio.sleep(0.001)


def test_batch_fallback_deliveries_count_against_the_concurrency_limit():
    async def run():
        # the review's scenario: limit 4, the batch RPC answers 503, every row falls back.
        client = BlockingFallbackClient(20)
        outbox = DurableUsageOutbox(
            _release_settings(),
            client=client,
            worker_id="worker",
            poll_seconds=0.01,
            delivery_concurrency=4,
        )
        await outbox.start()
        await _settle_ticks()
        assert client.peak == 4
        assert len(outbox._active_leases) == 4
        client.release.set()
        for _ in range(2000):
            if len(client.acks) == 20:
                break
            await asyncio.sleep(0.001)
        await outbox.aclose()
        assert sorted(client.acks) == sorted(f"agent-{i}" for i in range(20))
        assert client.peak <= 4

    asyncio.run(run())


def test_a_failed_fallback_waits_for_its_siblings_before_the_batch_ends():
    async def run():
        client = BlockingFallbackClient(2, fail_ack={"agent-0"})
        outbox = DurableUsageOutbox(
            _release_settings(), client=client, worker_id="worker", poll_seconds=60
        )
        await outbox.start()
        await _settle_ticks()
        # agent-0 failed permanently while agent-1 is still settling: the worker must not stop.
        assert client.active == 1
        assert not outbox._worker.done()
        client.release.set()
        await asyncio.wait_for(outbox._worker, 1)
        assert client.acks == ["agent-1"]
        with pytest.raises(UsageOutboxError, match="background_failure"):
            outbox.assert_healthy()
        with pytest.raises(UsageOutboxError, match="shutdown_failed"):
            await outbox.aclose()
        assert client.rescheduled == ["agent-0"]

    asyncio.run(run())


def test_shutdown_cancels_and_awaits_every_fallback_before_releasing_leases():
    async def run():
        client = BlockingFallbackClient(3)
        outbox = DurableUsageOutbox(
            _release_settings(), client=client, worker_id="worker", poll_seconds=60
        )
        await outbox.start()
        await _settle_ticks()
        assert client.active == 3
        # reschedule asserts that no delivery is still running when its lease is released.
        await outbox.aclose()
        assert client.active == 0
        assert sorted(client.rescheduled) == ["agent-0", "agent-1", "agent-2"]
        assert not outbox._active_leases

    asyncio.run(run())
