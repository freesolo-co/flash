"""Flash Pool per-token billing: pricing math, idempotent usage drain, whole-cent settlement with
carry, and charge delivery through the existing idempotent training charge route."""

from __future__ import annotations

import json
from decimal import Decimal

import pytest

from flash.server.billing.charges import BillingError
from flash.server.pool import billing, store
from flash.server.pool.pricing import (
    PricingError,
    derived_price,
    price_for,
    price_version,
)
from tests._helpers.pool_worker import FakeWorker

MODEL = "Qwen/Qwen3.5-9B-Base"


@pytest.fixture
def pool_db(tmp_path, monkeypatch):
    monkeypatch.setenv("FLASH_POOL_DB", str(tmp_path / "pool.db"))
    monkeypatch.setenv("FREESOLO_INTERNAL_KEY", "k")
    monkeypatch.setenv("FLASH_POOL_PRICES", json.dumps({MODEL: {"train": 1.0, "sample": 2.0}}))
    store.reset_for_tests()
    yield
    store.reset_for_tests()


@pytest.fixture
def worker(pool_db):
    fake = FakeWorker("pw-bill").start()
    store.insert_worker(
        worker_id=fake.worker_id, base_model=MODEL, provider="static", url=fake.url, state="ready"
    )
    store.insert_session(
        session_id="ps-1",
        org_id="org-a",
        base_model=MODEL,
        lora_rank=32,
        optimizer="adamw",
        worker_id=fake.worker_id,
        state="active",
    )
    yield fake
    fake.stop()


def _row():
    return store.worker("pw-bill")


def test_derived_prices_follow_the_cost_model(monkeypatch):
    monkeypatch.delenv("FLASH_POOL_PRICES", raising=False)
    monkeypatch.delenv("FLASH_POOL_PRICE_MARGIN", raising=False)
    price = derived_price(MODEL)
    # 9.7B dense on an H100 (500 TFLOPs) at the $1.26 catalog Spot rate, margin 5:
    #   train   = 6*9.7e9*1e6 / (500e12*0.85) s = 136.9 s = $0.04793 -> x5 = 0.2397
    #   prefill = a third of train                                  -> 0.0799
    #   sample  = 2*9.7e9*1e6 / (500e12*0.25) s = 155.2 s = $0.05432 -> x5 = 0.2716
    assert price.as_dict() == {
        "prefill": "0.0799",
        "cached_prefill": "0.0160",
        "sample": "0.2716",
        "train": "0.2397",
    }
    monkeypatch.setenv("FLASH_POOL_PRICE_MARGIN", "10")
    assert derived_price(MODEL).train == Decimal("0.4793")


def test_overrides_merge_with_derived_and_version_tracks_them(pool_db):
    price = price_for(MODEL)
    assert price.train == Decimal("1.0")
    assert price.sample == Decimal("2.0")
    assert price.prefill == derived_price(MODEL).prefill
    assert price.source == "configured"
    assert price_version(price) != price_version(derived_price(MODEL))
    assert price.cost_usd("train", 1_500_000) == Decimal("1.5")
    assert price.cost_usd("sample", 1) == Decimal("0.000002")
    with pytest.raises(PricingError):
        price.cost_usd("train", -1)
    with pytest.raises(PricingError):
        price_for("Qwen/Unknown")


def test_bad_price_config_is_refused(monkeypatch):
    monkeypatch.setenv("FLASH_POOL_PRICES", json.dumps({MODEL: {"train": -1}}))
    with pytest.raises(PricingError):
        price_for(MODEL)
    monkeypatch.setenv("FLASH_POOL_PRICES", json.dumps({MODEL: {"bogus": 1}}))
    with pytest.raises(PricingError):
        price_for(MODEL)


def test_double_drain_records_each_event_once(worker):
    for _ in range(5):
        worker.add_usage("ps-1", "train", 1_000_000)
    assert billing.drain_worker(_row()) == 5  # three pages of two
    assert _row()["usage_cursor"] == "5"
    assert billing.drain_worker(_row()) == 0
    store.update_worker("pw-bill", usage_cursor=None)  # a lost cursor replays every page
    assert billing.drain_worker(_row()) == 0
    count = store.row("SELECT COUNT(*) AS n FROM pool_usage_events")["n"]
    assert count == 5


def test_double_drain_and_settle_charge_once(worker):
    worker.add_usage("ps-1", "train", 2_000_000)  # $2.00
    worker.add_usage("ps-1", "sample", 1_234_567)  # $2.469134
    posted: list[dict] = []

    def post(body):
        posted.append(body)
        return {"amountCents": body["costCents"]}

    for _ in range(2):
        billing.drain_worker(_row())
        store.update_worker("pw-bill", usage_cursor=None)
        billing.settle(final_grace_s=300)
        billing.deliver(post=post)
    assert len(posted) == 1
    body = posted[0]
    assert body["runId"] == "pool-ps-1-0"
    assert body["orgId"] == "org-a"
    assert body["costCents"] == 446  # floor($4.469134); the rest carries
    assert body["method"] == "pool"
    assert body["model"] == MODEL
    assert body["estimate"]["tokens"] == {"train": 2_000_000, "sample": 1_234_567}
    assert body["estimate"]["carryOutUsd"] == "0.009134"
    settlement = store.row("SELECT * FROM pool_settlements")
    assert settlement["state"] == "charged"


def test_sub_cent_usage_carries_and_final_settlement_rounds(worker):
    worker.add_usage("ps-1", "train", 4_000)  # $0.004
    billing.drain_worker(_row())
    assert billing.settle(final_grace_s=300) == []  # under a cent: nothing sealed yet
    worker.add_usage("ps-1", "train", 3_000)  # total $0.007
    billing.drain_worker(_row())
    assert billing.settle(final_grace_s=300) == []
    store.update_session("ps-1", state="closed", closed_at=0.0)
    (sealed,) = billing.settle(final_grace_s=300)
    settlement = store.row("SELECT * FROM pool_settlements WHERE settlement_id = ?", (sealed,))
    assert settlement["amount_cents"] == 1  # $0.007 rounds half-up to one cent at the end
    assert billing.settle(final_grace_s=300) == []  # nothing carries past the final one


def test_carry_reaches_the_next_settlement(worker):
    worker.add_usage("ps-1", "train", 15_000)  # $0.015 -> 1 cent, carry 0.005
    billing.drain_worker(_row())
    (first,) = billing.settle(final_grace_s=300)
    worker.add_usage("ps-1", "train", 6_000)  # 0.005 + 0.006 = 0.011 -> 1 cent
    billing.drain_worker(_row())
    (second,) = billing.settle(final_grace_s=300)
    amounts = [
        store.row("SELECT amount_cents FROM pool_settlements WHERE settlement_id = ?", (s,))[
            "amount_cents"
        ]
        for s in (first, second)
    ]
    assert amounts == [1, 1]
    assert second == "pool-ps-1-1"


def test_events_bill_the_session_org_not_the_worker_claim(worker):
    worker.add_usage("ps-1", "train", 1_000_000, org_id="org-evil")
    billing.drain_worker(_row())
    assert store.row("SELECT org_id FROM pool_usage_events")["org_id"] == "org-a"


def test_malformed_events_are_skipped_without_blocking_the_cursor(worker):
    worker.events.append({"event_id": "bad", "session_id": "ps-1", "kind": "nope", "tokens": 5})
    worker.add_usage("ps-1", "train", 10)
    assert billing.drain_worker(_row()) == 1


def test_transient_charge_failure_retries_and_402_flags_the_org(worker):
    worker.add_usage("ps-1", "train", 1_000_000)
    billing.drain_worker(_row())
    billing.settle(final_grace_s=300)
    unpaid: list[str] = []

    def outage(body):
        raise BillingError(503, "down")

    assert billing.deliver(post=outage, now=1000.0)["retry"] == 1
    assert billing.deliver(post=outage, now=1001.0)["retry"] == 0  # backing off

    def broke(body):
        raise BillingError(402, "insufficient_balance")

    assert billing.deliver(post=broke, on_unpaid=unpaid.append, now=10_000.0)["retry"] == 1
    assert unpaid == ["org-a"]
    ok = billing.deliver(post=lambda b: {"amountCents": b["costCents"]}, now=100_000.0)
    assert ok["charged"] == 1


def test_permanent_charge_rejection_stops_retrying(worker):
    worker.add_usage("ps-1", "train", 1_000_000)
    billing.drain_worker(_row())
    billing.settle(final_grace_s=300)

    def invalid(body):
        raise BillingError(422, "bad body")

    assert billing.deliver(post=invalid)["rejected"] == 1
    assert store.row("SELECT state FROM pool_settlements")["state"] == "rejected"
    assert billing.deliver(post=invalid, now=10**10)["rejected"] == 0


def test_usage_for_an_unknown_session_still_bills_the_reported_org(worker):
    worker.add_usage("ps-ghost", "train", 1_000_000, org_id="org-b")
    billing.drain_worker(_row())
    (sealed,) = billing.settle(final_grace_s=300)
    settlement = store.row("SELECT * FROM pool_settlements WHERE settlement_id = ?", (sealed,))
    assert (settlement["org_id"], settlement["amount_cents"]) == ("org-b", 100)


def test_late_usage_after_the_final_settlement_nets_the_rounding(worker):
    store.update_session("ps-1", state="closed", closed_at=0.0)
    worker.add_usage("ps-1", "train", 6_000)  # $0.006, after the session closed
    billing.drain_worker(_row())
    billing.settle(final_grace_s=0)
    worker.add_usage("ps-1", "train", 6_000)  # another late $0.006
    billing.drain_worker(_row())
    billing.settle(final_grace_s=0)
    total = store.row("SELECT SUM(amount_cents) AS c FROM pool_settlements")["c"]
    assert total == 1  # $0.012 bills one cent, not one per late batch
