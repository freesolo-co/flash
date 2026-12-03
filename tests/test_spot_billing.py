"""Customer charges retain the chosen Spot tariff through completion and recovery."""

from dataclasses import replace

import pytest

from flash.core.spec import GpuSpec
from flash.providers.nebius.pricing import quote_rate, tariff
from flash.runner.lifecycle.state import RunStatus
from tests.test_charge_pricing import _spec

H100_RATE, H200_RATE, B200_RATE = (tariff()[gpu] for gpu in ("H100", "H200", "B200"))  # per class


def spot_spec(gpu="H100", *, legacy_preference=False):
    choice = {"providers": ("spot",)} if legacy_preference else {"spot": True}
    return replace(_spec(), gpu=GpuSpec(type=gpu, count=1, **choice))


# --- quote at the top Spot rate, bill each stretch at the class it actually ran on -------------


def _status(spec, remote_gpu, **fields):
    """A run submitted under the current tariff, the way submit records it."""
    remote = {"provider": "spot", "gpu": remote_gpu} if remote_gpu else None
    fields.setdefault("submitted_spot_rates", tariff())
    return RunStatus(run_id="r", state="running", spec=spec.to_dict(), remote=remote, **fields)


def _beat(status, hb):
    """Feed one heartbeat through the usage ledger the way record_heartbeat does."""
    from flash.runner.accounting.spot_usage import record

    prev = status.last_heartbeat
    same = isinstance(prev, dict) and prev.get("attempt") == hb.get("attempt")
    record(status, prev, hb, same_attempt=same)
    status.last_heartbeat = hb


def test_every_spot_quote_uses_the_top_spot_rate():
    from flash.providers.core.allocator import _cheapest_allocation
    from flash.providers.core.base import Candidate

    assert quote_rate() == 2.06  # the B200 rate, the costliest class
    allocation = _cheapest_allocation(
        [Candidate("spot", "H100", 1.4, 80, 1)], need=47, cost_per_step=None, provider_rank={}
    )
    assert (allocation.gpu, allocation.hourly_usd) == ("H100", 2.06)


@pytest.mark.parametrize(
    ("usage", "factor"),
    [
        ({"H100": 10}, H100_RATE / B200_RATE),  # all on H100: its rate of the B200 quote rate
        ({"H200": 10}, H200_RATE / B200_RATE),
        ({"B200": 10}, 1.0),
        ({"H100": 5, "B200": 5}, (H100_RATE + B200_RATE) / (2 * B200_RATE)),  # half and half
        (None, 1.0),  # no ledger (runs launched before this accounting): the quote
    ],
)
def test_rate_factor_weights_usage_by_class(usage, factor):
    from types import SimpleNamespace

    from flash.runner.accounting.spot_usage import rate_factor

    hb = {"spot_usage_by_gpu": usage} if usage is not None else {}
    status = SimpleNamespace(last_heartbeat=hb, submitted_spot_rates=tariff())
    assert rate_factor(status) == pytest.approx(factor)


@pytest.mark.parametrize(
    ("usage", "factor"),
    [
        ({"H100": 10}, 0.8),  # $2.00 of the $2.50 quote rate the run accepted
        ({"H200": 10}, 1.0),
        ({"H100": 5, "H200": 5}, 0.9),
    ],
)
def test_runs_quoted_before_rates_were_recorded_settle_on_the_legacy_tariff(usage, factor):
    """A run submitted under the old $2.00/$2.50 tariff is never repriced by a later rate change:
    an H100-only run with an accepted $2.50 quote still settles at $2.00, not at the current
    table's H100/H200 ratio."""
    from types import SimpleNamespace

    from flash.runner.accounting.spot_usage import rate_factor

    legacy = SimpleNamespace(last_heartbeat={"spot_usage_by_gpu": usage})  # no recorded rates
    assert rate_factor(legacy) == pytest.approx(factor)
    assert 2.5 * rate_factor(
        SimpleNamespace(last_heartbeat={"spot_usage_by_gpu": {"H100": 1}})
    ) == (pytest.approx(2.0))


def test_recorded_submit_rates_survive_a_later_rate_change(monkeypatch):
    from decimal import Decimal
    from types import SimpleNamespace

    from flash.providers.nebius import pricing
    from flash.runner.accounting.spot_usage import rate_factor

    status = SimpleNamespace(
        last_heartbeat={"spot_usage_by_gpu": {"H100": 10}},
        submitted_spot_rates={"H100": 2.1, "H200": 2.6},
    )
    monkeypatch.setattr(
        pricing,
        "SPOT_GPUS",
        {
            "H100": pricing.SpotGpu("gpu-h100-sxm", 16, 200, Decimal("3.00")),
            "H200": pricing.SpotGpu("gpu-h200-sxm", 16, 200, Decimal("4.00")),
        },
    )
    assert rate_factor(status) == pytest.approx(2.1 / 2.6)


def test_steps_are_credited_to_the_class_that_reached_them_once():
    spec = spot_spec()
    status = _status(spec, "H100")
    for step in (1, 2, 3, 4):
        _beat(status, {"attempt": 0, "stage": "sft_step", "step": step})
    status.remote = {"provider": "spot", "gpu": "H200"}  # preempted; replacement is an H200
    for step in (3, 4, 5, 6):  # resumed from step 2: steps 3-4 repeat and are not billed twice
        _beat(status, {"attempt": 1, "stage": "sft_step", "step": step})
    _beat(status, {"attempt": 1, "stage": "checkpoint_deployable"})  # no step: totals carry
    assert status.last_heartbeat["spot_usage_by_gpu"] == {"H100": 4.0, "H200": 2.0}


def test_custom_session_mixing_classes_is_billed_per_attempt(tmp_path, monkeypatch):
    """Review case: a 1 h quote at the top rate, 900 s on H100 then 900 s on H200 is charged
    half the quote, each half at the class it ran on."""
    import json
    from types import SimpleNamespace

    from flash.custom.billing import session_charge
    from flash.runner.lifecycle import state

    custom = replace(spot_spec(), algorithm="custom")
    status = _status(custom, "H100")
    _beat(status, {"attempt": 0, "stage": "custom_step", "session_seconds": 900.0})
    status.remote = {"provider": "spot", "gpu": "H200"}
    _beat(status, {"attempt": 1, "stage": "custom_step", "session_seconds": 900.0})
    assert status.last_heartbeat["spot_usage_by_gpu"] == {"H100": 900.0, "H200": 900.0}

    monkeypatch.setattr(state, "artifacts_dir", lambda spec: str(tmp_path))
    (tmp_path / "metrics.json").write_text(json.dumps({"session_seconds": 900.0}))
    status.last_heartbeat["session_seconds_prior"] = 900.0
    status.estimated_cost_usd = quote_rate()
    charged = session_charge(status, SimpleNamespace(custom={"max_wall_seconds": 3600}))
    # 1,800 s of a 3,600 s cap, priced (900 x H100 + 900 x H200) / (1,800 x quote rate)
    assert charged == pytest.approx(
        quote_rate() * 0.5 * (H100_RATE + H200_RATE) / (2 * quote_rate())
    )
    assert charged == pytest.approx(0.5 * (1.26 + 1.56) / 2)  # $0.705 at the current table


def test_allocation_admits_a_pinned_class_even_when_only_another_is_cheap(monkeypatch):
    """Review case: allocation never reads live prices, so an H100-pinned run is admitted and
    the queue can then take an H200 that is below its cap."""
    from flash.providers.core.base import AllocationConstraints
    from flash.providers.core.registry import get_provider
    from flash.providers.nebius import prices

    monkeypatch.setattr(prices, "affordable_offers", lambda **kw: pytest.fail("no live prices"))
    candidates = get_provider("spot").live_candidates(
        47, AllocationConstraints(max_gpu_count=1, gpu_type="H100")
    )
    assert [(c.gpu, c.gpu_count, c.hourly_usd) for c in candidates] == [("H100", 1, quote_rate())]


@pytest.mark.parametrize(
    ("chosen", "remote", "expected"),
    [
        (("spot", "H100"), {"gpu": "H200"}, ("H200", 141)),  # substituted: record what ran
        (("spot", "H100"), {"gpu": "H100"}, ("H100", 80)),
        (("spot", "H100"), {}, ("H100", 80)),
        (("modal", "H100"), {"gpu": "H200"}, ("H100", 80)),  # only Spot substitutes
    ],
)
def test_supervisor_records_the_class_actually_rented(chosen, remote, expected):
    from flash.providers.core.base import Candidate
    from flash.runner.supervise.execution import _rented_candidate

    rented = _rented_candidate(Candidate(chosen[0], chosen[1], 2.5, 80, 1), remote)
    assert (rented.gpu, rented.vram_gb) == expected


def test_submit_records_the_spot_tariff_only_for_spot_runs():
    from flash.runner.lifecycle.submit import _spot_tariff

    assert (
        _spot_tariff(spot_spec("H100"))
        == tariff()
        == {
            "H100": 1.26,
            "H200": 1.56,
            "B200": 2.06,
            "RTX Pro 6000": 1.10,
        }
    )
    regular = replace(spot_spec(), gpu=GpuSpec(type="H100", count=1, provider="modal"))
    assert _spot_tariff(regular) is None
