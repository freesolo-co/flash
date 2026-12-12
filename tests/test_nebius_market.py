"""Market-following Spot entry threshold and bid (``flash.providers.nebius.market``); offline."""

import math
import time
from decimal import Decimal
from types import SimpleNamespace

import pytest

from flash.providers.nebius import market, queue
from flash.providers.nebius.prices import Offer

NOW = 1_800_000_000.0
HOUR = 3600.0


def _flat(price, hours=72, *, spike=None):
    points = [(NOW - h * HOUR, price) for h in range(hours)]
    if spike is not None:
        points.append((NOW - 5 * HOUR, spike))
    return points


def _serve(monkeypatch, series):
    monkeypatch.setattr(market, "history", lambda: series)


def test_bid_is_two_percent_over_the_pool_week_high_rounded_up(monkeypatch):
    _serve(monkeypatch, {("gpu-h200-sxm", "eu-north1"): _flat(0.8, spike=2.1)})
    # 1.02 x $2.10 = $2.142 -> $2.16 (next $0.06 step)
    assert market.bid_usd("H200", "eu-north1", 0.8, now=NOW) == Decimal("2.16")


def test_a_vm_starting_at_its_week_high_gets_twenty_percent_headroom(monkeypatch):
    _serve(monkeypatch, {("gpu-h200-sxm", "eu-north1"): _flat(2.5)})
    # live = week high = $2.50: 1.02 x 2.50 = $2.55 would stop it on the next uptick
    assert market.bid_usd("H200", "eu-north1", 2.5, now=NOW) == Decimal("3.00")


def test_bid_never_falls_below_the_live_price_plus_margin(monkeypatch):
    _serve(monkeypatch, {("gpu-h200-sxm", "eu-north1"): _flat(0.8)})
    assert market.bid_usd("H200", "eu-north1", 3.0, now=NOW) == Decimal("3.60")  # 1.2 x live


def test_bid_ignores_prices_older_than_a_week_and_uses_the_regional_platform(monkeypatch):
    old = [(NOW - 8 * 86400, 9.0)]
    _serve(monkeypatch, {("gpu-rtx6000-a", "uk-south2"): old + _flat(1.0)})
    assert market.bid_usd("RTX Pro 6000", "uk-south2", 0.5, now=NOW) == Decimal(
        "1.02"
    )  # 1.02 x 1.0, already a $0.06 step


def test_bid_without_history_is_twice_the_rate(monkeypatch):
    _serve(monkeypatch, {})
    assert market.bid_usd("H100", "eu-north1", 0.9, now=NOW) == Decimal("2.52")  # 2 x 1.26
    assert market.bid_usd("H100", "eu-north1", 3.0, now=NOW) == Decimal("3.60")  # 1.2 x live


def test_an_explicit_fixed_cap_is_the_bid(monkeypatch):
    from dataclasses import replace

    from flash.providers.nebius import pricing

    monkeypatch.setattr(pricing, "SPOT_GPUS", dict(pricing.SPOT_GPUS))
    pricing.SPOT_GPUS["H100"] = replace(pricing.SPOT_GPUS["H100"], keep_running_usd=Decimal("0.9"))
    _serve(monkeypatch, {("gpu-h100-sxm", "eu-north1"): _flat(5.0)})
    assert market.bid_usd("H100", "eu-north1", 0.8, now=NOW) == Decimal("0.9")


def test_entry_range_is_the_3_day_p25_and_7_day_p90_of_hourly_best_cost(monkeypatch):
    # pool A is $1.00 every hour; pool B is $0.50 in a third of the hours, else $2.00
    a = [(NOW - h * HOUR, 1.0) for h in range(72)]
    b = [(NOW - h * HOUR, 0.5 if h % 3 == 0 else 2.0) for h in range(72)]
    # older than 3 days: not in the low, but in the 7-day top
    old = [(NOW - (100 + h) * HOUR, 3.0) for h in range(30)]
    _serve(monkeypatch, {("gpu-h100-sxm", "eu-north1"): a + old, ("gpu-h200-sxm", "eu-north1"): b})
    pools = [("H100", "eu-north1"), ("H200", "eu-north1")]
    assert market.entry_range(pools, lambda gpu, usd: usd, now=NOW) == (0.5, 3.0)


def test_entry_range_top_is_never_below_the_low(monkeypatch):
    # a market that only rose: the week's P90 can sit under the last 3 days' P25
    rising = [(NOW - h * HOUR, 2.0) for h in range(72)] + [
        (NOW - (72 + h) * HOUR, 1.0) for h in range(96)
    ]
    _serve(monkeypatch, {("gpu-h100-sxm", "eu-north1"): rising})
    assert market.entry_range([("H100", "eu-north1")], lambda g, u: u, now=NOW) == (2.0, 2.0)


def test_entry_range_needs_enough_history(monkeypatch):
    _serve(monkeypatch, {("gpu-h100-sxm", "eu-north1"): _flat(1.0, 5)})
    assert market.entry_range([("H100", "eu-north1")], lambda g, u: u, now=NOW) is None


def test_entry_bar_climbs_logarithmically_from_low_to_top_over_90_minutes_then_lifts():
    assert market.MAX_WAIT_S == 90 * 60
    assert market.entry_bar((1.0, 3.0), 0) == 1.0
    assert market.entry_bar((1.0, 3.0), -60) == 1.0  # clock skew never lowers the bar below the low
    climb = lambda minutes: math.log1p(minutes / 15) / math.log1p(90 / 15)  # noqa: E731
    assert market.entry_bar((1.0, 3.0), 15 * 60) == pytest.approx(1 + 2 * climb(15))
    assert market.entry_bar((1.0, 3.0), HOUR) == pytest.approx(1 + 2 * climb(60))
    # fast at first, then flattening: most of the climb is done within the first half hour
    assert climb(15) == pytest.approx(0.356, abs=1e-3)
    assert climb(30) == pytest.approx(0.565, abs=1e-3)
    assert climb(60) == pytest.approx(0.827, abs=1e-3)
    assert climb(30) - climb(15) < climb(15) - climb(0)
    # the climb spans the spread: a calm market climbs gently
    assert market.entry_bar((1.0, 1.4), HOUR) == pytest.approx(1 + 0.4 * climb(60))
    assert market.entry_bar((1.0, 1.0), HOUR) == pytest.approx(1.0)
    assert market.entry_bar((1.0, 3.0), 90 * 60 - 1) == pytest.approx(3.0, abs=1e-3)
    assert market.entry_bar((1.0, 3.0), 90 * 60) == math.inf
    assert market.entry_bar(None, 0) == math.inf


@pytest.fixture
def one_region(monkeypatch):
    from flash.providers.nebius import config

    monkeypatch.setattr(
        config, "regions", lambda: {"eu-north1": SimpleNamespace(nebius_region="eu-north1")}
    )
    monkeypatch.setattr(market.time, "time", lambda: NOW)


def test_queue_waits_above_the_low_and_starts_at_it(monkeypatch, one_region):
    # 60 h at $0.80 and 12 h at $2.00: low (P25) $0.80, cap (P90) $2.00
    usual = _flat(0.8, hours=60) + [(NOW - (60 + h) * HOUR, 2.0) for h in range(12)]
    _serve(monkeypatch, {("gpu-h200-sxm", "eu-north1"): usual})
    dear = [Offer("H200", 1, 1.6, "eu-north1")]
    kept, why = queue._entry_check(dear, ("H200",), 1, None, 0)
    assert kept == []
    assert "100% above its 3-day low" in why
    assert "90 more min" in why
    cheap = [Offer("H200", 1, 0.8, "eu-north1")]
    assert queue._entry_check(cheap, ("H200",), 1, None, 0) == (cheap, None)
    # twice the low: the bar climbs $0.80 -> $2.00 (the P90) logarithmically over 90 min and
    # reaches $1.60 (2/3 of the climb) after ~40 min
    assert queue._entry_check(dear, ("H200",), 1, None, 35 * 60)[0] == []
    assert queue._entry_check(dear, ("H200",), 1, None, 45 * 60) == (dear, None)
    # after the max wait any price is taken
    assert queue._entry_check(dear, ("H200",), 1, None, 90 * 60) == (dear, None)


def test_queue_compares_cost_per_step_so_a_faster_card_can_be_at_its_low(monkeypatch, one_region):
    _serve(
        monkeypatch,
        {("gpu-h100-sxm", "eu-north1"): _flat(1.0), ("gpu-h200-sxm", "eu-north1"): _flat(2.0)},
    )
    step = {"H100": 2.0, "H200": 1.0}  # H200 twice as fast: both cost $2.00 per step

    def cost_of(offer):
        return offer.hourly_usd * step[offer.gpu]

    offers = [Offer("H200", 1, 2.0, "eu-north1")]
    kept, _ = queue._entry_check(offers, ("H100", "H200"), 1, cost_of, 0)
    assert kept == offers


def test_queue_never_strands_a_run_on_missing_history(monkeypatch, one_region):
    _serve(monkeypatch, {})
    offers = [Offer("H100", 1, 5.0, "eu-north1")]
    assert queue._entry_check(offers, ("H100",), 1, None, 0) == (offers, None)


@pytest.mark.live_market
def test_history_keeps_the_last_good_copy_through_an_outage(monkeypatch):
    market._cache.update(at=0.0, ok=False, series={})
    calls = []

    def fetch():
        calls.append(1)
        if len(calls) > 1:
            raise RuntimeError("down")
        return {("gpu-h100-sxm", "eu-north1"): [(time.time(), 1.0)]}

    monkeypatch.setattr(market, "_fetch", fetch)
    try:
        first = market.history()
        market._cache["at"] -= market.CACHE_TTL_S + 1  # expire it
        assert market.history() == first  # outage: last good history kept
        assert len(calls) == 2
    finally:
        market._cache.update(at=0.0, ok=False, series={})


@pytest.mark.live_market
def test_fetch_reads_every_page_and_drops_bad_points(monkeypatch):
    def item(platform, region, points):
        return {
            "computeInstance": {"platform": platform},
            "region": region,
            "currency": "usd",
            "unitTitle": "GPU hour",
            "points": [{"timestamp": t, "value": v} for t, v in points],
        }

    pages = {
        "": {
            "items": [item("gpu-h100-sxm", "eu-north1", [("2026-12-01T00:00:00Z", "1.01")])],
            "nextPageToken": "p2",
        },
        "p2": {
            "items": [
                item(
                    "gpu-h200-sxm",
                    "eu-north2",
                    [("2026-12-01T00:00:00Z", "0.79"), ("2026-12-01T01:00:00Z", "NaN")],
                )
            ]
        },
    }

    def get_json(params):
        assert params["aggregation.granularity"] == "GRANULARITY_HOUR_1"
        return pages[params["pageToken"]]

    monkeypatch.setattr(market, "_get_json", get_json)
    series = market._fetch()
    assert series[("gpu-h100-sxm", "eu-north1")][0][1] == 1.01
    assert [v for _, v in series[("gpu-h200-sxm", "eu-north2")]] == [0.79]


def test_tariff_is_1_7x_the_previous_three_days_median_cheapest_price(monkeypatch):
    period = market.TARIFF_PERIOD_S
    now = 100 * period + 5 * HOUR  # 5 h into a period
    start = 99 * period
    hours = range(72)
    # two H200 regions: the cheaper one sets each hour's price; median of the cheapest = $1.00
    a = [(start + h * HOUR, 1.0 if h % 2 else 0.9) for h in hours]
    b = [(start + h * HOUR, 1.1) for h in hours]
    current = [(100 * period + HOUR, 9.0)]  # this period: not priced in until the next update
    _serve(
        monkeypatch,
        {("gpu-h200-sxm", "eu-north1"): a + current, ("gpu-h200-sxm", "us-central1"): b},
    )
    # median of 36 x 0.9 and 36 x 1.0 = 0.95; 1.7 x 0.95 = 1.615 -> 1.62
    assert market.tariff_usd("H200", now=now) == Decimal("1.62")


def test_tariff_falls_back_to_the_catalog_rate_without_history(monkeypatch):
    from flash.providers.nebius import pricing

    _serve(monkeypatch, {})
    assert market.tariff_usd("H100", now=NOW) is None
    assert pricing.hourly_rate("H100") == 1.26
    assert pricing.tariff()["H200"] == 2.06


def test_every_rate_reader_uses_the_dynamic_rate(monkeypatch):
    from flash.providers.nebius import pricing

    monkeypatch.setattr(
        market, "tariff_usd", lambda gpu, now=None: {"H100": Decimal("1.10")}.get(gpu)
    )
    assert pricing.hourly_rate("H100") == 1.10
    assert pricing.tariff()["H100"] == 1.10
    assert pricing.tariff()["H200"] == 2.06  # no history for this class: catalog
    assert pricing.shape_price("H100", 1) == Decimal("1.10")
    assert pricing.quote_rate() == 2.66  # the costliest class


def test_no_pool_starts_above_its_own_seven_day_p90_even_after_the_wait(monkeypatch, one_region):
    # 60 hours at $0.80 and 13 at $1.50: the 7-day P90 is $1.50
    usual = _flat(0.8, hours=60) + [(NOW - (60 + h) * HOUR, 1.5) for h in range(13)]
    _serve(monkeypatch, {("gpu-h200-sxm", "eu-north1"): usual})
    spike = [Offer("H200", 1, 1.6, "eu-north1")]
    kept, why = queue._entry_check(spike, ("H200",), 1, None, 5 * HOUR)
    assert kept == []
    assert "above its pool's usual high" in why
    at_high = [Offer("H200", 1, 1.5, "eu-north1")]
    assert queue._entry_check(at_high, ("H200",), 1, None, 5 * HOUR) == (at_high, None)


def test_the_cap_is_per_pool_so_a_full_cheap_pool_never_strands_a_run(monkeypatch):
    from flash.providers.nebius import config

    monkeypatch.setattr(
        config,
        "regions",
        lambda: {
            "eu-north1": SimpleNamespace(nebius_region="eu-north1"),
            "us-central1": SimpleNamespace(nebius_region="us-central1"),
        },
    )
    monkeypatch.setattr(market.time, "time", lambda: NOW)
    # us-central1 has always been dearer than eu-north1's high; only it has a free slot now
    _serve(
        monkeypatch,
        {("gpu-h200-sxm", "eu-north1"): _flat(0.8), ("gpu-h200-sxm", "us-central1"): _flat(2.5)},
    )
    dear = [Offer("H200", 1, 2.5, "us-central1")]
    assert queue._entry_check(dear, ("H200",), 1, None, 6 * HOUR) == (dear, None)


def test_pool_cap_is_the_seven_day_p90(monkeypatch):
    monkeypatch.setattr(market.time, "time", lambda: NOW)
    prices = [1.0] * 150 + [2.0] * 10  # the top 6% is a spike
    points = [(NOW - (168 - i) * HOUR, p) for i, p in enumerate(prices)]
    _serve(monkeypatch, {("gpu-h200-sxm", "eu-north1"): points})
    assert market.pool_cap("H200", "eu-north1") == 1.0  # not the $2.00 spike


def test_gpu_catalog_lists_the_dynamic_spot_rates(monkeypatch, capsys):
    from types import SimpleNamespace

    from flash.cli.commands.ops import catalog
    from flash.cli.ui import render

    monkeypatch.setattr(market, "tariff_usd", lambda gpu, now=None: Decimal("1.43"))
    monkeypatch.setattr(render, "styled", lambda: False)
    catalog.cmd_gpus(SimpleNamespace(json=False))
    rows = [line for line in capsys.readouterr().out.splitlines() if "(Spot)" in line]
    assert len(rows) == 4
    assert all(row.rstrip().endswith("1.430") for row in rows)


@pytest.mark.live_market
def test_price_history_needs_no_optional_dependency(monkeypatch):
    """The base install has no httpx; ``flash gpus`` must still read live rates."""
    import builtins
    import io
    import json
    import urllib.request

    real_import = builtins.__import__

    def no_httpx(name, *args, **kwargs):
        if name == "httpx" or name.startswith("httpx."):
            raise ModuleNotFoundError(name)
        return real_import(name, *args, **kwargs)

    seen = []

    def urlopen(request, timeout):
        seen.append(request.full_url)
        assert request.get_header("User-agent") == "flash"
        return io.BytesIO(json.dumps({"items": []}).encode())

    monkeypatch.setattr(builtins, "__import__", no_httpx)
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    assert market._fetch() == {}
    assert len(seen) == 1
    assert seen[0].startswith(market.SERIES_URL + "?")


def test_tariff_median_is_exact_so_no_stray_cent_is_added(monkeypatch):
    period = market.TARIFF_PERIOD_S
    start = 99 * period
    # 36 h at $0.40 and 36 h at $0.80: median $0.60 exactly (as floats it is 0.6000000000000001)
    points = [(start + h * HOUR, 0.4 if h < 36 else 0.8) for h in range(72)]
    _serve(monkeypatch, {("gpu-h200-sxm", "eu-north1"): points})
    assert market.tariff_usd("H200", now=100 * period) == Decimal("1.02")


def _status(monkeypatch, **quote):
    from flash.runner.lifecycle import status

    record = SimpleNamespace(state="queued", error=None, **quote)
    monkeypatch.setattr(status, "get_status", lambda run: record)


@pytest.mark.parametrize(
    ("quote", "opt_in", "skips"),
    [
        ({"expected_cost_usd": 0.07, "estimated_cost_usd": 0.20}, False, True),
        ({"expected_cost_usd": 0.99, "estimated_cost_usd": 3.00}, False, True),
        ({"expected_cost_usd": 1.00, "estimated_cost_usd": 1.00}, False, False),
        ({"expected_cost_usd": 4.50, "estimated_cost_usd": 6.00}, False, False),
        # no typical quote (custom runs, older records): the estimate, never below it, decides
        ({"expected_cost_usd": None, "estimated_cost_usd": 0.40}, False, True),
        ({"expected_cost_usd": None, "estimated_cost_usd": 2.00}, False, False),
        ({"expected_cost_usd": None, "estimated_cost_usd": None}, False, False),
        # the opt-in keeps a cheap run waiting
        ({"expected_cost_usd": 0.07, "estimated_cost_usd": 0.20}, True, False),
    ],
)
def test_a_run_quoted_under_a_dollar_skips_the_price_wait(monkeypatch, quote, opt_in, skips):
    assert market.NO_WAIT_BELOW_USD == 1.00
    _status(monkeypatch, **quote)
    assert queue.skips_price_wait("run", opt_in) is skips


def test_an_unreadable_status_waits(monkeypatch):
    from flash.runner.lifecycle import status

    def broken(run):
        raise OSError("disk")

    monkeypatch.setattr(status, "get_status", broken)
    assert queue.skips_price_wait("run") is False


def test_skipping_the_wait_keeps_the_pool_cap(monkeypatch, one_region):
    # low (P25) $0.80, pool cap (P90) $2.00
    usual = _flat(0.8, hours=60) + [(NOW - (60 + h) * HOUR, 2.0) for h in range(12)]
    _serve(monkeypatch, {("gpu-h200-sxm", "eu-north1"): usual})
    dear = [Offer("H200", 1, 1.6, "eu-north1")]
    assert queue._entry_check(dear, ("H200",), 1, None, 0)[0] == []  # a run that waits
    assert queue._entry_check(dear, ("H200",), 1, None, 0, wait=False) == (dear, None)
    spike = [Offer("H200", 1, 2.4, "eu-north1")]
    kept, why = queue._entry_check(spike, ("H200",), 1, None, 0, wait=False)
    assert kept == []
    assert "above its pool's usual high" in why


def _price_queue(monkeypatch, offers):
    from flash.providers.nebius import queue_board
    from flash.runner.lifecycle import startup, status

    lines = []
    monkeypatch.setattr(queue, "affordable_offers", lambda **kw: offers)
    monkeypatch.setattr(queue, "slot_available", lambda region, **kw: True)
    monkeypatch.setattr(status, "_update", lambda run, state: None)
    monkeypatch.setattr(startup, "record_startup_stage", lambda *a, **kw: None)
    monkeypatch.setattr(queue_board, "view", lambda run: None)
    monkeypatch.setattr(queue_board, "join", lambda run, gpus: None)
    monkeypatch.setattr(queue_board, "queue_line", lambda view, gpus, reason, detail: detail)
    monkeypatch.setattr(queue_board, "status_extra", lambda view, reason: {})
    monkeypatch.setattr(queue.time, "sleep", lambda s: lines.append("slept"))
    monkeypatch.setattr(queue, "_account_rank", lambda region: 0)
    return lines


@pytest.mark.parametrize(("expected", "starts"), [(0.07, True), (0.99, True), (1.0, False)])
def test_the_queue_starts_a_cheap_run_at_once_and_holds_a_dearer_one(
    monkeypatch, one_region, expected, starts
):
    """Both sides of ``NO_WAIT_BELOW_USD`` through ``wait_for_price``: same market, same offer."""
    import io

    usual = _flat(0.8, hours=60) + [(NOW - (60 + h) * HOUR, 2.0) for h in range(12)]
    _serve(monkeypatch, {("gpu-h200-sxm", "eu-north1"): usual})
    offer = Offer("H200", 1, 1.6, "eu-north1")  # 100% above the 3-day low, under the pool cap
    _price_queue(monkeypatch, [offer])
    _status(monkeypatch, expected_cost_usd=expected, estimated_cost_usd=expected * 2)
    clock = iter([NOW + i for i in range(10_000)])
    monkeypatch.setattr(queue.time, "time", lambda: next(clock))
    log = io.StringIO()
    if starts:
        assert queue.wait_for_price("H200", "run", deadline_at=NOW + 30, log=log) == offer
        assert log.getvalue() == ""
    else:
        with pytest.raises(TimeoutError):
            queue.wait_for_price("H200", "run", deadline_at=NOW + 30, log=log)
        assert "above its 3-day low; waiting for a lower price" in log.getvalue()
