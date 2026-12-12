"""Dynamic Spot entry threshold and bid, from Nebius's public price history.

Nobody tunes a price cap by hand: both numbers follow the market.

Entry (when to create a VM). Every queue pass, the run's best live offer is compared with the
25th percentile of the best price the run could have had in each of the last 3 days' hours (the
same per-step cost the queue ranks on, at each hour's historical price). The bar rises
logarithmically from that low to the 90th percentile of the same hourly best over the last 7 days:
steeply at first, then flattening, reaching the top after ``MAX_WAIT_S`` (90 min), when it is
lifted. The climb spans the market's own spread (volatility), so a calm market climbs gently and a
swinging one steeply, and every run is offered anything short of a spike within 90 min. Every pool
is always capped at the 90th percentile of its own hourly price over the last 7 days, so a run
never starts into a spike::

    w = minutes waited, low = P25(best, last 3 days), top = max(low, P90(best, last 7 days))
    start on pool p if  cost(p) <= low + (top - low) * ln(1 + w/15) / ln(1 + 90/15)
                                                              (no bar once w >= 90)
                   and  price(p) <= P90(hourly price of p, last 7 days)

The bar covers ~36% of the climb after 15 min, ~56% after 30 min and ~83% after 60 min.

Replayed on the week to 2026-12-08 21:30Z (a run arriving every 15 min, H100/H200/B200/RTX Pro
6000 in every priced region, queue passes every 15 min, capacity not limiting): median wait
0.25 h, p90 1.5 h, none over 2 h; on the last two days, when prices sat at their weekly highs and
the previous linear 4 h bar left runs waiting a median 3.75 h, median 1.5 h (mean 1.0 h). Average
entry cost was the same as the 4 h bar's in both windows (1.23x and ~1.67x the 3-day low): waiting
longer bought no cheaper GPUs, so the wait was cut (user target: median wait ~1 h, logarithmic
rise; 2026-12-08). Logarithmic variants lifted at 2-4 h, and linear ones at 1.5-4 h, all had the
same entry cost and only longer waits.

The curve's shape barely matters for cost; when the market sits above its 7-day P90, only the
lift time does. In a 30-day backtest (5-minute queue passes, tuned on the first half, scored on
the second, 2-20 runs/hour, short 0.3-2 GPU-hour and 3-20 GPU-hour runs, 8 or 24 VMs per region)
exponential 2**h, quadratic and linear growth all sat on one cost-versus-wait line.

Bid (the Nebius pricing-policy max price a VM runs under). You pay the live Spot price, never the
bid; the bid only decides when Nebius stops the VM and, when capacity is tight, who is served
first. A stopped Spot run requeues and resumes from its last checkpoint, so the bid sits just
above the pool's recent high::

    bid = max(1.02 * highest hourly price of that pool in the last 7 days,
              1.20 * live price)

The second term keeps a VM that starts near its pool's weekly high from being stopped at once:
Nebius moves prices every 15 minutes, so the bid stays at least 20% over the price the VM started
at. (The backtest used 1.40: a 38%+ rise within an hour of a start happened only 5% of the time.
1.20 bids less at the cost of more price stops for runs that start near the weekly high.)

The bid is rounded up to $0.06 so VMs share a bounded set of immutable pricing policies.

The constants were chosen by backtesting 30 days of Nebius prices with simulated concurrent
queues (2-6 runs/hour, 8-24 VM slots per region): against the fixed per-class cap this cost
about 6-14% less per unit of work and every run got a GPU. Lifting the bar at 2 h or 4 h made no
difference at 4 accounts' capacity (32 VMs per region: average wait 0.7 h, none over 4 h). A 2% bid margin stopped about one run in 80-140 for price
(a new 7-day high) at the same cost as a 50% margin.

Customer rate (what Flash charges per GPU-hour), recomputed every 3 days::

    rate_c = 1.70 * median over the previous 3 days of the hourly cheapest-region price of class c

The rate changes only at 3-day boundaries (UTC, aligned to the epoch) and is recorded on each run
at submission (``submitted_spot_rates``), so an accepted run is never repriced. 1.70 is the
smallest markup that, in the 30-day backtest, kept Flash from losing money overall, on any GPU
class, or on more than 10% of days, at 2, 4 and 6 runs/hour alike; it has to cover the 3-day lag
(a price spike mid-period is only priced in at the next update). Without enough history the class
falls back to its catalog rate (``pricing.SpotGpu.hourly_usd``).

Short jobs skip the entry bar: a run whose quoted expected cost is under ``NO_WAIT_BELOW_USD``
($1.00) takes the cheapest fitting live offer under its pool cap at once (it is charged its quoted
rate either way), unless it sets ``[gpu] wait_for_low_price = true``.

Missing history never blocks a run: without it the entry check admits any price and the bid falls
back to ``FALLBACK_BID_TARIFF_MULTIPLE`` x the class rate (at least ``BID_LIVE_HEADROOM`` x live).
"""

from __future__ import annotations

import math
import threading
import time
from datetime import UTC, datetime, timedelta
from decimal import ROUND_CEILING, Decimal

SERIES_URL = "https://api.nebius.cloud/billing/v1alpha1/spot-price/list-series"

ENTRY_WINDOW_S = 3 * 86400
ENTRY_QUANTILE = 0.25
# the entry bar climbs logarithmically from the low to this quantile of the hourly best over
# ENTRY_TOP_WINDOW_S, reaching it at MAX_WAIT_S, when it is lifted
ENTRY_TOP_QUANTILE = 0.90
ENTRY_TOP_WINDOW_S = 7 * 86400
MAX_WAIT_S = 90 * 60
# a run quoted under this (its submit-time expected cost, USD) skips the entry bar and takes the
# cheapest fitting live offer at once: waiting could save it a few cents at most, while the wait
# would be most of its turnaround. the pool cap still applies, and the run is still charged its
# quoted rate. ``[gpu] wait_for_low_price = true`` opts a run back into the wait.
NO_WAIT_BELOW_USD = 1.00
# time scale of the logarithmic climb: ln(1 + waited / ENTRY_CURVE_S) / ln(1 + MAX_WAIT_S / ...)
ENTRY_CURVE_S = 15 * 60
# no pool starts above this quantile of its own hourly price over this window
CAP_WINDOW_S = 7 * 86400
CAP_QUANTILE = 0.90
BID_WINDOW_S = 7 * 86400
BID_MULTIPLE = Decimal("1.02")
# the bid is never less than this multiple of the live price at start (no instant preemption)
BID_LIVE_HEADROOM = Decimal("1.20")
BID_STEP_USD = Decimal("0.06")
FALLBACK_BID_TARIFF_MULTIPLE = Decimal("2")

TARIFF_PERIOD_S = 3 * 86400
TARIFF_MARKUP = Decimal("1.70")
TARIFF_STEP_USD = Decimal("0.01")
# fewer hourly points than this in the previous period is not enough to price a class
MIN_TARIFF_POINTS = 24

# history changes hourly; refetch at most this often per process (a failed fetch retries sooner)
CACHE_TTL_S = 900
FAILURE_RETRY_S = 120
# fewer hourly points than this in the entry window is not evidence of a market low
MIN_ENTRY_POINTS = 12

_lock = threading.Lock()
_cache: dict = {"at": 0.0, "ok": False, "series": {}}


def _get_json(params: dict) -> dict:
    """One page of the public price series. Standard library only: the base install (``flash gpus``
    on a laptop) has no httpx, and it must show the same rates the server quotes."""
    import json
    import urllib.parse
    import urllib.request

    url = f"{SERIES_URL}?{urllib.parse.urlencode(params)}"
    request = urllib.request.Request(
        url, headers={"Accept": "application/json", "User-Agent": "flash"}
    )
    # urllib's default "Python-urllib" agent is refused (403); httpx's was not
    with urllib.request.urlopen(request, timeout=15) as response:
        return json.loads(response.read())


def _fetch() -> dict[tuple[str, str], list[tuple[float, float]]]:
    """``(platform, nebius_region) -> [(epoch_s, usd_per_gpu_hour), ...]`` for the bid window."""
    start = (datetime.now(UTC) - timedelta(seconds=BID_WINDOW_S)).replace(
        minute=0, second=0, microsecond=0
    )
    params = {
        "filters.startTime": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "aggregation.granularity": "GRANULARITY_HOUR_1",
        "aggregation.method": "METHOD_AVG_PRICE",
        "pageSize": 100,
    }
    series: dict[tuple[str, str], list[tuple[float, float]]] = {}
    token, seen = "", set()
    for _ in range(20):
        data = _get_json({**params, "pageToken": token})
        for item in data.get("items", []):
            if str(item.get("currency", "")).lower() != "usd":
                continue
            if str(item.get("unitTitle", "")).lower() != "gpu hour":
                continue
            key = (item["computeInstance"]["platform"], item["region"])
            points = series.setdefault(key, [])
            for point in item.get("points", []):
                value = float(point["value"])
                if not (math.isfinite(value) and value > 0):
                    continue
                at = datetime.fromisoformat(point["timestamp"].replace("Z", "+00:00"))
                points.append((at.timestamp(), value))
        token = data.get("nextPageToken", "")
        if not token:
            return series
        if token in seen:
            raise ValueError("repeated spot price series page")
        seen.add(token)
    raise ValueError("too many spot price series pages")


def history() -> dict[tuple[str, str], list[tuple[float, float]]]:
    """Cached hourly price history per ``(platform, nebius_region)``; ``{}`` when unreadable."""
    now = time.time()
    with _lock:
        age = now - _cache["at"]
        if age < (CACHE_TTL_S if _cache["ok"] else FAILURE_RETRY_S):
            return _cache["series"]
    try:
        series = _fetch()
        ok = bool(series)
    except Exception:
        series, ok = {}, False
    with _lock:
        if ok or not _cache["ok"] or now - _cache["at"] > BID_WINDOW_S:
            _cache.update(at=now, ok=ok, series=series)
        else:
            # keep serving the last good history through a brief outage, but retry soon
            _cache["at"] = now - CACHE_TTL_S + FAILURE_RETRY_S
        return _cache["series"]


def _round_up(value: Decimal) -> Decimal:
    return (value / BID_STEP_USD).to_integral_value(rounding=ROUND_CEILING) * BID_STEP_USD


def bid_usd(gpu: str, nebius_region: str, live_usd: float, *, now: float | None = None) -> Decimal:
    """The max price (USD per GPU-hour) a new VM of ``gpu`` in ``nebius_region`` runs under."""
    from flash.providers.nebius.pricing import SPOT_GPUS

    shape = SPOT_GPUS[gpu]
    if shape.keep_running_usd is not None:
        return shape.keep_running_usd  # an explicit fixed cap (paid smoke tests)
    live = Decimal(str(live_usd))
    now = time.time() if now is None else now
    points = history().get((shape.platform_in(nebius_region), nebius_region), [])
    recent = [Decimal(str(value)) for at, value in points if at >= now - BID_WINDOW_S]
    if recent:
        bid = max(BID_MULTIPLE * max(recent), BID_LIVE_HEADROOM * live)
    else:
        bid = max(FALLBACK_BID_TARIFF_MULTIPLE * shape.hourly_usd, BID_LIVE_HEADROOM * live)
    return _round_up(bid)


def entry_range(pools, value, *, now: float | None = None) -> tuple[float, float] | None:
    """``(low, top)`` of the hourly best ``value(gpu, usd)`` across ``pools``.

    ``low`` is the P25 over the last ``ENTRY_WINDOW_S`` (3 days); ``top`` the P90 over the last
    ``ENTRY_TOP_WINDOW_S`` (7 days), never below ``low``. ``pools`` are ``(gpu, nebius_region)``
    pairs the run could take; ``value`` maps a class and a historical $/GPU-hour to the run's
    ranking basis (cost per step, or $/hr). None when there is too little history to call anything
    a low.
    """
    from flash.providers.nebius.pricing import SPOT_GPUS

    now = time.time() if now is None else now
    series = history()
    best: dict[int, float] = {}
    for gpu, region in set(pools):
        shape = SPOT_GPUS.get(gpu)
        if shape is None:
            continue
        for at, usd in series.get((shape.platform_in(region), region), []):
            if at < now - ENTRY_TOP_WINDOW_S:
                continue
            v = value(gpu, usd)
            if v is None or not (math.isfinite(v) and v > 0):
                continue
            hour = int(at // 3600)
            best[hour] = min(v, best.get(hour, math.inf))
    recent = sorted(v for hour, v in best.items() if hour * 3600 >= now - ENTRY_WINDOW_S)
    if len(recent) < MIN_ENTRY_POINTS:
        return None
    low = _quantile(recent, ENTRY_QUANTILE)
    top = _quantile(sorted(best.values()), ENTRY_TOP_QUANTILE)
    return low, max(low, top)


def _quantile(ordered: list[float], q: float) -> float:
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def entry_bar(span: tuple[float, float] | None, waited_s: float) -> float:
    """The most a run that has waited ``waited_s`` accepts, in ``span``'s units (inf = anything).

    ``span`` is ``entry_range``'s ``(low, top)``: the bar climbs logarithmically from low to top
    over ``MAX_WAIT_S`` (fast at first, on the time scale ``ENTRY_CURVE_S``) and is lifted there.
    """
    if span is None:
        return math.inf
    low, top = span
    waited_s = max(0.0, waited_s)
    if waited_s >= MAX_WAIT_S:
        return math.inf
    climb = math.log1p(waited_s / ENTRY_CURVE_S) / math.log1p(MAX_WAIT_S / ENTRY_CURVE_S)
    return low + (top - low) * climb


def pool_cap(gpu: str, nebius_region: str, *, now: float | None = None) -> float | None:
    """The entry cap (USD per GPU-hour) of a pool: P90 of its hourly price over 7 days, or None.

    A run never starts on a pool priced above it, even after the wait. In the backtest this cost
    no runs, and versus the 3-day max it saved ~0.7% for ~1.5 h more average wait.
    """
    from flash.providers.nebius.pricing import SPOT_GPUS

    shape = SPOT_GPUS.get(gpu)
    if shape is None:
        return None
    now = time.time() if now is None else now
    points = history().get((shape.platform_in(nebius_region), nebius_region), [])
    recent = sorted(usd for at, usd in points if at >= now - CAP_WINDOW_S)
    if len(recent) < MIN_ENTRY_POINTS:
        return None
    return recent[min(len(recent) - 1, int(CAP_QUANTILE * len(recent)))]


def tariff_usd(gpu: str, *, now: float | None = None) -> Decimal | None:
    """The customer rate (USD per GPU-hour) for ``gpu`` in the current 3-day period, or None.

    ``1.70 x`` the median, over the previous ``TARIFF_PERIOD_S``, of each hour's cheapest price for
    the class across every Nebius region that sells it. Deterministic within a period, so every
    process (control plane, client estimates) quotes the same rate.
    """
    from flash.providers.nebius.pricing import SPOT_GPUS

    shape = SPOT_GPUS.get(gpu)
    if shape is None:
        return None
    now = time.time() if now is None else now
    end = (now // TARIFF_PERIOD_S) * TARIFF_PERIOD_S
    start = end - TARIFF_PERIOD_S
    cheapest: dict[int, float] = {}
    for (platform, region), points in history().items():
        if platform != shape.platform_in(region):
            continue
        for at, usd in points:
            if start <= at < end:
                hour = int(at // 3600)
                cheapest[hour] = min(usd, cheapest.get(hour, math.inf))
    if len(cheapest) < MIN_TARIFF_POINTS:
        return None
    # exact decimal prices: a float average can land a hair over a cent and round up a cent more
    ordered = sorted(Decimal(str(usd)) for usd in cheapest.values())
    mid = len(ordered) // 2
    median = ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2
    rate = TARIFF_MARKUP * median
    return (rate / TARIFF_STEP_USD).to_integral_value(rounding=ROUND_CEILING) * TARIFF_STEP_USD
