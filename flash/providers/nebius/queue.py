"""Recheck slot and price immediately before creating a VM; never spend while waiting."""

import contextlib
import time

from flash.providers.core.base import CapacityLookupError, SpotCapacityExhaustedError
from flash.providers.nebius import offer_failures, queue_board
from flash.providers.nebius.capacity import slot_available
from flash.providers.nebius.client import NebiusApiError
from flash.providers.nebius.prices import affordable_offers


def _raise_if_cancelled(run_id):
    from flash.runner.lifecycle.status import get_status
    from flash.runner.supervise.errors import _RunCancelled

    if get_status(run_id).state == "cancelled":
        queue_board.leave(run_id, allocated=False)
        raise _RunCancelled(f"run {run_id} was cancelled")


def set_account_error(run_id, text):
    """Set (``text``) or clear (``None``) a run's account-refusal ``error``; diagnostic only.

    Only an account-refusal error is ever replaced or cleared, and never on a terminal run.
    """
    from flash.runner.lifecycle import reporting, state
    from flash.runner.lifecycle.status import get_status

    with contextlib.suppress(Exception):
        with state._status_guard(run_id):
            status = get_status(run_id)
            current = status.error
            if status.state in state.TERMINAL_STATES or current == text:
                return
            if current and not queue_board.is_account_refusal(current):
                return
            status.error = text
            state._save_status_unlocked(status)
        reporting._report_status(status)


def _account_error(run_id):
    from flash.runner.lifecycle.status import get_status

    with contextlib.suppress(Exception):
        error = get_status(run_id).error
        if queue_board.is_account_refusal(error):
            return error
    return None


def _queue_reason(
    lookup_failed, slots_full, view, account_error=None, *, cycling=None, market_wait=None
):
    """Why the run is still waiting, as ``(reason, detail)``; quota evidence wins over price.

    An account or billing refusal wins over everything: no create can succeed until it is fixed.
    """
    if account_error:
        return queue_board.REASON_ACCOUNT, account_error
    if cycling is not None:
        left_h = max(0.0, offer_failures.NO_CAPACITY_TIMEOUT_S - (time.time() - cycling.since))
        return queue_board.REASON_CYCLING, (
            "every affordable Nebius GPU and region failed this run twice; trying them all again "
            f"in {max(1, round(cycling.retry_in_s / 60))} min (gives up after "
            f"{left_h / 3600:.1f} more hours without capacity)"
        )
    if slots_full:
        return queue_board.REASON_QUOTA, (
            "every Nebius region with a listed Spot price has all its preemptible VM slots in use"
        )
    if view is not None and view.quota_refused_at is not None:
        minutes = max(0, int((view.at - view.quota_refused_at) // 60))
        return (
            queue_board.REASON_QUOTA,
            f"Nebius refused a Flash create for GPU quota {minutes} min ago",
        )
    if view is not None and view.stockout_at is not None:
        minutes = max(0, int((view.at - view.stockout_at) // 60))
        return (
            queue_board.REASON_STOCK,
            (
                f"Nebius had no Spot GPUs of this type in stock for a Flash create {minutes} min "
                "ago (not a quota limit); retrying as stock frees up"
            ),
        )
    if lookup_failed:
        return queue_board.REASON_LOOKUP, "Nebius prices or quota could not be read; retrying"
    if market_wait:
        return queue_board.REASON_PRICE, market_wait
    return (
        queue_board.REASON_PRICE,
        "no Nebius Spot price is listed for these GPUs (or none is at or below a fixed test cap)",
    )


def skips_price_wait(run_id, wait_for_low_price=False):
    """True when ``run_id`` takes the cheapest fitting offer at once instead of waiting for a low.

    A run quoted under ``market.NO_WAIT_BELOW_USD`` skips the entry bar (not the pool cap) unless it
    opted back in with ``[gpu] wait_for_low_price``. The quote is the run's submit-time expected
    cost, else its estimate (the cap, never below the expected cost). An unreadable or missing quote
    waits, as before.
    """
    from flash.providers.nebius import market
    from flash.runner.lifecycle.status import get_status

    if wait_for_low_price:
        return False
    try:
        status = get_status(run_id)
    except Exception:
        return False
    quote = getattr(status, "expected_cost_usd", None)
    if quote is None:
        quote = getattr(status, "estimated_cost_usd", None)
    if isinstance(quote, bool) or not isinstance(quote, (int, float)):
        return False
    return 0 <= quote < market.NO_WAIT_BELOW_USD


def _entry_check(offers, gpus, gpu_count, cost_of, waited_s, *, wait=True):
    """``(offers at or below the market entry bar, why the rest wait)``; see ``market``.

    ``wait=False`` (a cheap run, ``skips_price_wait``) keeps only the pool cap: every capped offer.

    The bar climbs logarithmically from the 3-day P25 of the run's best hourly cost to its 7-day P90
    (``market.entry_bar``) and is lifted after ``market.MAX_WAIT_S``; every pool is also capped at
    the P90 of its own price over 7 days. Costs are
    per step when ``cost_of`` prices every fitting class (live and historical prices alike), else
    $/GPU-hour. Any failure here admits every offer: the market check may only save money.
    """
    from flash.providers.nebius import market
    from flash.providers.nebius.config import regions
    from flash.providers.nebius.prices import Offer
    from flash.providers.nebius.pricing import SPOT_GPUS

    try:
        if not offers or any(SPOT_GPUS[o.gpu].keep_running_usd is not None for o in offers):
            return offers, None  # a fixed test cap already decides admission
        sites = regions()
        factor = dict.fromkeys(gpus, 1.0)
        if cost_of is not None:
            per_dollar = {}
            for gpu in gpus:
                with contextlib.suppress(Exception):
                    per_dollar[gpu] = cost_of(Offer(gpu, gpu_count, 1.0, offers[0].region))
            if all(isinstance(v, (int, float)) and v > 0 for v in per_dollar.values()) and len(
                per_dollar
            ) == len(gpus):
                factor = per_dollar  # cost per step is the live price x this class's step time

        def value(gpu, usd):
            return float(usd) * factor[gpu] if gpu in factor else None

        def region_of(o):
            return sites[o.region].nebius_region if o.region in sites else None

        def under_cap(o):
            high = market.pool_cap(o.gpu, region_of(o)) if region_of(o) else None
            return high is None or o.hourly_usd <= high * (1 + 1e-9)

        capped = [o for o in offers if under_cap(o)]
        if not capped:
            best = min(offers, key=lambda o: value(o.gpu, o.hourly_usd))
            return [], (
                f"every live Spot price is above its pool's usual high (7-day P90; best ${best.hourly_usd:.2f}"
                f"/GPU-hour, {best.gpu}); waiting for prices to come back down"
            )
        offers = capped
        if not wait:
            return offers, None
        pools = {(o.gpu, region_of(o)) for o in offers if region_of(o)}
        span = market.entry_range(pools, value)
        bar = market.entry_bar(span, waited_s)
        kept = [o for o in offers if value(o.gpu, o.hourly_usd) <= bar * (1 + 1e-9)]
        if kept or span is None:
            return kept or offers, None
        low = span[0]
        best = min(offers, key=lambda o: value(o.gpu, o.hourly_usd))
        above = value(best.gpu, best.hourly_usd) / low - 1
        left_min = max(1, round((market.MAX_WAIT_S - waited_s) / 60))
        return [], (
            f"best live Spot price (${best.hourly_usd:.2f}/GPU-hour, {best.gpu}) is "
            f"{above:.0%} above its 3-day low; waiting for a lower price, at most {left_min} "
            "more min"
        )
    except Exception:
        return offers, None


def _offer_key(offer, cost_of):
    """Rank an offer on estimated dollars per step, falling back to its live $/hr.

    The step count does not depend on the class, so dollars per step orders offers exactly as total
    job cost would. An offer the cost model cannot price ranks on $/hr after every priced one, so
    the two bases are never compared.
    """
    from flash.providers.nebius.pricing import priority

    cost = None
    if cost_of is not None:
        with contextlib.suppress(Exception):
            cost = cost_of(offer)
    if cost is None or not cost > 0:
        return (1, offer.hourly_usd, priority(offer.gpu), offer.region)
    return (0, cost, priority(offer.gpu), offer.region)


def _account_rank(region):
    """The position of the account that owns site ``region`` (config order; unknown sites last)."""
    from flash.providers.nebius.config import accounts, regions

    try:
        order = list(accounts())
        site = regions().get(region)
    except Exception:
        return 0
    if site is not None and site.account in order:
        return order.index(site.account)
    return len(order)


def best_offer(offers, cost_of=None):
    """The offer to create next: the cheapest class for the job, then the first account, then cost.

    Classes rank on their best estimated job cost. Within a class every account is tried in config
    order before the next class (H100 on account 1, H100 on account 2, then H200 on account 1, ...),
    and within an account the cheapest region wins. A pair that refused this run for quota is
    already ruled out (``offer_failures``), so the next call moves on to the following account.
    """
    keys = {id(offer): _offer_key(offer, cost_of) for offer in offers}
    class_best = {}
    for offer in offers:
        key = keys[id(offer)]
        if offer.gpu not in class_best or key < class_best[offer.gpu]:
            class_best[offer.gpu] = key
    return min(
        offers,
        key=lambda offer: (class_best[offer.gpu], _account_rank(offer.region), keys[id(offer)]),
    )


def wait_for_price(
    gpu,
    run_id,
    *,
    gpu_count=1,
    deadline_at,
    log=None,
    cost_of=None,
    wait_for_low_price=False,
):
    """Wait for a fitting class near its recent low in a region with a free slot; never spend meanwhile.

    The entry bar follows the market and rises with the wait (``market``): no run waits for price
    longer than ``market.MAX_WAIT_S`` once a fitting offer with a free slot is listed. A run quoted
    under ``market.NO_WAIT_BELOW_USD`` skips the bar (``skips_price_wait``) unless
    ``wait_for_low_price``; the per-pool cap applies to every run.

    ``gpu`` is one class or a tuple of interchangeable classes (``pricing.interchangeable``). The
    run takes whichever comes up first; when several qualify at once, the class with the lowest
    estimated job cost (``cost_of(offer)``: dollars per step at the live price) wins, and within it
    the first account in config order (``best_offer``). Without ``cost_of``, or for an offer it
    cannot price, the live $/hr is used instead.
    While it waits, status and log say why, where the run stands among Flash's queued Spot runs,
    and a rough ETA when recent allocations support one.
    """
    from flash._internal.background import parked

    gpus = (gpu,) if isinstance(gpu, str) else tuple(gpu)

    # Waiting for a GPU can take hours and does no supervision work, so it must not hold one of the
    # training lane's active slots: runs admitted beyond the lane's bound would otherwise never be
    # dispatched into this queue at all (no position, no log line) until a run ahead finished.
    with parked():
        return _wait_for_price(
            gpus, run_id, gpu_count, deadline_at, log, cost_of, wait_for_low_price
        )


def _queued_since(run_id: str) -> float:
    """When ``run_id`` joined the Spot queue: the price wait counts from here.

    The queue board is on disk and keeps a run's entry time while it waits, so a control-plane
    restart (every deploy) resumes the wait instead of starting the wait over. A run that got a VM
    leaves the board, so after a preemption its wait starts fresh. Unknown: now.
    """
    now = time.time()
    try:
        view = queue_board.view(run_id)
        entered = float(view.entered_at) if view is not None else now
    except Exception:
        return now
    return entered if 0 < entered <= now else now


def _wait_for_price(gpus, run_id, gpu_count, deadline_at, log, cost_of, wait_for_low_price=False):
    from flash.runner.lifecycle.startup import record_startup_stage
    from flash.runner.lifecycle.status import _update
    from flash.runner.supervise.errors import _RunCancelled

    started = _queued_since(run_id)
    # a cheap run takes the cheapest fitting live offer under its pool cap at once
    waits = not skips_price_wait(run_id, wait_for_low_price)

    while time.time() < deadline_at:
        _raise_if_cancelled(run_id)
        lookup_failed = slots_full = False
        cycling = market_wait = None
        try:
            offers = [
                offer
                for offer in affordable_offers(deadline_at=deadline_at)
                if offer.gpu in gpus and offer.count == gpu_count
            ]
            # A pair that failed this run twice (preempted, never booted, refused) is skipped this
            # round. With every affordable pair skipped, the run pauses, then starts a new round;
            # only after NO_CAPACITY_TIMEOUT_S out of pairs does it give up.
            ruled_out = offer_failures.ruled_out(run_id)
            if offers and all((offer.region, offer.gpu) in ruled_out for offer in offers):
                try:
                    cycling = offer_failures.out_of_pairs(run_id)
                except Exception:
                    cycling = offer_failures.OutOfPairs("wait", time.time(), 60.0)
                if cycling.action == "give_up":
                    queue_board.leave(run_id, allocated=False)
                    tried = ", ".join(
                        f"{gpu} in {region}"
                        for region, gpu in sorted(ruled_out, key=lambda p: p[::-1])
                    )
                    hours = offer_failures.NO_CAPACITY_TIMEOUT_S / 3600
                    raise SpotCapacityExhaustedError(
                        f"No Spot capacity: every affordable GPU and region kept failing this run "
                        f"for {hours:g} hours ({tried}); giving up"
                    )
                if cycling.action == "retry":
                    ruled_out = frozenset()
                    cycling = None
                    if log is not None:
                        print(
                            "Spot: every affordable GPU and region failed twice; "
                            "trying them all again",
                            file=log,
                            flush=True,
                        )
            offers = [offer for offer in offers if (offer.region, offer.gpu) not in ruled_out]
            # one slot check per region, only for regions that have a fitting offer.
            open_regions = {
                region
                for region in {offer.region for offer in offers}
                if slot_available(region, deadline_at=deadline_at)
            }
            slots_full = bool(offers) and not open_regions
            offers = [offer for offer in offers if offer.region in open_regions]
            # wait (at most market.MAX_WAIT_S) for a price near the recent low; a cheap run
            # skips the bar, never the pool cap.
            offers, market_wait = _entry_check(
                offers, gpus, gpu_count, cost_of, time.time() - started, wait=waits
            )
            if offers:
                # a cancel landing during the lookups must win: never hand back an offer to create.
                _raise_if_cancelled(run_id)
                if _update(run_id, "provisioning") is False:
                    queue_board.leave(run_id, allocated=False)
                    raise _RunCancelled(f"run {run_id} went terminal while queued")
                # the cheapest job, whatever the class: live price x estimated step time (a B200 that
                # is 4x faster at 2x the price wins); within a class, accounts in config order.
                return best_offer(offers, cost_of)
        except (CapacityLookupError, NebiusApiError, TimeoutError):
            lookup_failed = True
        view = queue_board.join(run_id, gpus)
        reason, detail = _queue_reason(
            lookup_failed,
            slots_full,
            view,
            _account_error(run_id),
            cycling=cycling,
            market_wait=market_wait,
        )
        _update(run_id, "queued")
        record_startup_stage(
            run_id,
            "waiting_for_gpu",
            extra=queue_board.status_extra(view, reason),
            queue=None if view is None else view.public(reason, detail),
        )
        print(queue_board.queue_line(view, gpus, reason, detail), file=log, flush=True)
        until = min(time.time() + 60, deadline_at)
        while time.time() < until:
            _raise_if_cancelled(run_id)
            time.sleep(max(0, min(1, until - time.time())))
    queue_board.leave(run_id, allocated=False)
    raise TimeoutError("Spot queue reached run deadline")
