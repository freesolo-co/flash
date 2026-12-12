"""Rank a fitting candidate set into one allocation, and describe the choice for run logs."""

from __future__ import annotations

from dataclasses import replace

from flash.providers.core.base import Allocation


def _cheapest_allocation(
    candidates,
    *,
    need: float,
    cost_per_step,
    provider_rank: dict[str, int],
    preferred_width: int | None = None,
) -> Allocation:
    """The cheapest-JOB shape from a non-empty fitting set, plus the full ranking behind it.

    Spot candidates rank by their job cost at each class's own fixed rate (rate x cards x step
    time), then class priority, before any cost key (see below).

    Cheapest job, not cheapest rental: rank on the dollars one step costs on each candidate (rate x
    how long that hardware takes), so a faster card wins whenever it finishes enough sooner to pay
    for itself. An authored provider preference ranks ahead of every cost key; unnamed providers
    share the final rank, so they remain eligible and retain their relative cost order. Within one
    provider rank, ties prefer fewer cards (less inter-card overhead), then combined VRAM, then class
    name. Sorting is stable, so provider and provider-local order apply only when every explicit key
    matches. A run the cost model cannot price (``cost_per_step`` is ``None``) falls back to total
    $/hr.

    ``preferred_width`` (an auto-sized Lambda run) ranks Lambda shapes wider than it after every
    shape within it, so a wider rental is chosen only when no narrower one is rentable now.
    """
    from flash.providers.nebius.pricing import priority as spot_priority
    from flash.providers.nebius.pricing import shape_price as spot_shape_price

    primary = cost_per_step if cost_per_step is not None else (lambda c: c.total_hourly_usd)
    unnamed_rank = len(provider_rank)

    def spot_job_cost(c):
        # Spot candidates all carry the quote rate, so re-price each at its own class's fixed rate:
        # otherwise ranking on step cost would just pick the fastest class.
        if c.provider != "spot":
            return 0
        own = float(spot_shape_price(c.gpu, 1))
        return primary(replace(c, hourly_usd=own))

    ranked = sorted(
        candidates,
        key=lambda c: (
            provider_rank.get(c.provider, unnamed_rank),
            preferred_width is not None
            and c.provider == "lambda"
            and c.gpu_count > preferred_width,
            # Spot: cheapest job first (fixed class rate x cards x step time), then class priority.
            # Ranking class ahead of cost chose 8x H100 ($16/hr, never under its cap) over a fitting
            # 1x H200 ($2.50/hr) that was rentable now; ranking on $/hr alone chose a cheap-hour
            # but slow card that costs more for the whole run.
            spot_job_cost(c),
            spot_priority(c.gpu) if c.provider == "spot" else 0,
            primary(c),
            c.total_hourly_usd,
            c.gpu_count,
            c.total_vram_gb,
            c.gpu,
        ),
    )
    # Spot prioritizes GPU class, then current price; fixed entry rates price estimates.
    from flash.providers.nebius.pricing import quote_rate as spot_quote_rate

    # Spot quotes the costliest class the run may take; billing scales to the class rented.
    ranked = [
        replace(c, hourly_usd=spot_quote_rate()) if c.provider == "spot" else c for c in ranked
    ]
    best = ranked[0]
    return Allocation(
        provider=best.provider,
        gpu=best.gpu,
        hourly_usd=best.hourly_usd,
        min_vram_gb=need,
        candidates=tuple(ranked),
        gpu_count=best.gpu_count,
    )


def single_card_when_one_fits(candidates: list) -> list:
    """An auto-sized custom session's candidates: only one-card shapes whenever any one card fits.

    Layer-sharding a custom session is for models no single card holds, not a few cents an hour
    (2x L4 lists ~1% under 1x L40S). This also keeps ``allocate`` on the one-card class that
    ``provisional_gpu`` previews for an auto-sized custom run.
    """
    single = [c for c in candidates if c.gpu_count == 1]
    return single or candidates


def _class_hourly_usd(c) -> float:
    """What ``c`` bills per hour: a Spot candidate at its own class's rate, not the quote cap.

    ``_cheapest_allocation`` stamps every Spot candidate with ``quote_rate()`` (the costliest
    class), because a queued run may take any interchangeable class and quotes are an upper bound.
    That cap is the wrong number to print next to a class name: it read "H200 at $8.38/hr;
    next-best: H100 $8.38/hr" (the B200 rate on both) for a run that then billed $3.54/hr.
    """
    listed = c.gpu_count * c.hourly_usd
    if c.provider != "spot":
        return listed
    from flash.providers.nebius.pricing import shape_price

    try:
        return float(shape_price(c.gpu, c.gpu_count))
    except (KeyError, ValueError):
        return listed


def allocation_summary(a: Allocation) -> str:
    shape = f"{a.gpu_count}x {a.gpu}" if a.gpu_count > 1 else a.gpu
    total = _class_hourly_usd(a)
    head = f"allocated {shape} on {a.provider} at ${total:.2f}/hr (need >= {a.min_vram_gb} GB VRAM)"
    quoted = a.gpu_count * a.hourly_usd
    if a.provider == "spot" and quoted > total + 0.005:
        head += f" (quoted at up to ${quoted:.2f}/hr: the queue may rent any class that fits)"
    if len(a.candidates) > 1:
        nxt = a.candidates[1]
        nxt_shape = f"{nxt.gpu_count}x {nxt.gpu}" if nxt.gpu_count > 1 else nxt.gpu
        head += f"; next-best: {nxt_shape}@{nxt.provider} ${_class_hourly_usd(nxt):.2f}/hr"
    return head
