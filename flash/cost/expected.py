"""The EXPECTED (typical) training charge, shown beside the quote's cap.

``estimate_cost`` prices ``total_usd`` as the CAP and stamps this module's figure beside it as
``expected_usd``. Split from ``analytical`` to keep that module under the file-size limit.
"""

from __future__ import annotations

from flash.cost.analytical import (
    GRPO_CARD_STEP_SCALE,
    MOE_STEP_OVERHEAD_S,
    STEP_FLOOR_SHARDED_FRACTION,
    _is_moe,
    compile_seconds,
    method_card_speedup,
    required_save_overhead_seconds,
    sft_image_seconds,
    sft_seconds_for_tokens,
    sharded_step_seconds,
    step_floor_seconds,
)
from flash.cost.facts import active_params_b, total_params_b
from flash.cost.types import RunConfig
from flash.engine.plan.recipe import RECIPE

# `total_usd` is the quote's CAP: what the affordability precheck authorizes, priced at the worst
# case (every grpo completion at max_completion_tokens, a pessimistic first update) and unchanged.
# The EXPECTED charge is the same model with those pessimisms replaced by measured values. It is
# display-only (nothing authorizes, holds or bills on it) and clamped to the cap.
#
# Fitted to metered windows (first optimizer update -> trainer exit) of the shipped training code:
# 2026-12-04 dev-plane runs plus the 2026-12-03 perf A/B arms. Data, fits and per-run ratios:
# docs/billing-calibration.md, "Expected charge vs cap" and "Expected charge refit 2026-12-04".

# sft one-time work inside the meter: measured first update 60-101 s, no size or provider trend.
SFT_EXPECTED_FIRST_UPDATE_S = 72.0
# sft per-step work the flops term does not see (optimizer step, logging, micro-batch launch). the
# flops term is held at 1.0 (3,400 production runs support it), so 27B sft reads ~0.8-0.9.
SFT_EXPECTED_STEP_FLOOR_SECONDS = 0.49
# moe sft realizes ~0.5 of the cap's total-param compute term (35B-A3B H200: 0.50 at ~23k tokens per
# step, where the token budget stays at 1, and 0.53 at ~2k tokens per step with it at 4).
SFT_MOE_EXPECTED_COMPUTE_SCALE = 0.52
# ...but a sparse MoE sft step has a per-row floor the token term does not see: with checkpointing on
# and no packing every micro-batch is a full fused-expert forward and backward whatever its length,
# and only the first micro-batch of 4 rows overlaps the token term. 35B-A3B H200, expected/metered:
# 32-row steps on 38-token rows (prod 2026-12-04) 0.41 -> 0.95; 8-row steps 1.01; ~23k-token steps 1.03.
SFT_MOE_EXPECTED_STEP_S_PER_ROW = 0.24
# grpo step = base + per active B + per completion + a share of the capped step's token work
# (decode + update, the cap's per-completion floor excluded). reusing rollout log-probs removed
# most of that floor, so one fraction of the capped step could not fit 16-512 completions. the
# share is fitted, not a sampled completion length, so short-answer tasks still read high.
GRPO_EXPECTED_STEP_BASE_S = 2.88
GRPO_EXPECTED_STEP_S_PER_ACTIVE_B = 0.223
GRPO_EXPECTED_STEP_S_PER_COMPLETION = 0.159
GRPO_EXPECTED_COMPLETION_FRACTION = 0.216
# grpo one-time work inside the meter: measured first update 83-179 s, growing with active params.
GRPO_EXPECTED_FIRST_UPDATE_S = 90.0
GRPO_EXPECTED_FIRST_UPDATE_S_PER_ACTIVE_B = 1.5


def _sharded_floor_seconds(
    config: RunConfig, gpu: str, gpu_count: int, provider: str = ""
) -> float:
    """The per-completion floor exactly as ``sharded_step_seconds`` carries it into the cap.

    The cap's step holds the card-scaled floor; only STEP_FLOOR_SHARDED_FRACTION of the unscaled
    floor is divided by the card speedup, the rest stays whole. Subtracting the single-card floor
    instead would remove decode/update work on a multi-card shape.
    """
    n = config.normalized()
    floor = step_floor_seconds(gpu, max(0, int(n.batch_size or 0) * int(n.group_size or 0)))
    unsharded = floor * (1.0 - STEP_FLOOR_SHARDED_FRACTION)
    speedup = method_card_speedup(config, gpu_count, gpu, provider)
    return (floor * GRPO_CARD_STEP_SCALE.get(gpu, 1.0) - unsharded) / speedup + unsharded


def _expected_rollout_step_seconds(
    config: RunConfig, gpu: str, gpu_count: int, provider: str = ""
) -> float:
    """Typical wall seconds of one grpo step. Never above the capped step.

    A base that grows with active params, a small per-completion term, and a share of the capped
    step's generated-token work (its decode and update, without the cap's per-completion floor).
    """
    capped = sharded_step_seconds(config, gpu, gpu_count, provider)
    n = config.normalized()
    completions = max(0, int(n.batch_size or 0) * int(n.group_size or 0))
    token_work = max(0.0, capped - _sharded_floor_seconds(config, gpu, gpu_count, provider))
    active_b = active_params_b(config.model_id, config.model_revision)
    step = (
        GRPO_EXPECTED_STEP_BASE_S
        + GRPO_EXPECTED_STEP_S_PER_ACTIVE_B * active_b
        + GRPO_EXPECTED_STEP_S_PER_COMPLETION * completions
        + GRPO_EXPECTED_COMPLETION_FRACTION * token_work
    )
    if _is_moe(config.model_id):
        step += MOE_STEP_OVERHEAD_S
    return min(step, capped)


def expected_rollout_first_update_seconds(config: RunConfig) -> float:
    """Typical one-time grpo first update; the whole expected figure is clamped to the cap later."""
    active_b = active_params_b(config.model_id, config.model_revision)
    return GRPO_EXPECTED_FIRST_UPDATE_S + GRPO_EXPECTED_FIRST_UPDATE_S_PER_ACTIVE_B * active_b


def expected_train_seconds(
    config: RunConfig, gpu: str, gpu_count: int, provider: str = ""
) -> float:
    """Typical metered training seconds on ``gpu_count`` x ``gpu``, before any wall cap.

    The same work the cap prices, with the worst-case terms replaced by the measured ones above:
    a grpo step at the expected completion share rather than max_completion_tokens, and the sft
    first update at its measured duration. Callers clamp the result to the capped train seconds.
    """
    required_save_s = required_save_overhead_seconds(config)
    if config.has_rollout:
        step = _expected_rollout_step_seconds(config, gpu, gpu_count, provider)
        return (
            expected_rollout_first_update_seconds(config)
            + compile_seconds(config, gpu)
            + config.steps * step
            + required_save_s
        )
    speedup = method_card_speedup(config, gpu_count, gpu, provider)
    image_s = 0.0
    if config.train_tokens is not None:
        compute = sft_seconds_for_tokens(config, gpu, config.train_tokens) / speedup
        image_s = sft_image_seconds(config) / speedup
    else:
        compute = config.steps * sharded_step_seconds(config, gpu, gpu_count, provider)
    if _is_moe(config.model_id):
        compute *= SFT_MOE_EXPECTED_COMPUTE_SCALE
        rows = config.batch_size if config.batch_size is not None else RECIPE.sft.effective_batch
        compute = max(
            compute, SFT_MOE_EXPECTED_STEP_S_PER_ROW * max(0, rows - 4) * max(0, config.steps)
        )
    return (
        SFT_EXPECTED_FIRST_UPDATE_S
        + compute
        + image_s
        + SFT_EXPECTED_STEP_FLOOR_SECONDS * max(0, config.steps)
        + required_save_s
    )


# custom sessions bill measured session time, including the local controller's own work, which no
# quote can know. this assumes a light controller (one forward_backward + optim_step per step);
# measured: fixed 99-177 s growing with params, steps 4-6 s up to 9B, ~9 s 27B, ~12 s 35B-A3B.
CUSTOM_EXPECTED_FIXED_S = 110.0
CUSTOM_EXPECTED_FIXED_S_PER_B = 1.0
CUSTOM_EXPECTED_STEP_S = 5.0
CUSTOM_EXPECTED_STEP_S_PER_B_ABOVE_9B = 0.21


def expected_custom_session_seconds(model_id: str, steps: int, revision: str = "") -> float:
    """Typical custom session seconds for a light per-step controller; callers clamp to the cap."""
    total_b = total_params_b(model_id, revision)
    step = CUSTOM_EXPECTED_STEP_S + CUSTOM_EXPECTED_STEP_S_PER_B_ABOVE_9B * max(0.0, total_b - 9.0)
    if _is_moe(model_id):
        step += MOE_STEP_OVERHEAD_S
    fixed = CUSTOM_EXPECTED_FIXED_S + CUSTOM_EXPECTED_FIXED_S_PER_B * total_b
    return fixed + max(0, int(steps)) * step


def expected_hourly_usd(gpu: str, provider: str, hourly: float, *, allocated: bool) -> float:
    """Per-card $/hr the expected charge uses: the planned class's own rate.

    A Spot quote is priced at the costliest Spot class (``quote_rate``), because a run may take any
    class it fits; settlement bills the class it actually ran on. The expected figure uses the
    planned class's own tariff instead. Every other provider bills the rate the cap already used.
    """
    if provider != "spot" or allocated:
        return hourly
    try:
        from flash.providers.nebius.pricing import hourly_rate

        return min(hourly, hourly_rate(gpu))
    except Exception:
        return hourly
