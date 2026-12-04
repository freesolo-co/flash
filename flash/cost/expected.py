"""The EXPECTED (typical) training charge, shown beside the quote's cap.

``estimate_cost`` prices ``total_usd`` as the CAP and stamps this module's figure beside it as
``expected_usd``. Split from ``analytical`` to keep that module under the file-size limit.
"""

from __future__ import annotations

from flash.cost.analytical import (
    GRPO_CARD_STEP_SCALE,
    MOE_STEP_OVERHEAD_S,
    STEP_FLOOR_BASE_SECONDS,
    STEP_FLOOR_CARD_OFFSET_SECONDS,
    _is_moe,
    compile_seconds,
    first_update_seconds,
    method_card_speedup,
    required_save_overhead_seconds,
    sft_image_seconds,
    sft_seconds_for_tokens,
    sharded_step_seconds,
)
from flash.cost.types import RunConfig

# `total_usd` is the quote's CAP: the amount the affordability precheck authorizes against a
# balance, and the bound the legacy quote-share and custom-session pricing scale. It deliberately
# prices the worst case -- every grpo completion running to max_completion_tokens, a pessimistic
# first update -- and is left exactly as it was. The EXPECTED charge reuses the same model with
# those two pessimisms replaced by measured values. It is display-only: nothing authorizes, holds
# or bills on it, and it is clamped to the cap so it can never read above the authorized amount.
#
# Fitted to the metered window (first optimizer update -> trainer exit) of the 2026-12-03 perf A/B
# (branch ab/perf-experiments-20261203, docs/perf-ab-20261203; baseline arms only): Qwen3.5-4B/9B,
# Qwen3.8-27B and Qwen3.6-35B-A3B on 1x H100/H200/B200/L40S. See docs/billing-calibration.md, "Expected charge vs cap".
#
# sft one-time work inside the meter: the measured `first_update` phase minus one steady step was
# 76-94 s across 4B, 9B and 35B-A3B on H100, H200 and L40S, with no model-size trend. the cap's
# 250 s + 5 s/B (295 s for a 9B) over-charges a 40-step 9B run by ~200 s, ~60% of its bill. it
# also covers the moe compile, which the measured 35B-A3B first update (88-102 s) did not show.
SFT_EXPECTED_FIRST_UPDATE_S = 85.0
# sft recurring per-step work the flops term does not see (optimizer step, logging, dataloader,
# micro-batch launch). 9B/4B steps ran 1.2-1.6 s above the flops term; tiny-token 60-step runs ran
# ~3 s/step. kept at 1 s because an 800-step 9B production run billed ~2 s/step in total, which
# bounds it from above; the expected figure is clamped to the cap for long runs either way.
SFT_EXPECTED_STEP_FLOOR_SECONDS = 1.0
# moe sft compute is priced on total params at MFU_SFT_TRAIN_MOE for the cap. the measured
# 35B-A3B H200 steady step (7.7 s at ~23k tokens/step) ran 0.43x that term. UNVERIFIED beyond that
# one configuration (~800-token rows); refit on longer-context moe runs.
SFT_MOE_EXPECTED_COMPUTE_SCALE = 0.45
# grpo: the realized share of the step's generated-token work (rollout decode, old/ref log-prob,
# policy update, and the per-completion floor, which tracks completion length too). the cap prices
# every completion at max_completion_tokens; most stop earlier. fitted on 4B/9B/27B at a 384-token
# cap (512 completions, H100/B200): with 0.62, expected landed at 0.86-1.16x of each baseline arm.
# it is a fitted fraction, NOT a measured mean completion length -- the control plane cannot run
# the environment to sample one -- so a task whose answers are far shorter than the cap still
# quotes high (a short-answer 9B run measured 64 s/step against 388 s capped, ~0.17).
GRPO_EXPECTED_COMPLETION_FRACTION = 0.62


def _expected_rollout_step_seconds(
    config: RunConfig, gpu: str, gpu_count: int, provider: str = ""
) -> float:
    """Typical wall seconds of one grpo step: the capped step with its token work scaled down.

    Only the parts of a step that do not grow with generated tokens -- the per-step base floor with
    its card offset, and the moe dispatch overhead -- are kept whole. Never above the capped step.
    """
    capped = sharded_step_seconds(config, gpu, gpu_count, provider)
    fixed = max(0.0, STEP_FLOOR_BASE_SECONDS + STEP_FLOOR_CARD_OFFSET_SECONDS.get(gpu, 0.0))
    fixed *= GRPO_CARD_STEP_SCALE.get(gpu, 1.0)
    if _is_moe(config.model_id):
        fixed += MOE_STEP_OVERHEAD_S
    fixed = min(fixed, capped)
    return fixed + GRPO_EXPECTED_COMPLETION_FRACTION * (capped - fixed)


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
            first_update_seconds(config)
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
    return (
        SFT_EXPECTED_FIRST_UPDATE_S
        + compute
        + image_s
        + SFT_EXPECTED_STEP_FLOOR_SECONDS * max(0, config.steps)
        + required_save_s
    )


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
