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
#
# refit 2026-12-04 on this branch's own training code (perf/ship-training-wins on the dev plane,
# 33 live runs across Qwen3.5-0.8B-Base/4B/9B-Base, Qwen3.8-27B and Qwen3.6-35B-A3B on Modal and
# Spot; docs/billing-calibration.md, "Expected charge refit 2026-12-04"): sft first update median
# 72 s (60-101 s, n=10), with no model-size or provider trend.
SFT_EXPECTED_FIRST_UPDATE_S = 72.0
# sft recurring per-step work the flops term does not see (optimizer step, logging, dataloader,
# micro-batch launch). 9B/4B steps ran 1.2-1.6 s above the flops term; tiny-token 60-step runs ran
# ~3 s/step. kept at 1 s because an 800-step 9B production run billed ~2 s/step in total, which
# bounds it from above; the expected figure is clamped to the cap for long runs either way.
# refit 2026-12-04: 0.49 s/step with the flops term held at 1.0. at 1.0 s a 288-step 9B run read
# 1.6-2.0x of metered because the floor alone exceeded the whole run once rows pack per forward.
# a free fit wanted the flops term x1.7, driven by the two 27B runs (dense 0.8B-9B spend only
# 2-23% of a smoke run in that term); it is held at 1.0, which 3,400 production sft runs support,
# so long token-heavy runs are not over-quoted. 27B sft therefore reads ~0.8-0.9 of metered.
SFT_EXPECTED_STEP_FLOOR_SECONDS = 0.49
# moe sft compute is priced on total params at MFU_SFT_TRAIN_MOE for the cap. it depends on row
# packing: with the shipped sft token budget, the A/B 35B-A3B run at ~23k tokens/step realized 0.27
# of that term, a 2026-12-04 dev run at ~2k tokens/step 0.53. 0.38 is their geometric mean, which
# keeps both within ~25% (was 0.45, fitted on one pre-token-budget run).
SFT_MOE_EXPECTED_COMPUTE_SCALE = 0.38
# grpo: the realized share of the step's generated-token work (rollout decode, old/ref log-prob,
# policy update, and the per-completion floor, which tracks completion length too). the cap prices
# every completion at max_completion_tokens; most stop earlier. fitted on 4B/9B/27B at a 384-token
# cap (512 completions, H100/B200): with 0.62, expected landed at 0.86-1.16x of each baseline arm.
# it is a fitted fraction, NOT a measured mean completion length -- the control plane cannot run
# the environment to sample one -- so a task whose answers are far shorter than the cap still
# quotes high (a short-answer 9B run measured 64 s/step against 388 s capped, ~0.17).
#
# refit 2026-12-04 on this branch's code. one fraction of the capped step could not fit: the
# realized share fell with rollout size (0.55-0.71 at 16 completions, 0.27-0.49 at 32, 0.21-0.24 at
# 64) because reusing rollout log-probs as old_log_prob removed most of the per-completion floor
# the cap still prices (0.466 s/completion). measured 9B steady steps were nearly flat in
# completions (H100: 9.9 s at 16, 12.4 s at 64). the expected step is now a per-step base that
# grows with active params, a per-completion term, and a share of the capped step's
# generated-token work (decode + update, the cap's floor excluded). fitted jointly on the eight
# single-attempt dev runs (4B/9B-Base/27B/35B-A3B; H100, RTX Pro 6000, B200, 2x H200; short-answer
# logic env, 16-64 completions) and the 2026-12-03 A/B 512-completion GSM8K runs at this branch's
# shipped flags (rl token budget + log-prob reuse). no A/B arm ran exactly those two, so each
# model's anchor is the geometric midpoint of its bracket: one shipped flag alone (upper) and all
# four rl flags (lower). 9B 1792-2272 s, 4B 1483-1585 s; 27B's bracket (1466-3403 s) is too wide
# to anchor and is only checked. dev runs: median 0.94, mean abs error 12% (leave-one-out 19%);
# anchors 0.82 (9B) and 0.97 (4B); the old 0.62 fraction read 1.38 / 50% on the dev runs.
GRPO_EXPECTED_STEP_BASE_S = 2.88
GRPO_EXPECTED_STEP_S_PER_ACTIVE_B = 0.223
GRPO_EXPECTED_STEP_S_PER_COMPLETION = 0.159
GRPO_EXPECTED_COMPLETION_FRACTION = 0.216
# grpo one-time work inside the meter: measured first update 83-151 s (median 114 s), trending with
# active params; the cap's 60 s + 6 s/B priced a 27B at 227 s against 123-151 s measured.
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
    return (
        SFT_EXPECTED_FIRST_UPDATE_S
        + compute
        + image_s
        + SFT_EXPECTED_STEP_FLOOR_SECONDS * max(0, config.steps)
        + required_save_s
    )


# custom sessions bill measured session time, which also covers the local controller's own work
# and any time the GPU waits on it, so no quote can know it. this typical figure assumes a light
# controller doing one forward_backward + optim_step per train.max_steps. measured 2026-12-04 on
# 10 live sessions (30 DPO steps over 8 sequences, ~2.4k tokens per step): fixed session time
# (setup, reference forward, first-step warm-up, close) 99-177 s growing with total params; steady
# step 4.1-5.7 s for dense models up to 9B (dominated by controller round-trips, not flops), 8.5-9.2 s
# for 27B and 11.3-12.3 s for the 35B-A3B MoE.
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
