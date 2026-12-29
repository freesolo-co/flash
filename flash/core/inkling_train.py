"""Native rollout limits shared by public and worker specifications."""

from flash.core.spec import DEFAULT_CREDIT_ASSIGNMENT, TrainSpec


def grpo_train(train: TrainSpec) -> TrainSpec:
    from dataclasses import replace
    from math import isfinite

    from flash.core.inkling import INKLING_MAX_CONTEXT
    from flash.core.policy_loss import DEFAULT_LOSS_AGG_MODE, DEFAULT_POLICY_LOSS

    if train.prompts_per_step not in (None, 1) or train.batch_size is not None:
        raise ValueError("Inkling GRPO requires train.prompts_per_step = 1")
    if train.group_size is not None and not 2 <= train.group_size <= 8:
        raise ValueError("Inkling GRPO requires train.group_size between 2 and 8")
    if train.temperature is not None and (
        not isfinite(train.temperature) or train.temperature <= 0
    ):
        raise ValueError("Inkling GRPO requires positive train.temperature")
    if (
        train.rollout_mode not in (None, "sync")
        or train.kl_penalty_coef
        or train.policy_loss not in (None, DEFAULT_POLICY_LOSS)
        or train.loss_agg_mode not in (None, DEFAULT_LOSS_AGG_MODE)
        or train.credit_assignment != DEFAULT_CREDIT_ASSIGNMENT
        or train.structured_outputs
        or train.stop_sequences
    ):
        raise ValueError(
            "Inkling GRPO supports synchronous single-turn PPO only, without KL, stop sequences or structured outputs"
        )
    length = train.max_context_tokens or INKLING_MAX_CONTEXT
    completion = (
        train.max_completion_tokens
        if train.max_completion_tokens is not None
        else min(length // 2, 512)
    )
    if not 0 < completion < length:
        raise ValueError("Inkling GRPO train.max_completion_tokens must leave room for the prompt")
    return replace(
        train,
        prompts_per_step=1,
        group_size=train.group_size or 4,
        max_context_tokens=length,
        max_completion_tokens=completion,
        rollout_mode="sync",
    )
