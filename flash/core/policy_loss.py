"""Built-in GRPO policy losses: the ``[train] policy_loss`` / ``loss_agg_mode`` surface.

Pure data, no torch: the schema, the job spec and the worker's verl-config renderer all read the
same table, so an accepted name can never render to a verl key the trainer lacks.

Every loss below runs on the pinned verl's v1 trainer and receives ``old_log_prob``. With Flash's
single update per rollout that is the ROLLOUT policy's log-prob whenever verl's bypass mode is on
(dense text models with bf16 kv; see ``_bypass_old_log_prob_overrides``), so each ratio is
pi_train / pi_sampler -- the same semantics as Tinker's ``importance_sampling`` / ``ppo`` /
``cispo`` / ``gspo``. Where bypass is off (fp8 kv, fused-expert MoE, vision), the old log-prob is
recomputed, the ratio starts at 1, and verl's truncated token-level IS weights (cap 2.0) carry the
rollout correction into every loss instead.
"""

from __future__ import annotations

from dataclasses import dataclass

# Flash's historical aggregation (Dr. GRPO): per-sequence token sums over a constant horizon, so
# a response's weight does not shrink with its length.
DEFAULT_LOSS_AGG_MODE = "seq-mean-token-sum-norm"
# verl's ``agg_loss`` modes that stay invariant to data parallelism and micro-batching under Flash's
# token-budgeted dynamic batches. ``token-sum`` is left out: its scale grows with the batch's token
# count, so the same learning rate means a different step size on every batch.
LOSS_AGG_MODES = (
    "seq-mean-token-sum-norm",
    "token-mean",
    "seq-mean-token-mean",
    "seq-mean-token-sum",
)

# ``[train] loss_horizon``: the length every response's token sum is divided by under
# "seq-mean-token-sum-norm". "micro_batch" (default, the pinned verl's behaviour when
# actor.loss_scale_factor is unset) uses the longest response of each update micro-batch, so a
# row's weight depends on which rows share its micro-batch. "max_response" pins it to the run's
# response cap -- Dr. GRPO's constant -- so every row of every step gets the same weight, and
# zero-advantage groups can leave the update without changing anyone else's gradient.
LOSS_HORIZONS = ("micro_batch", "max_response")
DEFAULT_LOSS_HORIZON = "micro_batch"
_HORIZON_AGG_MODE = "seq-mean-token-sum-norm"

DEFAULT_POLICY_LOSS = "ppo"
# Registered by flash/engine/worker/train/rl/child/policy_losses.py in the actor process.
FLASH_IMPORTANCE_SAMPLING = "flash_importance_sampling"


@dataclass(frozen=True)
class PolicyLoss:
    """One accepted ``policy_loss`` value and how it renders onto verl's actor config."""

    # registered name in verl's POLICY_LOSS_REGISTRY (actor.policy_loss.loss_mode).
    verl_loss_mode: str
    # actor.clip_ratio_low / clip_ratio_high; None keeps verl's default (0.2 / 0.2).
    clip_ratio_low: float | None = None
    clip_ratio_high: float | None = None
    # aggregation used when the author sets none; None -> DEFAULT_LOSS_AGG_MODE.
    default_loss_agg_mode: str | None = None
    # the verl loss hard-codes its aggregation and ignores actor.loss_agg_mode.
    fixed_loss_agg_mode: str | None = None


POLICY_LOSSES: dict[str, PolicyLoss] = {
    # PPO-clip with verl's dual clip (clip_ratio_c = 3.0 bounds negative-advantage tokens). The
    # pre-existing behaviour: a run that sets nothing renders exactly the overrides it did before.
    "ppo": PolicyLoss("vanilla"),
    # unclipped importance-weighted policy gradient, -(pi/pi_old) * A, as Tinker's
    # importance_sampling loss. verl has no such mode; Flash registers it.
    "importance_sampling": PolicyLoss(FLASH_IMPORTANCE_SAMPLING),
    # CISPO (MiniMax-M1, arXiv 2506.13585): -sg(clip(ratio)) * A * log pi, so clipped tokens keep
    # their gradient. Lower bound effectively off and upper 0.2, verl's reference recipe.
    "cispo": PolicyLoss("cispo", clip_ratio_low=10.0, clip_ratio_high=0.2),
    # GSPO (arXiv 2507.18071): one length-normalized sequence ratio per response, clipped at the
    # paper's 3e-4 / 4e-4, aggregated per sequence as in the paper.
    "gspo": PolicyLoss(
        "gspo",
        clip_ratio_low=3e-4,
        clip_ratio_high=4e-4,
        default_loss_agg_mode="seq-mean-token-mean",
    ),
    # SAPO (arXiv 2511.20347): a smooth sigmoid gate replaces the hard clip (tau_pos 1.0,
    # tau_neg 1.05). verl always aggregates it seq-mean-token-mean.
    "sapo": PolicyLoss("sapo", fixed_loss_agg_mode="seq-mean-token-mean"),
    # Clip-Cov / KL-Cov (arXiv 2505.22617): exempt, or KL-penalize, the small fraction of tokens
    # with the highest advantage/log-prob covariance, to resist entropy collapse. verl defaults.
    "clip_cov": PolicyLoss("clip_cov"),
    "kl_cov": PolicyLoss("kl_cov"),
}


def _normalized_choice(value: object, allowed, name: str) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        normalized = value.strip().lower()
        if not normalized:
            return None
        if normalized in allowed:
            return normalized
    choices = ", ".join(f'"{item}"' for item in allowed)
    raise ValueError(f"train.{name} must be one of {choices}; got {value!r}")


def normalize_policy_loss(value: object) -> str | None:
    """Canonical policy-loss name, None when unset; ValueError names the accepted values."""
    return _normalized_choice(value, tuple(POLICY_LOSSES), "policy_loss")


def normalize_loss_agg_mode(value: object) -> str | None:
    """Canonical aggregation name, None when unset; ValueError names the accepted values."""
    return _normalized_choice(value, LOSS_AGG_MODES, "loss_agg_mode")


def normalize_loss_horizon(value: object) -> str | None:
    """Canonical loss horizon, None when unset; ValueError names the accepted values."""
    return _normalized_choice(value, LOSS_HORIZONS, "loss_horizon")


def validate_loss_horizon(
    policy_loss: str | None, loss_agg_mode: str | None, loss_horizon: str | None
) -> None:
    """Reject a horizon the effective aggregation would silently ignore."""
    if loss_horizon is None or loss_horizon == DEFAULT_LOSS_HORIZON:
        return
    _, _, effective = resolve_policy_loss(policy_loss, loss_agg_mode)
    if effective != _HORIZON_AGG_MODE:
        raise ValueError(
            f'train.loss_horizon = "{loss_horizon}" only applies to loss_agg_mode '
            f'"{_HORIZON_AGG_MODE}"; this run aggregates "{effective}"'
        )


def validate_policy_loss_pair(policy_loss: str | None, loss_agg_mode: str | None) -> None:
    """Reject an authored aggregation the chosen loss would silently ignore."""
    fixed = POLICY_LOSSES[policy_loss or DEFAULT_POLICY_LOSS].fixed_loss_agg_mode
    if fixed and loss_agg_mode and loss_agg_mode != fixed:
        raise ValueError(
            f'train.policy_loss = "{policy_loss}" always aggregates "{fixed}"; '
            f'remove train.loss_agg_mode or set it to "{fixed}"'
        )


def resolve_policy_loss(
    policy_loss: str | None, loss_agg_mode: str | None
) -> tuple[str, PolicyLoss, str]:
    """(name, table entry, effective aggregation) for a validated authored pair."""
    name = policy_loss or DEFAULT_POLICY_LOSS
    entry = POLICY_LOSSES[name]
    validate_policy_loss_pair(name, loss_agg_mode)
    effective = (
        entry.fixed_loss_agg_mode
        or loss_agg_mode
        or entry.default_loss_agg_mode
        or DEFAULT_LOSS_AGG_MODE
    )
    return name, entry, effective
