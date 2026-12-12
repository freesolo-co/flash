"""Torch-free policy-gradient losses for forward_backward_custom(..., gradients=True).

Every ``*_loss_fn`` returns a ``loss_fn(data, logprobs)`` that yields ``(loss, metrics,
dloss_dlogprobs)``: the contract ``forward_backward_custom`` accepts with ``gradients=True``, so
none of them needs torch. They run on the local controller; the GPU only sees the resulting
per-token weights (``-dL/dlogprob``).

Rows score the completion tokens only. Build them with :func:`completion_datum`, which sets
``target_positions`` so row ``i`` of ``logprobs`` lines up with the sampled completion and with
``sample()``'s per-token ``sampling_logprobs``::

    sampled = client.sample(prompt, max_tokens=64, num_samples=4)
    data = [completion_datum(prompt, seq["tokens"]) for seq in sampled["sequences"]]
    old = [seq["sampling_logprobs"] for seq in sampled["sequences"]]
    advantages = group_advantages(rewards)
    client.forward_backward_custom(data, ppo_clip_loss_fn(advantages, old), gradients=True)

``advantages`` holds one float per row (broadcast over its tokens) or one list per row (one
value per token). ``old_logprobs`` holds the behavior policy's logprobs per row, e.g.
``sampling_logprobs`` (which include the sampling temperature) or ``logprobs`` (the policy at
temperature 1) from ``sample``, or ``forward`` outputs saved before an update.

Normalization (``normalize``): ``"token"`` divides the summed token loss by the batch's token
count (DAPO-style, long answers weigh more), ``"sequence"`` averages each row over its tokens
and then over rows (GRPO-style), ``"sum"`` keeps the plain sum.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from flash.custom.types import Datum

_NORMALIZE = ("token", "sequence", "sum")


def completion_datum(prompt: Sequence[int], completion: Sequence[int]) -> Datum:
    """A Datum scoring only ``completion`` after ``prompt``: one logprob per completion token."""
    if not prompt or not completion:
        raise ValueError("prompt and completion must both be nonempty token lists")
    tokens = [*prompt, *completion]
    start = len(prompt) - 1
    return Datum(tokens, target_positions=list(range(start, start + len(completion))))


def group_advantages(
    rewards: Sequence[float], group_size: int | None = None, *, scale: bool = True
) -> list[float]:
    """Group-relative advantages: reward minus its group's mean, optionally over its std.

    ``rewards`` is laid out group by group (``group_size`` consecutive rows per prompt; the
    whole list is one group when ``group_size`` is None). A group whose rewards all tie gets
    zero advantage, so it contributes no gradient.
    """
    size = group_size or len(rewards)
    if size < 1 or len(rewards) % size:
        raise ValueError("len(rewards) must be a positive multiple of group_size")
    result = []
    for start in range(0, len(rewards), size):
        group = [float(r) for r in rewards[start : start + size]]
        mean = sum(group) / len(group)
        std = math.sqrt(sum((r - mean) ** 2 for r in group) / len(group))
        denominator = std + 1e-6 if scale else 1.0
        result.extend((r - mean) / denominator if std > 0 else 0.0 for r in group)
    return result


def _per_token(values, lengths, name):
    if len(values) != len(lengths):
        raise ValueError(f"{name} needs one entry per row ({len(lengths)})")
    rows = []
    for value, length in zip(values, lengths, strict=True):
        if isinstance(value, int | float):
            rows.append([float(value)] * length)
        elif len(value) != length:
            raise ValueError(f"{name} rows must match their logprob rows ({length} tokens)")
        else:
            rows.append([float(v) for v in value])
    return rows


def _scales(lengths, normalize):
    """Per-row multiplier applied to that row's summed token terms."""
    if normalize not in _NORMALIZE:
        raise ValueError(f"normalize must be one of {', '.join(_NORMALIZE)}")
    if normalize == "sum":
        return [1.0] * len(lengths)
    if normalize == "token":
        total = sum(lengths)
        return [1.0 / total if total else 0.0] * len(lengths)
    rows = len(lengths)
    return [1.0 / (rows * length) if length else 0.0 for length in lengths]


def _flat(logprobs):
    rows = []
    for row in logprobs:
        if any(isinstance(cell, list) for cell in row):
            raise ValueError("policy losses need one logprob per position (no target_tokens)")
        rows.append([float(v) for v in row])
    return rows


def _token_loss_fn(per_token, advantages, old_logprobs, normalize, name):
    """Build a loss_fn from per_token(lp, old, adv) -> (loss, dloss_dlp, clipped)."""

    def loss_fn(_data, logprobs):
        rows = _flat(logprobs)
        lengths = [len(row) for row in rows]
        old = _per_token(old_logprobs, lengths, "old_logprobs")
        adv = _per_token(advantages, lengths, "advantages")
        scales = _scales(lengths, normalize)
        total, grads, clipped, ratios, tokens = 0.0, [], 0, 0.0, 0
        for row, old_row, adv_row, scale in zip(rows, old, adv, scales, strict=True):
            grad_row = []
            for lp, behavior, advantage in zip(row, old_row, adv_row, strict=True):
                loss, grad, was_clipped = per_token(lp, behavior, advantage)
                total += scale * loss
                grad_row.append(scale * grad)
                clipped += was_clipped
                ratios += _ratio(lp, behavior)
                tokens += 1
            grads.append(grad_row)
        metrics = {
            f"{name}_loss": total,
            f"{name}_clip_fraction": clipped / tokens if tokens else 0.0,
            f"{name}_mean_ratio": ratios / tokens if tokens else 0.0,
        }
        return total, metrics, grads

    return loss_fn


def importance_sampling_loss_fn(
    advantages, old_logprobs, *, normalize: str = "token", max_ratio: float | None = None
) -> Callable:
    """Off-policy REINFORCE: L = -r * A per token, r = exp(logprob - old_logprob).

    dL/dlogprob = -r * A, the importance-weighted policy gradient. ``max_ratio`` truncates
    the weight (truncated IS): above it the token keeps a constant weight min(r, c) * A, the
    usual guard against a few huge ratios when the behavior policy is stale.
    """

    def per_token(lp, old, adv):
        ratio = _ratio(lp, old)
        if max_ratio is not None and ratio > max_ratio:
            return -max_ratio * adv * lp, -max_ratio * adv, True
        return -ratio * adv, -ratio * adv, False

    return _token_loss_fn(per_token, advantages, old_logprobs, normalize, "is")


def ppo_clip_loss_fn(
    advantages,
    old_logprobs,
    *,
    clip_low: float = 0.2,
    clip_high: float = 0.2,
    normalize: str = "token",
) -> Callable:
    """PPO clipped surrogate: L = -min(r * A, clip(r, 1 - clip_low, 1 + clip_high) * A).

    A token whose clipped term is the minimum has zero gradient. ``clip_high > clip_low``
    gives the asymmetric "clip-higher" variant (DAPO).
    """

    def per_token(lp, old, adv):
        ratio = _ratio(lp, old)
        bounded = min(max(ratio, 1.0 - clip_low), 1.0 + clip_high)
        if ratio * adv <= bounded * adv:
            return -ratio * adv, -ratio * adv, False
        return -bounded * adv, 0.0, True

    return _token_loss_fn(per_token, advantages, old_logprobs, normalize, "ppo")


def cispo_loss_fn(
    advantages,
    old_logprobs,
    *,
    clip_low: float = 1.0,
    clip_high: float = 0.28,
    normalize: str = "token",
) -> Callable:
    """CISPO: L = -sg(clip(r, 1 - clip_low, 1 + clip_high)) * A * logprob.

    The ratio is clipped as a stop-gradient weight, so unlike PPO every token keeps a
    gradient (clipped tokens just weigh less): dL/dlogprob = -clip(r) * A.
    """

    def per_token(lp, old, adv):
        ratio = _ratio(lp, old)
        bounded = min(max(ratio, 1.0 - clip_low), 1.0 + clip_high)
        return -bounded * adv * lp, -bounded * adv, bounded != ratio

    return _token_loss_fn(per_token, advantages, old_logprobs, normalize, "cispo")


def dro_loss_fn(advantages, old_logprobs, *, beta: float = 0.1, normalize: str = "token"):
    """Quadratic-regularized off-policy loss: L = -A * logprob + beta/2 * (logprob - old)^2.

    A DRO-style objective: the policy-gradient term pulls toward high-advantage tokens and the
    squared log-ratio keeps the update near the behavior policy without clipping.
    dL/dlogprob = -A + beta * (logprob - old).
    """

    def per_token(lp, old, adv):
        delta = lp - old
        return -adv * lp + 0.5 * beta * delta * delta, -adv + beta * delta, False

    return _token_loss_fn(per_token, advantages, old_logprobs, normalize, "dro")


def gspo_loss_fn(
    advantages, old_logprobs, *, clip_low: float = 3e-4, clip_high: float = 4e-4
) -> Callable:
    """GSPO: one clipped ratio per sequence, s = exp(mean_t(logprob - old)).

    L = mean over rows of -min(s * A, clip(s, 1 - clip_low, 1 + clip_high) * A). The clip
    range is tiny because s is a geometric mean. In the unclipped branch every token of the
    row gets dL/dlogprob = -s * A / T. ``advantages`` is one float per row.
    """

    def loss_fn(_data, logprobs):
        rows = _flat(logprobs)
        if len(advantages) != len(rows) or len(old_logprobs) != len(rows):
            raise ValueError("advantages and old_logprobs need one entry per row")
        total, grads, clipped = 0.0, [], 0
        for row, old_row, adv in zip(rows, old_logprobs, advantages, strict=True):
            if len(old_row) != len(row):
                raise ValueError("old_logprobs rows must match their logprob rows")
            if not row:
                grads.append([])
                continue
            mean_delta = sum(lp - o for lp, o in zip(row, old_row, strict=True)) / len(row)
            ratio = _ratio(mean_delta, 0.0)
            bounded = min(max(ratio, 1.0 - clip_low), 1.0 + clip_high)
            if ratio * adv <= bounded * adv:
                total += -ratio * adv / len(rows)
                grads.append([-ratio * adv / (len(row) * len(rows))] * len(row))
            else:
                total += -bounded * adv / len(rows)
                grads.append([0.0] * len(row))
                clipped += 1
        metrics = {"gspo_loss": total, "gspo_clip_fraction": clipped / len(rows)}
        return total, metrics, grads

    return loss_fn


def _ratio(lp, old):
    # a ratio past e^50 is already absurd; clamping keeps float math finite.
    return math.exp(min(lp - old, 50.0))


def _log_sigmoid(x):
    return -math.log1p(math.exp(-x)) if x >= 0 else x - math.log1p(math.exp(x))


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


def dpo_loss_fn(reference_logprobs, *, beta: float = 0.1, sft_weight: float = 0.0) -> Callable:
    """DPO over (chosen, rejected) row pairs: rows 0/1 are pair 0, rows 2/3 pair 1, ...

    Each row is scored over its completion only (see :func:`completion_datum`), and
    ``reference_logprobs`` holds the frozen reference's logprobs for the same rows (a
    ``forward`` before training). L = -mean log sigmoid(beta * margin), margin =
    (chosen - ref_chosen) - (rejected - ref_rejected) of summed sequence logprobs.

    ``sft_weight`` adds sft_weight * the chosen rows' mean per-token NLL (the "RPO" variant).
    Plain DPO only widens the margin, so it can lower the chosen reply's likelihood too; tokens
    chosen and rejected share (an end-of-turn after the answer, say) then lose probability and
    generation drifts. The NLL term anchors the chosen replies.
    """

    def loss_fn(_data, logprobs):
        rows = _flat(logprobs)
        if len(rows) % 2 or len(reference_logprobs) != len(rows):
            raise ValueError("DPO needs (chosen, rejected) row pairs and one reference per row")
        pairs = len(rows) // 2
        total, grads, margins, wins = 0.0, [], 0.0, 0
        for index in range(0, len(rows), 2):
            chosen, rejected = rows[index], rows[index + 1]
            margin = (sum(chosen) - sum(reference_logprobs[index])) - (
                sum(rejected) - sum(reference_logprobs[index + 1])
            )
            total -= _log_sigmoid(beta * margin) / pairs
            # d(-log sigmoid(b m))/dm = -b * sigmoid(-b m)
            slope = -beta * _sigmoid(-beta * margin) / pairs
            anchor = sft_weight / (pairs * len(chosen)) if chosen else 0.0
            total -= anchor * sum(chosen)
            grads.extend(([slope - anchor] * len(chosen), [-slope] * len(rejected)))
            margins += margin
            wins += margin > 0
        metrics = {"dpo_loss": total, "dpo_margin": margins / pairs, "dpo_accuracy": wins / pairs}
        return total, metrics, grads

    return loss_fn


def reverse_kl_advantages(student_logprobs, teacher_logprobs, *, coef: float = 1.0):
    """Per-token on-policy distillation advantages: coef * (teacher - student) logprob.

    Maximizing these with a policy-gradient loss minimizes the reverse KL(student || teacher)
    on the student's own samples: a token the teacher finds likelier than the student is
    pushed up, one it finds unlikely is pushed down.
    """
    if len(student_logprobs) != len(teacher_logprobs):
        raise ValueError("student and teacher logprobs need one row per sample")
    result = []
    for student, teacher in zip(student_logprobs, teacher_logprobs, strict=True):
        if len(student) != len(teacher):
            raise ValueError("student and teacher rows must cover the same tokens")
        result.append([coef * (t - s) for s, t in zip(student, teacher, strict=True)])
    return result


__all__ = [
    "cispo_loss_fn",
    "completion_datum",
    "dpo_loss_fn",
    "dro_loss_fn",
    "group_advantages",
    "gspo_loss_fn",
    "importance_sampling_loss_fn",
    "ppo_clip_loss_fn",
    "reverse_kl_advantages",
]
