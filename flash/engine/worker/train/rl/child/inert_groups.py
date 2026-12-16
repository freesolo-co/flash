"""Leave GRPO groups that carry no policy gradient out of the actor update.

A group whose rollouts all score the same reward has a zero Dr. GRPO advantage on every token (with
per-turn credit: every turn's reward is also equal across the group). Every loss in
``PARTIAL_DROP_LOSS_MODES`` multiplies each token's term by its advantage, so such a group adds
nothing to the policy gradient, yet it still costs its full forward and backward pass. The rule
here works on the advantages the trainer computed, so it covers episode rewards, per-turn credit and
any later advantage edit alike; it never looks at a rollout's age, so APRIL's partial and resumed
(off-policy) groups are kept whenever they carry signal. Dropping stale groups instead would bias
training toward the short responses that finish first (Tinker's async RL notes).

"Zero" allows float32 rounding: verl subtracts a group mean it sums in float32, so eight equal
rewards of 0.7 can leave advantages of ~1e-8 rather than 0. A group counts as inert when no
trainable token's advantage exceeds ``ADVANTAGE_TOLERANCE`` times its largest reward magnitude
(at least 1), far below any reward difference a task can mean.

Two decisions, both made per step:

* skip: no group in the batch carries signal, so the gradient is (up to rounding) 0. The update is skipped
  and reported as grad norm 0, which the zero-signal guard and the publish check already read.
  Without the skip, AdamW would still move the adapter on its momentum alone.
* drop: some groups carry signal. Inert groups leave the update only when the loss normalizer does
  not depend on which rows are present, so the remaining rows get exactly the same weight:
  the sequence-mean modes divide by verl's fixed ``global_batch_size`` (prompts x group size), and
  ``seq-mean-token-sum-norm`` additionally divides by a horizon that verl takes from each
  micro-batch's longest response unless ``actor.loss_scale_factor`` pins it, so that mode is exact
  only with a pinned factor. ``token-mean`` divides by the tokens actually present and is never
  dropped.

Pure Python: the trainer adapts verl's queue tensors to ``Row`` and applies the plan.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from flash.core.policy_loss import FLASH_IMPORTANCE_SAMPLING

# Operator switches. The skip is exact; the drop is exact wherever ``drop_blocker`` allows it.
SKIP_ALL_INERT_UPDATES = True
DROP_INERT_GROUPS = True
# relative bound on float32 rounding of a constant group's advantage (group size <= 16).
ADVANTAGE_TOLERANCE = 1e-5

# verl loss modes whose per-token term is advantage * f(ratio) with no batch-level statistics, so a
# zero-advantage row has an exactly zero gradient AND its absence changes no other row's term.
# clip_cov / kl_cov choose which tokens to clip or penalize from covariance statistics over the
# whole batch, so removing rows would change the choice for the rows that remain.
PARTIAL_DROP_LOSS_MODES = frozenset({"vanilla", FLASH_IMPORTANCE_SAMPLING, "cispo", "gspo", "sapo"})
# losses whose gradient is exactly zero when EVERY advantage in the batch is zero. kl_cov adds a KL
# penalty on its selected tokens that does not vanish with the advantage.
ALL_INERT_SKIP_LOSS_MODES = PARTIAL_DROP_LOSS_MODES | {"clip_cov"}
# sequence-mean aggregations normalized by verl's configured global batch size.
_FIXED_SEQUENCE_NORMALIZER = frozenset({"seq-mean-token-mean", "seq-mean-token-sum"})

ZERO_ADVANTAGE_GROUP_FRACTION = "flash/zero_adv_frac"
DROPPED_ROW_COUNT = "flash/zero_adv_rows_dropped"
UPDATE_SKIPPED = "flash/update_skipped"


@dataclass(frozen=True)
class Row:
    """One trajectory of the step's batch, as the trainer sees it after advantage calculation."""

    uid: str
    padding: bool  # verl's synthetic no-op row (tag is_padding)
    peak: float  # largest |advantage| on a trainable token (0 when none is trainable)
    score: float  # the row's reward, the scale the group's rounding is measured against
    trainable: bool  # some token is trainable (response mask)
    seq_len: int


@dataclass(frozen=True)
class UpdatePlan:
    groups: int
    inert_groups: int
    skip: bool
    # indices into the batch to update on; None means the whole batch, unchanged.
    keep: tuple[int, ...] | None

    @property
    def inert_fraction(self) -> float:
        return self.inert_groups / self.groups if self.groups else 0.0

    def dropped(self, total_rows: int) -> int:
        return 0 if self.keep is None else total_rows - len(self.keep)

    def metrics(self, total_rows: int) -> dict[str, float]:
        return {
            ZERO_ADVANTAGE_GROUP_FRACTION: self.inert_fraction,
            DROPPED_ROW_COUNT: float(self.dropped(total_rows)),
            UPDATE_SKIPPED: 1.0 if self.skip else 0.0,
        }


def skip_blocker(*, loss_mode: str, use_kl_loss: bool, entropy_coeff: float) -> str:
    """Why an all-zero-advantage update could still move the adapter, or "" when it cannot."""
    if not SKIP_ALL_INERT_UPDATES:
        return "disabled by the operator"
    if use_kl_loss:
        return "the KL loss has a gradient without any advantage"
    if float(entropy_coeff) != 0.0:
        return "the entropy bonus has a gradient without any advantage"
    if loss_mode not in ALL_INERT_SKIP_LOSS_MODES:
        return f"policy loss {loss_mode!r} has a gradient without any advantage"
    return ""


def drop_blocker(
    *,
    loss_mode: str,
    loss_agg_mode: str,
    loss_scale_factor: float | None,
    use_kl_loss: bool,
    entropy_coeff: float,
    single_mini_batch: bool = True,
) -> str:
    """Why dropping inert groups would change the remaining rows' gradient, or "" when it would not."""
    if not DROP_INERT_GROUPS:
        return "disabled by the operator"
    reason = skip_blocker(loss_mode=loss_mode, use_kl_loss=use_kl_loss, entropy_coeff=entropy_coeff)
    if reason:
        return reason
    if not single_mini_batch:
        # the reduced batch is sent as one mini-batch; several would be several optimizer steps.
        return "the step is split into several PPO mini-batches"
    if loss_mode not in PARTIAL_DROP_LOSS_MODES:
        return f"policy loss {loss_mode!r} uses batch-level statistics"
    if loss_agg_mode in _FIXED_SEQUENCE_NORMALIZER:
        return ""
    if loss_agg_mode == "seq-mean-token-sum-norm":
        if loss_scale_factor is None:
            return (
                "seq-mean-token-sum-norm takes its horizon from each micro-batch's longest response "
                "(actor.loss_scale_factor is unset)"
            )
        return ""
    return f"loss_agg_mode {loss_agg_mode!r} normalizes by the rows present"


def group_signal(rows: Sequence[Row]) -> dict[str, bool]:
    """Whether each group (by uid, padding excluded) has an advantage beyond float rounding."""
    peaks: dict[str, float] = {}
    scales: dict[str, float] = {}
    for row in rows:
        if row.padding:
            continue
        peaks[row.uid] = max(peaks.get(row.uid, 0.0), abs(float(row.peak)))
        scales[row.uid] = max(scales.get(row.uid, 1.0), abs(float(row.score)))
    return {uid: peaks[uid] > ADVANTAGE_TOLERANCE * scales[uid] for uid in peaks}


def plan_update(
    rows: Sequence[Row], *, skip_allowed: bool, drop_allowed: bool, dp_size: int = 1
) -> UpdatePlan:
    """Which rows the actor update needs.

    A group is inert when none of its real rows has a nonzero advantage on a trainable token.
    Dropped batches are refilled to a multiple of ``dp_size`` with the shortest inert or padding
    rows, which contribute nothing to the gradient, so verl's even data-parallel split still holds.
    """
    if dp_size <= 0:
        raise ValueError("dp_size must be positive")
    signal_by_group = group_signal(rows)
    groups = len(signal_by_group)
    inert = sum(1 for signal in signal_by_group.values() if not signal)
    if groups == 0 or inert == 0:
        return UpdatePlan(groups, inert, skip=False, keep=None)
    if inert == groups:
        return UpdatePlan(groups, inert, skip=skip_allowed, keep=None)
    if not drop_allowed:
        return UpdatePlan(groups, inert, skip=False, keep=None)
    keep = [index for index, row in enumerate(rows) if not row.padding and signal_by_group[row.uid]]
    shortfall = -len(keep) % dp_size
    if shortfall:
        kept = set(keep)
        fillers = sorted(
            (index for index in range(len(rows)) if index not in kept),
            key=lambda index: (rows[index].seq_len, index),
        )
        if len(fillers) < shortfall:
            # the batch itself is not a dp multiple; leave it exactly as verl balanced it.
            return UpdatePlan(groups, inert, skip=False, keep=None)
        keep.extend(fillers[:shortfall])
    return UpdatePlan(groups, inert, skip=False, keep=tuple(sorted(keep)))


def entropy_rescale(rows: Sequence[Row], keep: Sequence[int]) -> float:
    """Factor that makes the update's entropy metric comparable after inert rows were dropped.

    verl reports the entropy as the aggregated loss, divided by the fixed global batch size, so it
    shrinks with every dropped row. Scaling by (trainable rows before) / (trainable rows kept)
    reports the kept rows' mean at the full batch's weight.
    """
    before = sum(1 for row in rows if row.trainable and not row.padding)
    after = sum(1 for index in keep if rows[index].trainable and not rows[index].padding)
    return before / after if after else 1.0
