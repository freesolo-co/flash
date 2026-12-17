"""GRPO groups that carry no policy gradient: count them, skip all-inert steps, drop them if exact.

A group is inert when its rewards are exactly equal (per turn under per-turn credit, mirroring
``credit.per_turn_advantages``) or no trainable token has a nonzero advantage. Rewards are compared
exactly, not the advantages against a tolerance: verl's float32 group mean leaves ~1e-8 residues for
eight equal rewards of 0.7, while 1e6 vs 1e6 + 1 is real signal. Row age is never consulted, so
APRIL's stale and resumed groups stay whenever they carry signal.

Dropping inert rows is exact only when the loss is advantage-linear with no batch statistics and
its normalizer ignores which rows are present: verl's fixed global batch size for the seq-mean
modes, plus a pinned ``loss_scale_factor`` for ``seq-mean-token-sum-norm`` (``[train] loss_horizon
= "max_response"``). ``token-mean`` divides by the tokens present and never drops.
"""

from __future__ import annotations

from dataclasses import dataclass

from flash.core.policy_loss import FLASH_IMPORTANCE_SAMPLING

# per-token term = advantage * f(ratio), no batch-level statistics.
DROP_LOSS_MODES = frozenset({"vanilla", FLASH_IMPORTANCE_SAMPLING, "cispo", "gspo", "sapo"})
# zero gradient when every advantage is zero (clip_cov's batch statistics only pick what to clip).
SKIP_LOSS_MODES = DROP_LOSS_MODES | {"clip_cov"}
DROP_AGG_MODES = frozenset({"seq-mean-token-mean", "seq-mean-token-sum"})

ZERO_ADVANTAGE_GROUP_FRACTION = "flash/zero_adv_frac"
DROPPED_ROW_COUNT = "flash/zero_adv_rows_dropped"
UPDATE_SKIPPED = "flash/update_skipped"


@dataclass(frozen=True)
class Row:
    uid: str
    padding: bool
    peak: float  # largest |advantage| on a trainable token
    score: float  # episode reward as stored
    trainable: bool
    seq_len: int
    turns: tuple[tuple[tuple[int, int], ...], tuple[float, ...]] | None = None  # credit.rows


def inert_policy(actor, *, single_mini_batch: bool) -> tuple[bool, bool]:
    """(skip allowed, drop allowed) for a verl actor config."""
    loss_mode = str(actor.policy_loss.get("loss_mode", "vanilla"))
    skip = (
        not actor.get("use_kl_loss", False)
        and not float(actor.get("entropy_coeff", 0.0) or 0.0)
        and loss_mode in SKIP_LOSS_MODES
    )
    agg = str(actor.loss_agg_mode)
    exact_norm = agg in DROP_AGG_MODES or (
        agg == "seq-mean-token-sum-norm" and actor.get("loss_scale_factor", None) is not None
    )
    return skip, skip and single_mini_batch and loss_mode in DROP_LOSS_MODES and exact_norm


def _rewards_vary(members: list[Row]) -> bool:
    if len(members) == 1:  # verl centers a lone rollout on 0: its advantage is its reward
        return True
    if all(row.turns is not None for row in members):
        turns = [row.turns for row in members]
        return any(
            len({r[i] for spans, r in turns if i < len(r) and spans[i][1] > spans[i][0]}) > 1
            for i in range(max(len(r) for _, r in turns))
        )
    return len({row.score for row in members}) > 1


def group_signal(rows: list[Row]) -> dict[str, bool]:
    """Whether each non-padding group carries a policy gradient."""
    groups: dict[str, list[Row]] = {}
    for row in rows:
        if not row.padding:
            groups.setdefault(row.uid, []).append(row)
    return {
        uid: _rewards_vary(members) and any(row.peak != 0.0 for row in members)
        for uid, members in groups.items()
    }


def plan_update(rows: list[Row], *, skip_allowed: bool, drop_allowed: bool, dp_size: int = 1):
    """(skip, rows to keep or None for the whole batch, metrics).

    Kept rows are refilled to a ``dp_size`` multiple with the shortest gradient-free rows.
    """
    signal = group_signal(rows)
    inert = sum(not live for live in signal.values())
    skip = bool(signal) and inert == len(signal) and skip_allowed
    keep = None
    if 0 < inert < len(signal) and drop_allowed:
        keep = [i for i, row in enumerate(rows) if not row.padding and signal[row.uid]]
        fillers = sorted(set(range(len(rows))) - set(keep), key=lambda i: (rows[i].seq_len, i))
        keep = tuple(sorted(keep + fillers[: -len(keep) % dp_size]))
        if len(keep) % dp_size:  # the batch itself is not a dp multiple; leave it as verl split it
            keep = None
    metrics = {
        ZERO_ADVANTAGE_GROUP_FRACTION: inert / len(signal) if signal else 0.0,
        DROPPED_ROW_COUNT: 0.0 if keep is None else float(len(rows) - len(keep)),
        UPDATE_SKIPPED: float(skip),
    }
    return skip, keep, metrics


def entropy_rescale(rows: list[Row], keep: tuple[int, ...]) -> float:
    """verl divides entropy by the fixed global batch size; restore the kept rows' mean."""
    before = sum(row.trainable and not row.padding for row in rows)
    after = sum(rows[i].trainable and not rows[i].padding for i in keep)
    return before / after if after else 1.0
