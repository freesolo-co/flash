"""zero-advantage (constant-reward) GRPO groups: detection, update plan and loss normalization."""

from __future__ import annotations

import pytest

from flash.engine.worker.train.rl.child import inert_groups
from flash.engine.worker.train.rl.child.inert_groups import (
    DROPPED_ROW_COUNT,
    UPDATE_SKIPPED,
    ZERO_ADVANTAGE_GROUP_FRACTION,
    Row,
    drop_blocker,
    entropy_rescale,
    group_signal,
    plan_update,
    skip_blocker,
)


def _row(uid, peak=0.0, *, score=0.0, padding=False, trainable=True, seq_len=100):
    return Row(
        uid=uid, padding=padding, peak=peak, score=score, trainable=trainable, seq_len=seq_len
    )


def _group(uid, peaks, *, score=0.0, seq_len=100):
    return [_row(uid, peak, score=score, seq_len=seq_len) for peak in peaks]


DEFAULT_TERMS = {"loss_mode": "vanilla", "use_kl_loss": False, "entropy_coeff": 0.0}


# --- detection ------------------------------------------------------------------------------------


def _float32_group_mean_residual(value: float, size: int) -> float:
    """what verl's float32 group-mean subtraction leaves for ``size`` equal rewards."""
    import struct

    def f32(x):
        return struct.unpack("f", struct.pack("f", x))[0]

    total = 0.0
    for _ in range(size):
        total = f32(total + f32(value))
    return abs(f32(value) - f32(total / size))


def test_float32_rounding_of_a_constant_group_is_not_signal():
    residual = max(_float32_group_mean_residual(0.7, n) for n in (2, 4, 8, 16))
    assert residual > 0.0  # the rounding this tolerance exists for is real
    rows = _group("a", [residual] * 8, score=0.7)
    assert group_signal(rows) == {"a": False}


def test_large_constant_rewards_scale_the_tolerance():
    residual = _float32_group_mean_residual(123.4, 16)
    assert residual > inert_groups.ADVANTAGE_TOLERANCE  # an absolute bound would call this signal
    assert group_signal(_group("a", [residual] * 16, score=123.4)) == {"a": False}


def test_any_real_reward_difference_is_signal():
    # one rollout of eight solved a 0/1 task: advantages 7/8 and -1/8.
    rows = [_row("a", 0.875, score=1.0)] + [_row("a", 0.125) for _ in range(7)]
    assert group_signal(rows) == {"a": True}
    assert group_signal(_group("b", [1e-3, 0.0], score=0.5)) == {"b": True}


def test_padding_rows_form_no_group():
    rows = [*_group("a", [0.5, 0.5]), _row("pad1", 0.0, padding=True)]
    assert group_signal(rows) == {"a": True}


# --- update plan ----------------------------------------------------------------------------------


def test_mixed_step_drops_only_inert_groups_and_reports_the_fraction():
    rows = (
        _group("live", [0.5, 0.5])
        + _group("solved", [0.0, 0.0], score=1.0)
        + _group("failed", [0.0, 0.0])
        + _group("live2", [0.25, 0.0])
    )
    plan = plan_update(rows, skip_allowed=True, drop_allowed=True)
    assert plan.keep == (0, 1, 6, 7)
    assert not plan.skip
    assert plan.metrics(len(rows)) == {
        ZERO_ADVANTAGE_GROUP_FRACTION: 0.5,
        DROPPED_ROW_COUNT: 4.0,
        UPDATE_SKIPPED: 0.0,
    }


def test_a_group_with_one_signal_row_is_kept_whole():
    # the other rows' zero advantages are part of that group's (nonzero) gradient estimate.
    rows = _group("a", [0.0, 0.0, 0.3, 0.0]) + _group("b", [0.0, 0.0])
    assert plan_update(rows, skip_allowed=True, drop_allowed=True).keep == (0, 1, 2, 3)


def test_mixed_step_keeps_the_whole_batch_when_dropping_is_not_exact():
    rows = _group("live", [0.5, 0.5]) + _group("solved", [0.0, 0.0])
    plan = plan_update(rows, skip_allowed=True, drop_allowed=False)
    assert plan.keep is None
    assert not plan.skip
    assert plan.metrics(len(rows))[ZERO_ADVANTAGE_GROUP_FRACTION] == 0.5
    assert plan.metrics(len(rows))[DROPPED_ROW_COUNT] == 0.0


def test_all_constant_step_is_skipped_cleanly():
    rows = _group("a", [0.0] * 4, score=1.0) + _group("b", [0.0] * 4) + [_row("p", padding=True)]
    plan = plan_update(rows, skip_allowed=True, drop_allowed=True)
    assert plan.skip
    assert plan.keep is None
    assert plan.metrics(len(rows)) == {
        ZERO_ADVANTAGE_GROUP_FRACTION: 1.0,
        DROPPED_ROW_COUNT: 0.0,
        UPDATE_SKIPPED: 1.0,
    }


def test_all_constant_step_still_updates_when_another_loss_term_has_a_gradient():
    rows = _group("a", [0.0] * 4)
    plan = plan_update(rows, skip_allowed=False, drop_allowed=False)
    assert not plan.skip
    assert plan.keep is None
    assert plan.inert_fraction == 1.0


def test_no_inert_group_leaves_the_batch_alone():
    rows = [*_group("a", [0.5, 0.5]), _row("p", padding=True)]
    plan = plan_update(rows, skip_allowed=True, drop_allowed=True)
    assert plan.keep is None
    assert plan.inert_fraction == 0.0


def test_empty_batch_plans_nothing():
    plan = plan_update([], skip_allowed=True, drop_allowed=True)
    assert plan == inert_groups.UpdatePlan(0, 0, skip=False, keep=None)
    assert plan.inert_fraction == 0.0


def test_dropped_batches_refill_to_the_data_parallel_multiple_with_the_shortest_free_rows():
    rows = (
        _group("live", [0.5, 0.5, 0.5], seq_len=900)
        + _group("dead", [0.0, 0.0, 0.0], seq_len=700)
        + [_row("dead2", 0.0, seq_len=50), _row("pad", padding=True, seq_len=128)]
    )
    plan = plan_update(rows, skip_allowed=True, drop_allowed=True, dp_size=4)
    assert len(plan.keep) % 4 == 0
    assert plan.keep == (0, 1, 2, 6)  # the 50-token inert row is the cheapest filler
    plan = plan_update(rows, skip_allowed=True, drop_allowed=True, dp_size=2)
    assert plan.keep == (0, 1, 2, 6)
    assert plan_update(rows, skip_allowed=True, drop_allowed=True, dp_size=1).keep == (0, 1, 2)


def test_refill_gives_up_rather_than_invent_rows():
    rows = [*_group("live", [0.5, 0.5, 0.5]), _row("dead", 0.0)]
    plan = plan_update(rows, skip_allowed=True, drop_allowed=True, dp_size=8)
    assert plan.keep is None  # 4 rows cannot be split 8 ways; verl's own batch goes unchanged
    with pytest.raises(ValueError, match="dp_size"):
        plan_update(rows, skip_allowed=True, drop_allowed=True, dp_size=0)


def test_staleness_never_decides_a_drop():
    """APRIL batches mix fresh, carried-over and resumed partial groups; only signal matters."""
    fresh_live = _group("step9-idx1", [0.5, 0.5])
    stale_live = _group("step6-idx4", [0.25, 0.25])  # three policy versions old, resumed
    stale_inert = _group("step6-idx5", [0.0, 0.0])
    fresh_inert = _group("step9-idx2", [0.0, 0.0])
    rows = fresh_live + stale_live + stale_inert + fresh_inert
    plan = plan_update(rows, skip_allowed=True, drop_allowed=True)
    kept = {rows[index].uid for index in plan.keep}
    assert kept == {"step9-idx1", "step6-idx4"}
    # Row has no notion of age at all: the decision cannot depend on it.
    assert "step" not in set(Row.__dataclass_fields__)


def test_entropy_metric_is_rescaled_to_the_full_batch_weight():
    rows = (
        _group("live", [0.5, 0.5])
        + _group("dead", [0.0, 0.0])
        + [_row("cut", 0.0, trainable=False), _row("pad", padding=True, trainable=False)]
    )
    keep = plan_update(rows, skip_allowed=True, drop_allowed=True).keep
    assert keep == (0, 1)
    assert entropy_rescale(rows, keep) == 2.0  # 4 trainable real rows before, 2 after
    assert entropy_rescale(rows, ()) == 1.0


# --- eligibility ----------------------------------------------------------------------------------


def test_flash_default_loss_skips_all_zero_steps_but_keeps_mixed_steps_whole():
    assert skip_blocker(**DEFAULT_TERMS) == ""
    reason = drop_blocker(
        **DEFAULT_TERMS, loss_agg_mode="seq-mean-token-sum-norm", loss_scale_factor=None
    )
    assert "horizon" in reason
    assert (
        drop_blocker(
            **DEFAULT_TERMS, loss_agg_mode="seq-mean-token-sum-norm", loss_scale_factor=1024
        )
        == ""
    )


@pytest.mark.parametrize("mode", ["seq-mean-token-mean", "seq-mean-token-sum"])
@pytest.mark.parametrize("loss", ["vanilla", "flash_importance_sampling", "cispo", "gspo", "sapo"])
def test_fixed_normalizer_aggregations_drop_for_advantage_linear_losses(mode, loss):
    terms = {**DEFAULT_TERMS, "loss_mode": loss}
    assert drop_blocker(**terms, loss_agg_mode=mode, loss_scale_factor=None) == ""
    assert skip_blocker(**terms) == ""


def test_token_mean_never_drops():
    assert "normalizes by the rows present" in drop_blocker(
        **DEFAULT_TERMS, loss_agg_mode="token-mean", loss_scale_factor=None
    )


@pytest.mark.parametrize(
    ("terms", "skip_reason"),
    [
        ({"use_kl_loss": True}, "KL"),
        ({"entropy_coeff": 0.01}, "entropy"),
        ({"loss_mode": "kl_cov"}, "kl_cov"),
    ],
)
def test_other_gradient_terms_block_both_skip_and_drop(terms, skip_reason):
    terms = {**DEFAULT_TERMS, **terms}
    assert skip_reason in skip_blocker(**terms)
    assert drop_blocker(**terms, loss_agg_mode="seq-mean-token-mean", loss_scale_factor=None)


def test_clip_cov_skips_all_zero_steps_but_never_drops():
    terms = {**DEFAULT_TERMS, "loss_mode": "clip_cov"}
    assert skip_blocker(**terms) == ""
    assert "batch-level" in drop_blocker(
        **terms, loss_agg_mode="seq-mean-token-mean", loss_scale_factor=None
    )


def test_several_mini_batches_never_drop():
    reason = drop_blocker(
        **DEFAULT_TERMS,
        loss_agg_mode="seq-mean-token-mean",
        loss_scale_factor=None,
        single_mini_batch=False,
    )
    assert "mini-batches" in reason


def test_operator_switches(monkeypatch):
    monkeypatch.setattr(inert_groups, "SKIP_ALL_INERT_UPDATES", False)
    assert skip_blocker(**DEFAULT_TERMS) == "disabled by the operator"
    monkeypatch.setattr(inert_groups, "SKIP_ALL_INERT_UPDATES", True)
    monkeypatch.setattr(inert_groups, "DROP_INERT_GROUPS", False)
    assert (
        drop_blocker(**DEFAULT_TERMS, loss_agg_mode="seq-mean-token-mean", loss_scale_factor=None)
        == "disabled by the operator"
    )


def test_every_flash_policy_loss_is_classified():
    from flash.core.policy_loss import POLICY_LOSSES

    modes = {entry.verl_loss_mode for entry in POLICY_LOSSES.values()}
    assert modes - inert_groups.ALL_INERT_SKIP_LOSS_MODES == {"kl_cov"}


# --- normalization math ---------------------------------------------------------------------------
# A pure-Python copy of the pinned verl ``core_algos.agg_loss`` (dp_size 1) with verl's v1 actor
# inputs: global_batch_size is the configured prompts x group size, batch_num_tokens is counted from
# the rows actually present, and the sum-norm horizon is the micro-batch's longest response unless
# loss_scale_factor pins it. The gradient of a row's token term is its coefficient below.


def _coefficients(rows, mode, *, global_batch_size, loss_scale_factor=None):
    """d(loss)/d(token term) for every token of every row present in the micro-batch."""
    lengths = [len(row) for row in rows]
    horizon = loss_scale_factor or max(lengths)
    tokens = sum(lengths)
    result = []
    for row in rows:
        if mode == "token-mean":
            result.append([1.0 / tokens] * len(row))
        elif mode == "seq-mean-token-sum":
            result.append([1.0 / global_batch_size] * len(row))
        elif mode == "seq-mean-token-sum-norm":
            result.append([1.0 / global_batch_size / horizon] * len(row))
        elif mode == "seq-mean-token-mean":
            result.append([1.0 / global_batch_size / len(row)] * len(row))
    return result


def _policy_gradient(rows, mode, **kwargs):
    """sum of advantage x coefficient per kept row: the gradient each row contributes."""
    coefficients = _coefficients(rows, mode, **kwargs)
    return [
        sum(a * c for a, c in zip(row, coef, strict=True))
        for row, coef in zip(rows, coefficients, strict=True)
    ]


LIVE = [[0.5] * 30, [-0.5] * 10]
DEAD = [[0.0] * 80, [0.0] * 80]  # a failed group: long, truncated, all zero advantage


@pytest.mark.parametrize("mode", ["seq-mean-token-mean", "seq-mean-token-sum"])
def test_fixed_normalizers_give_kept_rows_identical_gradients(mode):
    full = _policy_gradient(LIVE + DEAD, mode, global_batch_size=4)
    dropped = _policy_gradient(LIVE, mode, global_batch_size=4)
    assert full[2:] == [0.0, 0.0]
    assert full[:2] == dropped


def test_pinned_horizon_makes_sum_norm_exact_and_the_micro_batch_horizon_does_not():
    mode = "seq-mean-token-sum-norm"
    full = _policy_gradient(LIVE + DEAD, mode, global_batch_size=4, loss_scale_factor=128)
    assert full[:2] == _policy_gradient(LIVE, mode, global_batch_size=4, loss_scale_factor=128)
    # verl's default horizon is the longest response present: dropping the long dead group would
    # scale every kept row's gradient by 80/30.
    full = _policy_gradient(LIVE + DEAD, mode, global_batch_size=4)
    dropped = _policy_gradient(LIVE, mode, global_batch_size=4)
    assert dropped[0] == pytest.approx(full[0] * 80 / 30)
    assert drop_blocker(**DEFAULT_TERMS, loss_agg_mode=mode, loss_scale_factor=None)


def test_token_mean_rescales_kept_rows_when_rows_are_dropped():
    full = _policy_gradient(LIVE + DEAD, "token-mean", global_batch_size=4)
    dropped = _policy_gradient(LIVE, "token-mean", global_batch_size=4)
    assert dropped[0] == pytest.approx(full[0] * 200 / 40)
    assert drop_blocker(**DEFAULT_TERMS, loss_agg_mode="token-mean", loss_scale_factor=None)
