"""zero-advantage (constant-reward) GRPO groups: detection, update plan and loss normalization."""

from __future__ import annotations

import struct

import pytest

from flash.engine.worker.train.rl.child.inert_groups import (
    SKIP_LOSS_MODES,
    Row,
    entropy_rescale,
    group_signal,
    inert_policy,
    plan_update,
)


def _row(uid, peak=0.0, score=0.0, *, padding=False, trainable=True, seq_len=100, turns=None):
    return Row(uid, padding, peak, score, trainable, seq_len, turns)


def _group(uid, peaks, *, seq_len=100):
    """a group's rows; nonzero advantages get distinct rewards, all-zero ones equal rewards."""
    return [
        _row(uid, peak, float(index) if any(peaks) else 1.0, seq_len=seq_len)
        for index, peak in enumerate(peaks)
    ]


def _f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def _rows_from_rewards(rewards):
    """verl's Dr. GRPO advantage, reward - group mean, with the mean summed in float32."""
    stored = [_f32(reward) for reward in rewards]
    total = 0.0
    for value in stored:
        total = _f32(total + value)
    mean = _f32(total / len(stored))
    return [_row("a", abs(_f32(value - mean)), value) for value in stored]


@pytest.mark.parametrize("value", [0.7, 0.1, 1 / 3, 123.4, -42.42, 1e6 + 0.3])
@pytest.mark.parametrize("size", [2, 8, 16])
def test_equal_rewards_are_inert_despite_float32_residue(value, size):
    rows = _rows_from_rewards([value] * size)
    if (value, size) == (0.7, 8):
        assert 0.0 < max(row.peak for row in rows) < 1e-6  # the residue this rule exists for
    assert group_signal(rows) == {"a": False}


@pytest.mark.parametrize(
    "rewards",
    [
        [1_000_000.0, 1_000_001.0],  # advantages exactly +-0.5 (Codex's large-scale case)
        [1_000_000.0] * 7 + [1_000_001.0],
        [0.0, 1e-6],
        [0.0] * 15 + [1e-6],
        [-1e7, -1e7 + 1.0, -1e7, -1e7],
        [1.0] + [0.0] * 7,
    ],
)
def test_distinct_rewards_are_signal_at_any_scale(rewards):
    assert group_signal(_rows_from_rewards(rewards)) == {"a": True}


SPANS = ((0, 2), (2, 4))


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        # differing rewards, but no trainable token carries an advantage (e.g. masked truncation)
        ([_row("a", 0.0, 1.0), _row("a", 0.0, 0.0)], False),
        # a lone rollout is centered on 0: its advantage is its reward
        ([_row("a", 0.4, 0.4)], True),
        ([_row("a")], False),
        # per-turn credit: equal episodes, different turns -> signal
        (
            [
                _row("a", 0.5, 1.0, turns=(SPANS, (1.0, 0.0))),
                _row("a", 0.5, 1.0, turns=(SPANS, (0.0, 1.0))),
            ],
            True,
        ),
        # per-turn credit replaces the episode advantage: equal turns -> inert
        (
            [
                _row("a", 1e-8, 1.0, turns=(SPANS, (0.7, 0.7))),
                _row("a", 1e-8, 0.0, turns=(SPANS, (0.7, 0.7))),
            ],
            False,
        ),
        # an empty span does not score its turn
        (
            [
                _row("a", 1e-8, turns=(SPANS, (0.5, 2.0))),
                _row("a", 1e-8, turns=(((0, 2), (2, 2)), (0.5, 9.0))),
            ],
            False,
        ),
        # partial turn metadata: credit keeps the episode advantage
        ([_row("a", 0.5, 1.0, turns=(SPANS, (1.0, 1.0))), _row("a", 0.5, 0.0)], True),
        ([_row("a", 1e-8, 1.0, turns=(SPANS, (1.0, 0.0))), _row("a", 1e-8, 1.0)], False),
    ],
)
def test_group_signal_edge_cases(rows, expected):
    assert group_signal([*rows, _row("pad", padding=True)]) == {"a": expected}


def _plan(rows, *, skip=True, drop=True, dp_size=1):
    return plan_update(rows, skip_allowed=skip, drop_allowed=drop, dp_size=dp_size)


def _metrics(frac, dropped, skipped):
    return {
        "flash/zero_adv_frac": frac,
        "flash/zero_adv_rows_dropped": dropped,
        "flash/update_skipped": skipped,
    }


def test_mixed_step_drops_whole_inert_groups_regardless_of_staleness():
    # APRIL mixes fresh and resumed groups; Row carries no age, only signal decides.
    rows = (
        _group("step9-live", [0.5, 0.5])
        + _group("step6-inert", [0.0, 0.0])
        + _group("step9-inert", [0.0, 0.0])
        + _group("step6-live", [0.0, 0.25])  # one signal row keeps the whole group
    )
    assert _plan(rows) == (False, (0, 1, 6, 7), _metrics(0.5, 4.0, 0.0))
    assert _plan(rows, drop=False) == (False, None, _metrics(0.5, 0.0, 0.0))
    assert _plan(rows[:2]) == (False, None, _metrics(0.0, 0.0, 0.0))
    assert _plan([]) == (False, None, _metrics(0.0, 0.0, 0.0))


def test_all_constant_step_is_skipped_only_when_allowed():
    rows = _group("a", [0.0] * 4) + _group("b", [0.0] * 4) + [_row("p", padding=True)]
    assert _plan(rows) == (True, None, _metrics(1.0, 0.0, 1.0))
    assert _plan(rows, skip=False, drop=False) == (False, None, _metrics(1.0, 0.0, 0.0))


def test_dropped_batches_refill_to_the_dp_multiple_with_the_shortest_free_rows():
    rows = (
        _group("live", [0.5, 0.5, 0.5], seq_len=900)
        + _group("dead", [0.0, 0.0, 0.0], seq_len=700)
        + [_row("dead2", seq_len=50), _row("pad", padding=True, seq_len=128)]
    )
    assert _plan(rows, dp_size=4)[1] == (0, 1, 2, 6)
    assert _plan(rows, dp_size=2)[1] == (0, 1, 2, 6)
    assert _plan(rows)[1] == (0, 1, 2)
    # 4 rows cannot be split 8 ways: leave verl's batch unchanged
    assert _plan(rows[:4], dp_size=8)[1] is None


def test_entropy_metric_is_rescaled_to_the_full_batch_weight():
    rows = (
        _group("live", [0.5, 0.5])
        + _group("dead", [0.0, 0.0])
        + [_row("cut", trainable=False), _row("pad", padding=True, trainable=False)]
    )
    keep = _plan(rows)[1]
    assert keep == (0, 1)
    assert entropy_rescale(rows, keep) == 2.0
    assert entropy_rescale(rows, ()) == 1.0


class _Actor(dict):
    __getattr__ = dict.__getitem__


def _policy(loss_mode="vanilla", agg="seq-mean-token-sum-norm", scale=None, single=True, **extra):
    actor = _Actor(
        policy_loss=_Actor(loss_mode=loss_mode),
        loss_agg_mode=agg,
        loss_scale_factor=scale,
        **extra,
    )
    return inert_policy(actor, single_mini_batch=single)


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, (True, False)),  # Flash default: per-micro-batch horizon
        ({"scale": 1024}, (True, True)),  # loss_horizon = "max_response"
        *[
            ({"loss_mode": loss, "agg": agg}, (True, True))
            for loss in ("vanilla", "flash_importance_sampling", "cispo", "gspo", "sapo")
            for agg in ("seq-mean-token-mean", "seq-mean-token-sum")
        ],
        ({"agg": "token-mean"}, (True, False)),
        ({"agg": "seq-mean-token-mean", "single": False}, (True, False)),
        ({"agg": "seq-mean-token-mean", "loss_mode": "clip_cov"}, (True, False)),
        ({"agg": "seq-mean-token-mean", "loss_mode": "kl_cov"}, (False, False)),
        ({"agg": "seq-mean-token-mean", "use_kl_loss": True}, (False, False)),
        ({"agg": "seq-mean-token-mean", "entropy_coeff": 0.01}, (False, False)),
    ],
)
def test_inert_policy_eligibility(kwargs, expected):
    assert _policy(**kwargs) == expected


def test_every_flash_policy_loss_is_classified():
    from flash.core.policy_loss import POLICY_LOSSES

    modes = {entry.verl_loss_mode for entry in POLICY_LOSSES.values()}
    assert modes - SKIP_LOSS_MODES == {"kl_cov"}


# normalization: a pure-Python copy of the pinned verl ``agg_loss`` (dp 1). global_batch_size is
# prompts x group size, token counts come from the rows present, and the sum-norm horizon is the
# micro-batch's longest response unless loss_scale_factor pins it. Returns each row's gradient.
def _row_gradients(rows, mode, *, horizon=None, global_batch_size=4):
    horizon = horizon or max(len(row) for row in rows)
    tokens = sum(len(row) for row in rows)
    scale = {
        "token-mean": lambda row: 1.0 / tokens,
        "seq-mean-token-sum": lambda row: 1.0 / global_batch_size,
        "seq-mean-token-sum-norm": lambda row: 1.0 / global_batch_size / horizon,
        "seq-mean-token-mean": lambda row: 1.0 / global_batch_size / len(row),
    }[mode]
    return [sum(row) * scale(row) for row in rows]


LIVE = [[0.5] * 30, [-0.5] * 10]
DEAD = [[0.0] * 80, [0.0] * 80]  # a long, truncated, all-zero-advantage group


@pytest.mark.parametrize(
    ("mode", "horizon", "kept_scale"),
    [
        ("seq-mean-token-mean", None, 1.0),
        ("seq-mean-token-sum", None, 1.0),
        ("seq-mean-token-sum-norm", 128, 1.0),  # pinned horizon: exact
        ("seq-mean-token-sum-norm", None, 80 / 30),  # micro-batch horizon shrinks to 30
        ("token-mean", None, 200 / 40),
    ],
)
def test_dropping_inert_rows_is_exact_only_for_fixed_normalizers(mode, horizon, kept_scale):
    full = _row_gradients(LIVE + DEAD, mode, horizon=horizon)
    dropped = _row_gradients(LIVE, mode, horizon=horizon)
    assert full[2:] == [0.0, 0.0]
    assert dropped == pytest.approx([value * kept_scale for value in full[:2]])
    agg_allows_drop = _policy(agg=mode, scale=horizon)[1]
    assert agg_allows_drop == (kept_scale == 1.0)
