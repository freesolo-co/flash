"""Torch-free policy losses (flash.custom.rl_losses): values, analytic gradients, wire shape."""

from __future__ import annotations

import math

import pytest

from flash.custom.client import _manual_weights
from flash.custom.rl_losses import (
    cispo_loss_fn,
    completion_datum,
    dpo_loss_fn,
    dro_loss_fn,
    group_advantages,
    gspo_loss_fn,
    importance_sampling_loss_fn,
    ppo_clip_loss_fn,
    reverse_kl_advantages,
)

# two rows of different lengths; logprobs near, above and below the behavior policy.
LOGPROBS = [[-0.5, -1.2, -0.1], [-2.0, -0.3]]
OLD = [[-0.6, -1.0, -0.1], [-1.5, -0.35]]
ADVANTAGES = [1.0, -0.5]


def _numeric_gradient(loss_fn, logprobs, eps=1e-6):
    grads = []
    for i, row in enumerate(logprobs):
        grad_row = []
        for j in range(len(row)):
            up = [list(r) for r in logprobs]
            down = [list(r) for r in logprobs]
            up[i][j] += eps
            down[i][j] -= eps
            grad_row.append((loss_fn(None, up)[0] - loss_fn(None, down)[0]) / (2 * eps))
        grads.append(grad_row)
    return grads


def _assert_gradient_matches(loss_fn, logprobs=LOGPROBS):
    _, _, analytic = loss_fn(None, logprobs)
    numeric = _numeric_gradient(loss_fn, logprobs)
    for a_row, n_row in zip(analytic, numeric, strict=True):
        assert a_row == pytest.approx(n_row, abs=1e-5)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: importance_sampling_loss_fn(ADVANTAGES, OLD),
        lambda: importance_sampling_loss_fn(ADVANTAGES, OLD, normalize="sequence"),
        lambda: importance_sampling_loss_fn(ADVANTAGES, OLD, normalize="sum", max_ratio=1.1),
        lambda: ppo_clip_loss_fn(ADVANTAGES, OLD, clip_low=0.05, clip_high=0.05),
        lambda: ppo_clip_loss_fn(ADVANTAGES, OLD, normalize="sequence"),
        lambda: dro_loss_fn(ADVANTAGES, OLD, beta=0.7),
        lambda: dro_loss_fn([[0.2, -0.1, 1.0], [0.0, 3.0]], OLD, normalize="sum"),
        lambda: gspo_loss_fn(ADVANTAGES, OLD, clip_low=0.5, clip_high=0.5),
        lambda: dpo_loss_fn([[-0.4, -1.0, -0.2], [-1.9, -0.4]], beta=0.5),
        lambda: dpo_loss_fn([[-0.4, -1.0, -0.2], [-1.9, -0.4]], beta=0.5, sft_weight=0.7),
    ],
)
def test_analytic_gradient_matches_finite_differences(factory) -> None:
    _assert_gradient_matches(factory())


def test_on_policy_losses_reduce_to_reinforce() -> None:
    # at old == current every ratio is 1: the gradient is -A per token, scaled by 1/tokens.
    for factory in (importance_sampling_loss_fn, ppo_clip_loss_fn, cispo_loss_fn, dro_loss_fn):
        _, metrics, grads = factory(ADVANTAGES, LOGPROBS)(None, LOGPROBS)
        assert grads == [[-1.0 / 5] * 3, [0.5 / 5] * 2], factory.__name__
        assert all(value == pytest.approx(0.0) for key, value in metrics.items() if "clip" in key)


def test_ppo_clips_only_past_the_trust_region_in_the_advantage_direction() -> None:
    old = [[0.0, 0.0]]
    far_up = [[math.log(1.5), math.log(0.5)]]
    _, metrics, grads = ppo_clip_loss_fn([1.0], old, normalize="sum")(None, far_up)
    # A > 0: the 1.5 ratio is clipped (no gradient); the 0.5 ratio is not (min keeps it).
    assert grads[0][0] == 0.0
    assert grads[0][1] == pytest.approx(-0.5)
    assert metrics["ppo_clip_fraction"] == 0.5
    _, _, grads = ppo_clip_loss_fn([-1.0], old, normalize="sum")(None, far_up)
    # A < 0: the mirror image.
    assert grads[0][0] == pytest.approx(1.5)
    assert grads[0][1] == 0.0


def test_cispo_gradient_is_the_clipped_ratio_times_advantage() -> None:
    # CISPO's ratio is a stop-gradient weight, so finite differences of the surrogate do not
    # apply: check dL/dlogprob = -clip(r) * A / tokens directly.
    _, _, grads = cispo_loss_fn(ADVANTAGES, OLD, clip_low=0.1, clip_high=0.1)(None, LOGPROBS)
    for row, old_row, adv, grad_row in zip(LOGPROBS, OLD, ADVANTAGES, grads, strict=True):
        for lp, old, grad in zip(row, old_row, grad_row, strict=True):
            clipped = min(max(math.exp(lp - old), 0.9), 1.1)
            assert grad == pytest.approx(-clipped * adv / 5)


def test_cispo_keeps_gradient_on_clipped_tokens() -> None:
    _, metrics, grads = cispo_loss_fn([1.0], [[0.0]], clip_low=0.2, clip_high=0.2, normalize="sum")(
        None, [[math.log(3.0)]]
    )
    assert grads == [[pytest.approx(-1.2)]]
    assert metrics["cispo_clip_fraction"] == 1.0


def test_truncated_importance_sampling_caps_the_weight() -> None:
    _, _, grads = importance_sampling_loss_fn([2.0], [[0.0]], normalize="sum", max_ratio=2.0)(
        None, [[math.log(10.0)]]
    )
    assert grads == [[pytest.approx(-4.0)]]


def test_gspo_shares_one_sequence_weight_and_clips_whole_rows() -> None:
    loss_fn = gspo_loss_fn([1.0, 1.0], [[0.0, 0.0], [0.0]], clip_low=0.1, clip_high=0.1)
    _, metrics, grads = loss_fn(None, [[0.02, -0.02], [1.0]])
    assert grads[0][0] == grads[0][1] == pytest.approx(-1.0 / 4)
    assert grads[1] == [0.0]
    assert metrics["gspo_clip_fraction"] == 0.5


def test_dpo_prefers_the_chosen_row() -> None:
    reference = [[-1.0], [-1.0]]
    _, metrics, grads = dpo_loss_fn(reference, beta=1.0)(None, [[-0.5], [-2.0]])
    assert metrics["dpo_accuracy"] == 1.0
    assert metrics["dpo_margin"] == pytest.approx(1.5)
    # gradient descent raises the chosen logprob and lowers the rejected one.
    assert grads[0][0] < 0 < grads[1][0]
    with pytest.raises(ValueError, match="pairs"):
        dpo_loss_fn([[-1.0]])(None, [[-1.0]])


def test_dpo_sft_weight_adds_the_chosen_mean_nll() -> None:
    reference = [[-1.0, -1.0], [-1.0]]
    rows = [[-0.5, -1.5], [-2.0]]
    plain, _, plain_grads = dpo_loss_fn(reference)(None, rows)
    anchored, _, grads = dpo_loss_fn(reference, sft_weight=2.0)(None, rows)
    assert anchored == pytest.approx(plain + 2.0 * (0.5 + 1.5) / 2)
    assert grads[0] == pytest.approx([g - 1.0 for g in plain_grads[0]])
    assert grads[1] == plain_grads[1]


def test_group_advantages_center_each_group_and_zero_ties() -> None:
    advantages = group_advantages([1.0, 0.0, 1.0, 1.0], group_size=2)
    assert advantages[0] == pytest.approx(1.0, abs=1e-5)
    assert advantages[1] == pytest.approx(-1.0, abs=1e-5)
    assert advantages[2:] == [0.0, 0.0]
    assert group_advantages([3.0, 1.0], scale=False) == [1.0, -1.0]
    with pytest.raises(ValueError, match="multiple"):
        group_advantages([1.0, 2.0, 3.0], group_size=2)


def test_reverse_kl_advantages_follow_the_teacher() -> None:
    assert reverse_kl_advantages([[-1.0, -0.5]], [[-0.5, -2.0]], coef=2.0) == [[1.0, -3.0]]
    with pytest.raises(ValueError, match="same tokens"):
        reverse_kl_advantages([[-1.0]], [[-1.0, -2.0]])


def test_completion_datum_scores_exactly_the_completion() -> None:
    datum = completion_datum([5, 6, 7], [8, 9])
    assert datum.tokens == [5, 6, 7, 8, 9]
    # position i predicts tokens[i + 1]: positions 2 and 3 predict 8 and 9.
    assert datum.target_positions == [2, 3]
    assert datum.scored_rows == 2
    with pytest.raises(ValueError, match="nonempty"):
        completion_datum([1], [])


def test_shape_errors_are_reported() -> None:
    with pytest.raises(ValueError, match="one entry per row"):
        ppo_clip_loss_fn([1.0], OLD)(None, LOGPROBS)
    with pytest.raises(ValueError, match="match their logprob rows"):
        ppo_clip_loss_fn(ADVANTAGES, [[0.0], [0.0, 0.0]])(None, LOGPROBS)
    with pytest.raises(ValueError, match="normalize"):
        ppo_clip_loss_fn(ADVANTAGES, OLD, normalize="mean")(None, LOGPROBS)
    with pytest.raises(ValueError, match="target_tokens"):
        ppo_clip_loss_fn([1.0], [[0.0]])(None, [[[0.0, -1.0]]])


@pytest.mark.parametrize(
    "factory",
    [importance_sampling_loss_fn, ppo_clip_loss_fn, cispo_loss_fn, dro_loss_fn, gspo_loss_fn],
)
def test_losses_satisfy_the_manual_gradient_contract(factory) -> None:
    # exactly what forward_backward_custom(..., gradients=True) does with the result.
    loss, metrics, weights = _manual_weights(factory(ADVANTAGES, OLD), None, LOGPROBS)
    _, _, grads = factory(ADVANTAGES, OLD)(None, LOGPROBS)
    assert math.isfinite(loss)
    assert all(math.isfinite(v) for v in metrics.values())
    assert weights == [[-g for g in row] for row in grads]


def test_extreme_ratios_stay_finite() -> None:
    loss, _, grads = ppo_clip_loss_fn([1.0], [[-1000.0]])(None, [[-0.1]])
    assert math.isfinite(loss)
    assert all(math.isfinite(g) for g in grads[0])
