from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from flash.engine.worker.train.rl.child.credit import apply_per_turn_credit, per_turn_advantages


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
def test_overlapping_ragged_turns_and_interleaved_fallback(dtype):
    episode = torch.arange(24, dtype=dtype).reshape(6, 4).T
    original = episode.clone()
    mask = torch.tensor([[1, 0, 1, 1, 0.5, 1]] * 4)
    data = SimpleNamespace(
        batch={"advantages": episode, "response_mask": mask},
        non_tensor_batch={
            "uid": ["a", "b", "a", "b"],
            "flash_turn_spans": [
                [(1, 6), (0, 3), (3, 4)],
                [(0, 6)],
                [(0, 5), (2, 3)],
                None,
            ],
            "flash_turn_rewards": [[6, 1, 9], [0], [2, 7], None],
        },
    )
    apply_per_turn_credit(data)
    expected = original.clone()
    # The last turn has no sibling, so its zero overwrites earlier credit.
    expected[0] = torch.tensor([-3, -3, -3, 0, 2, 2])
    expected[2] = torch.tensor([-2, -2, 3, -2, -2, 0])
    actual = data.batch["advantages"]
    assert actual is data.batch["returns"]
    assert actual.dtype == dtype
    assert torch.equal(actual, expected * mask.to(dtype))
    assert torch.equal(episode, original)


def test_nonfinite_check_runs_after_overwrites_but_before_masking():
    data = SimpleNamespace(
        batch={"advantages": torch.zeros(2, 2), "response_mask": torch.zeros(2, 2)},
        non_tensor_batch={
            "uid": [0, 0],
            "flash_turn_spans": [[(0, 2), (0, 1)], [(0, 2), (0, 2)]],
            "flash_turn_rewards": [[float("nan"), 1], [0, 0]],
        },
    )
    with pytest.raises(ValueError, match="per-turn advantages must be finite"):
        apply_per_turn_credit(data)
    data.non_tensor_batch["flash_turn_spans"][0][1] = (0, 2)
    apply_per_turn_credit(data)
    assert not data.batch["advantages"].count_nonzero()


def test_overwritten_float32_overflow_still_raises():
    spans = [(0, 1), (0, 1)]
    rows = [(spans, [1e39, 1]), (spans, [0, 0])]
    with pytest.raises(RuntimeError, match="overflow"):
        per_turn_advantages(rows, [0, 0], torch.zeros(2, 1, dtype=torch.float32))


def test_gradients_only_flow_through_episode_fallback():
    episode = torch.ones(3, 2, requires_grad=True)
    row = ([(0, 1)], [1.0])
    per_turn_advantages([row, row, None], [0, 1, 1], episode).sum().backward()
    assert episode.grad.tolist() == [[0, 0], [1, 1], [1, 1]]
