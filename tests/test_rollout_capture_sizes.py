"""GRPO rollout: the cuda-graph capture ladder stops at the rollout batch."""

from __future__ import annotations

import pytest


@pytest.mark.parametrize(
    ("max_num_seqs", "expected"),
    [
        (16, [1, 2, 4, 8, 16]),
        (32, [1, 2, 4, 8, 16, 24, 32]),
        (36, [1, 2, 4, 8, 16, 24, 32, 36]),
        (128, [1, 2, 4, *range(8, 129, 8)]),
        (300, [1, 2, 4, *range(8, 256, 8), 256, 272, 288, 300]),
        (1024, [1, 2, 4, *range(8, 256, 8), *range(256, 513, 16)]),
    ],
)
def test_capture_ladder_stops_at_max_num_seqs(max_num_seqs, expected):
    from flash.engine.worker.train.rl.launch.verl_config import rollout_cudagraph_capture_sizes

    assert rollout_cudagraph_capture_sizes(max_num_seqs) == expected


def test_capture_ladder_always_covers_a_full_decode_batch_and_halves_the_default():
    from flash.engine.worker.train.rl.launch.verl_config import rollout_cudagraph_capture_sizes

    def vllm_default(max_num_seqs):
        # vllm 0.19.1 _set_cudagraph_sizes with max_num_batched_tokens=8192 (verl's default).
        ceiling = min(max_num_seqs * 2, 512)
        sizes = [i for i in (1, 2, 4) if i <= ceiling]
        sizes += list(range(8, min(ceiling + 1, 256), 8))
        sizes += list(range(256, ceiling + 1, 16))
        return sorted(set(sizes))

    for seqs in range(1, 600):
        sizes = rollout_cudagraph_capture_sizes(seqs)
        assert sizes == sorted(set(sizes))
        assert sizes[-1] == min(seqs, 512)
        assert set(sizes) <= set(vllm_default(seqs)) | {min(seqs, 512)}
        assert len(sizes) <= len(vllm_default(seqs))
    assert len(rollout_cudagraph_capture_sizes(32)) == 7  # vllm default: 11
    assert len(rollout_cudagraph_capture_sizes(128)) == 19  # vllm default: 35
    with pytest.raises(ValueError, match="must be positive"):
        rollout_cudagraph_capture_sizes(0)


def test_build_verl_overrides_pins_the_capture_ladder_to_the_rollout_batch():
    from flash.engine.worker.train.rl.launch import verl_config as rl_verl
    from tests.test_rl_train import _overrides_cfg

    o = rl_verl.build_verl_overrides(_overrides_cfg(prompts_per_step=8, group_size=4))
    assert "actor_rollout_ref.rollout.cudagraph_capture_sizes=[1,2,4,8,16,24,32]" in o
    # a bare override: rollout.yaml declares the key (as null).
    assert not any(item.startswith("+actor_rollout_ref.rollout.cudagraph") for item in o)
