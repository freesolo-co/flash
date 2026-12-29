"""Rollout engine budget for every catalog vision-tower checkpoint on every card the planner admits.

Regression for flash-1797060501-322be5a4: GRPO on Qwen/Qwen3.5-0.8B-Base (rank 32, 512-token context,
group 8) logged ``[rl-verl] rollout gpu_memory_utilization=0.1438`` on a 96 GB RTX Pro 6000 (95.6 GB
measured) and died with "No available memory for the cache blocks", then again on an H200, before a
B200 retry squeaked through. The vision runtime reserve was keyed on image-training SUPPORT, which
the 0.8B lacks, so its engine was weights + adapter + kv pool only (13.8 GB on every card) even though
vllm loads and profiles the checkpoint's vision tower regardless of what the run trains on.
"""

from __future__ import annotations

import pytest

from flash.core.catalog import INKLING_ID, MODELS, loads_vision_tower, supports_image_training
from flash.engine.plan import kv_sizing
from flash.engine.plan.kv_sizing import (
    _VLM_ENGINE_RESERVE_GB,
    _architecture_kv_raw_gb,
    _resident_kv_gb,
    colocate_kv_util,
    vision_engine_reserve_gb,
)
from flash.engine.plan.vram import (
    _lora_weight_memory_gb,
    grpo_rollout_seq_len,
    model_required_vram_gb,
)
from flash.engine.worker.train.rl.launch.verl_config import resolve_gpu_mem_util
from flash.providers.core.base import GPU_INFO

SMALL = "Qwen/Qwen3.5-0.8B-Base"
RTX_PRO_6000 = "RTX Pro 6000"
FAILED_UTIL = 0.1438
MEASURED_RTX_PRO_6000_GB = 95.6  # torch total on the failing card; vllm multiplies the util by it
CATALOG_VLMS = (
    "Qwen/Qwen3.5-0.8B",
    "Qwen/Qwen3.5-0.8B-Base",
    "Qwen/Qwen3.5-4B",
    "Qwen/Qwen3.5-9B",
    "Qwen/Qwen3.5-9B-Base",
    "Qwen/Qwen3.8-27B",
    "Qwen/Qwen3.6-35B-A3B",
)
CARDS = (
    "L4",
    "A10",
    "L40S",
    "A100 SXM 40GB",
    "A100 SXM",
    "RTX Pro 6000",
    "H100",
    "H200",
    "B200",
)


def _small_util(card_gb: float, *, reserve: float) -> float:
    info = MODELS[SMALL]
    return colocate_kv_util(
        info.params_b,
        grpo_rollout_seq_len(512, None, False),
        card_gb,
        sleep_mode=True,
        num_generations=8,
        model_info=info,
        lora_rank=32,
        rollout_cache_min_gb=getattr(info, "rollout_cache_min_gb", 0.0),
        vision_reserve_gb=reserve,
    )


def _worker_util(model_id: str, card: str, engine_len: int, lora_rank: int) -> float:
    info = MODELS[model_id]
    inp = {
        "model_id": model_id,
        "model_revision": "",
        "engine_len": engine_len,
        "group_size": 8,
        "lora_rank": lora_rank,
    }
    return resolve_gpu_mem_util(
        inp,
        gpu_type=card,
        n_gpus=1,
        fp8_kv=False,
        sleep_unsupported=bool(getattr(info, "sleep_unsupported", False)),
    )


def test_every_catalog_checkpoint_loads_a_vision_tower():
    # Inkling uses a single native actor, not a separate vLLM rollout engine.
    assert set(CATALOG_VLMS) | {INKLING_ID} == {
        mid for mid, info in MODELS.items() if "grpo" in info.algos
    }
    for model_id in MODELS:
        assert loads_vision_tower(model_id)
        assert vision_engine_reserve_gb(model_id) == _VLM_ENGINE_RESERVE_GB
    # image training is a product gate on top of the architecture, never wider than it.
    assert all(loads_vision_tower(m) for m in MODELS if supports_image_training(m))
    assert not supports_image_training(SMALL)


def test_reproduces_the_failing_budget_without_the_reserve():
    card_gb = GPU_INFO[RTX_PRO_6000].vram_gb
    old = _small_util(card_gb, reserve=0.0)
    assert round(old, 4) == FAILED_UTIL
    info = MODELS[SMALL]
    fixed_gb = info.params_b * 2.0 + _lora_weight_memory_gb(32, info) + _VLM_ENGINE_RESERVE_GB
    # the failed engine could not hold the vision runtime, let alone a kv pool beside it.
    assert old * MEASURED_RTX_PRO_6000_GB < fixed_gb


@pytest.mark.parametrize("card", ["RTX Pro 6000", "H200", "B200"])
def test_failed_cards_now_hold_weights_reserve_and_the_kv_pool(card):
    card_gb = GPU_INFO[card].vram_gb
    info = MODELS[SMALL]
    util = _worker_util(SMALL, card, grpo_rollout_seq_len(512, None, False), 32)
    assert util > FAILED_UTIL * GPU_INFO[RTX_PRO_6000].vram_gb / card_gb
    fixed_gb = info.params_b * 2.0 + _lora_weight_memory_gb(32, info) + _VLM_ENGINE_RESERVE_GB
    # the engine is the same absolute size on every card: the reserve is gb, not a card fraction.
    assert util * card_gb == pytest.approx(fixed_gb + kv_sizing._KV_CAP * 1.5)


@pytest.mark.parametrize("model_id", CATALOG_VLMS)
@pytest.mark.parametrize("context", [512, 4096, 16384])
def test_no_admitted_card_gets_a_budget_below_its_need(model_id, context):
    info = MODELS[model_id]
    if "grpo" not in info.algos:
        pytest.skip("no grpo")
    for lora_rank in sorted({32, int(info.serving.max_lora_rank)}):
        train = {"max_context_tokens": context, "lora_rank": lora_rank}
        need = model_required_vram_gb(model_id, "grpo", train=train)
        engine_len = grpo_rollout_seq_len(context, None, False)
        weights_gb = max(0.5, info.params_b) * 2.0
        adapter_gb = _lora_weight_memory_gb(lora_rank, info) or 0.0
        fixed_gb = weights_gb + adapter_gb + vision_engine_reserve_gb(model_id)
        planner_kv_gb = _resident_kv_gb(
            info.active_params_b or info.params_b,
            engine_len,
            8,
            model_info=info,
            rollout_cache_min_gb=getattr(info, "rollout_cache_min_gb", 0.0),
        )
        one_sequence_gb = kv_sizing._KV_PROFILE_OVERHEAD_GB + (
            _architecture_kv_raw_gb(info, engine_len, 1, False) or 0.0
        )
        for card in CARDS:
            card_gb = GPU_INFO[card].vram_gb
            if card_gb < need:
                continue  # the allocator never places this run on this card
            engine_gb = _worker_util(model_id, card, engine_len, lora_rank) * card_gb
            label = f"{model_id} rank {lora_rank} ctx {context} on {card}"
            # the planner admitted the card on weights + adapter + reserve + half the kv estimate;
            # the worker must size at least that engine, and at least one full-length sequence.
            assert engine_gb >= fixed_gb + 0.5 * planner_kv_gb - 1e-6, label
            assert engine_gb >= fixed_gb + one_sequence_gb, label
            # and the trainer's resident copy plus headroom still fit beside the engine.
            assert card_gb - engine_gb >= weights_gb, label
