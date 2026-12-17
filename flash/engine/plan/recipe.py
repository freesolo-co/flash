"""Frozen, shared Flash fine-tuning recipe; per-run TOML configs override fields."""

from __future__ import annotations

from dataclasses import dataclass, field

from flash.core.grpo import DEFAULT_GRPO_GROUP_SIZE, DEFAULT_GRPO_PROMPTS_PER_STEP

# keep in sync with catalog.default_model.
HF_MODEL_ID = "Qwen/Qwen3.5-9B"


@dataclass(frozen=True)
class LoRAConfig:
    rank: int = 32
    alpha: int = 64
    dropout: float = 0.0


@dataclass(frozen=True)
class SFTConfig:
    # 1e-4 with 3% warmup then linear decay to 0 (flash/engine/worker/train/sft/child/schedule.py).
    # 2026-12-16 decision-env sweep on Qwen3.5-9B-Base (rank 32, alpha 64): 1e-4 and 2e-4 tied on
    # held-out accuracy within seed noise, 4e-4 lost ~3 points, so the default stays.
    max_seq_len: int = 1024
    max_seq_len_thinking: int = 2048
    learning_rate: float = 1e-4
    warmup_frac: float = 0.03
    effective_batch: int = 32
    num_epochs: int = 2


@dataclass(frozen=True)
class RLConfig:
    # constant lr (verl warmup+constant with 0 warmup). 4e-5 replaced 1e-5 after a 2026-12-16
    # decision-env GRPO sweep on Qwen3.5-9B-Base (rank 32, alpha 64, 30 steps x 64 prompts x 8):
    # held-out mean score 0.686 vs 0.648 over two seeds. 1e-4 matched 4e-5 on score but blew up
    # completion length (8 -> 100 tokens, 26% truncated). in line with LoRA Without Regret / Tinker
    # (rl lr ~0.1-0.4x the sft-optimal lora lr; flash's alpha/r = 2 halves tinker's alpha/r = 1 lrs).
    learning_rate: float = 4e-5
    max_prompt_len: int = 2048
    max_completion_len: int = 320
    max_completion_len_thinking: int = 1536
    prompts_per_step: int = DEFAULT_GRPO_PROMPTS_PER_STEP
    group_size: int = DEFAULT_GRPO_GROUP_SIZE
    num_epochs: int = 1
    sampling_temperature: float = 1.0
    sampling_top_p: float = 1.0


@dataclass(frozen=True)
class Recipe:
    """The complete shared recipe."""

    hf_model_id: str = HF_MODEL_ID
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    sft: SFTConfig = field(default_factory=SFTConfig)
    rl: RLConfig = field(default_factory=RLConfig)


RECIPE = Recipe()
