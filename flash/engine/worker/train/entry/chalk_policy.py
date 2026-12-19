"""Worker-only opt-in for the training combinations benchmarked on a single H100."""

import os

from flash._internal.diagnostics import SECRET_ENV_KEYS_ENV
from flash.core.spec import CHALK_TRAINING_ENV

# Intentionally independent of the moving catalog: a new revision needs requalification.
_BENCHMARKED = frozenset(
    {
        ("sft", "Qwen/Qwen3.5-9B-Base", "68c46c4b3498877f3ef123c856ecfde50c39f404"),
        ("grpo", "Qwen/Qwen3.5-0.8B-Base", "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"),
    }
)


def chalk_training_enabled(
    *,
    algorithm: str,
    model_id: str,
    model_revision: str,
    gdn_reset_arch: str | None,
    device_capability: tuple[int, int] | None,
    world_size: int,
    multimodal: bool,
    lora_rank: int,
    lora_alpha: int,
    reentrant_checkpointing: bool,
    thinking: bool,
    warmstart_adapter: str | None,
    multi_turn: bool = False,
    rollout_mode: str = "sync",
) -> bool:
    """Request the experimental path; the child still verifies actual hardware and model."""
    if os.environ.get(CHALK_TRAINING_ENV) != "1":
        return False
    # Also fail closed for workers started by an older dispatcher without the reservation.
    if any(
        key.strip().upper() in (CHALK_TRAINING_ENV, "FLASH_VERL_PYTHON")
        for key in os.environ.get(SECRET_ENV_KEYS_ENV, "").split(",")
    ):
        return False
    return (
        (algorithm, model_id, model_revision) in _BENCHMARKED
        and gdn_reset_arch == "qwen3_5"
        and device_capability == (9, 0)
        and type(world_size) is int
        and world_size == 1
        and multimodal is False
        and type(lora_rank) is int
        and lora_rank == 32
        and type(lora_alpha) is int
        and lora_alpha == 64
        and reentrant_checkpointing is True
        and thinking is False
        and not warmstart_adapter
        and multi_turn is False
        and rollout_mode == ("april" if algorithm == "grpo" else "sync")
    )


def sft_chalk_enabled(options, data, model, config, caps, gdn_reset_arch, thinking) -> bool:
    """Use the realized process count, not the number of cards allocated to the node."""
    from flash.engine.worker.verl.capabilities import verl_device_capability

    return config["use_remove_padding"] and chalk_training_enabled(
        algorithm="sft",
        model_id=options.model_id,
        model_revision=options.model_revision,
        gdn_reset_arch=gdn_reset_arch,
        device_capability=verl_device_capability(caps),
        world_size=config["n_gpus_per_node"],
        multimodal=data.multimodal,
        lora_rank=model.lora_rank,
        lora_alpha=model.lora_alpha,
        reentrant_checkpointing=model.reentrant_gradient_checkpointing,
        thinking=thinking,
        warmstart_adapter=model.warmstart_adapter,
    )
