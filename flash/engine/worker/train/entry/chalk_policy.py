"""Select training kernels independently from the world-size-one execution strategy."""

from typing import Literal

from flash.core.catalog import MODELS

ChalkProfile = Literal["full", "layers"]
LAYER_CAPABILITIES = ((8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (12, 0))

# Submission resolves an immutable training snapshot even for models without a
# catalog pin. Do not opt a new snapshot in just because the Hub or catalog moves.
LAYER_REVISIONS = {
    "Qwen/Qwen3.5-0.8B": "2fc06364715b967f1860aea9cf38778875588b17",
    "Qwen/Qwen3.5-0.8B-Base": "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68",
    "Qwen/Qwen3.5-4B": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
    "Qwen/Qwen3.5-9B": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
    "Qwen/Qwen3.5-9B-Base": "68c46c4b3498877f3ef123c856ecfde50c39f404",
    # Keep 35B MoE on stock: shared-expert fusion missed replay and throughput gates.
}

_BENCHMARKED = frozenset(
    {
        ("sft", "Qwen/Qwen3.5-9B-Base"),
        ("sft", "Qwen/Qwen3.5-0.8B-Base"),
        ("grpo", "Qwen/Qwen3.5-0.8B-Base"),
    }
)


def chalk_launch(profile: ChalkProfile | None, model_id: str) -> dict:
    # Keep the old full and disabled launch shapes. A layer request can never imply unwrapping.
    fields = {"chalk_kernels": profile is not None, "fsdp_world1_unwrapped": profile == "full"}
    if profile == "layers":
        return {**fields, "chalk_layer_model": model_id}
    return fields


def chalk_training_profile(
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
) -> ChalkProfile | None:
    """The child verifies the loaded model, GPU and installed packages before patching."""
    if not (
        algorithm in ("sft", "grpo")
        and model_id in LAYER_REVISIONS
        and model_revision == LAYER_REVISIONS[model_id]
        and gdn_reset_arch == ("qwen3_5_moe" if MODELS[model_id].is_moe else "qwen3_5")
        and device_capability in LAYER_CAPABILITIES
        and type(world_size) is int
        and world_size == 1
        and multimodal is False
        and type(lora_rank) is int
        and lora_rank > 0
        and type(lora_alpha) is int
        and lora_alpha > 0
        and not warmstart_adapter
        and multi_turn is False
        and (rollout_mode == "sync" or (algorithm == "grpo" and rollout_mode == "april"))
    ):
        return None
    if (
        (algorithm, model_id) in _BENCHMARKED
        and device_capability == (9, 0)
        and lora_rank == 32
        and lora_alpha == 64
        and reentrant_checkpointing is True
        and thinking is False
        and (algorithm == "sft" or rollout_mode == "april")
    ):
        return "full"
    return "layers"


def sft_chalk_profile(
    options, data, model, config, caps, gdn_reset_arch, thinking
) -> ChalkProfile | None:
    """Use the realized process count, not the number of cards allocated to the node."""
    from flash.engine.worker.verl.capabilities import verl_device_capability

    if not config["use_remove_padding"]:
        return None
    return chalk_training_profile(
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
