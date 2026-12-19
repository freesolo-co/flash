"""Dense Qwen3.5 kernels for the optional single-H100 training interpreter.

Install after verl's remove-padding patch and before PEFT attaches the LoRA layers.
The caller must check the training stack and model before applying any mutations.
"""

from __future__ import annotations

KERNELS = {
    "rope": True,
    "rmsnorm": True,
    "swiglu": True,
    "trainable_attn_epilogue": True,
    "lora_fold": True,
    "lora_group": True,
    "mlp_lora": True,
    "moe_expert_lora": False,
    "moe_routing": False,
    "fused_logprob_head": True,
    "gdn_glue_triton": "auto",
    "recompute_split": "auto",
    "attn_varlen": "if_fa3",
    "attn_prestep": True,
    "fused_linear_cross_entropy": False,
    "fused_lora_delta": False,
    "attn_epilogue": False,
    "fused_embedding": False,
    "gdn": False,
    "moe": False,
    "fused_logprob_head_triton": False,
    "regional_compile": False,
    "fp8_frozen_base": False,
    "fp8_lora_base": False,
    "fp8_dx": False,
}
# attn_prestep modifies attn_varlen and does not have its own report entry.
_REQUIRED = {name for name, value in KERNELS.items() if value} - {"attn_prestep"}


def supported(runtime, model_config, module, torch) -> bool:
    """Recheck the actual child, not just the parent capability probe."""
    return (
        runtime.fsdp_world1_unwrapped
        and runtime.dp_cards == 1
        and not runtime.multimodal
        and not runtime.multi_turn
        and (runtime.algorithm, runtime.rollout_mode) in {("sft", "sync"), ("grpo", "april")}
        and not runtime.stop_sequences
        and runtime.structured_outputs is None
        and not runtime.kl_ref_adapter
        and runtime.gdn_model_type == "qwen3_5"
        and runtime.reentrant_checkpointing
        and model_config.use_remove_padding
        and model_config.lora_rank == 32
        and model_config.lora_alpha == 64
        and not model_config.lora_adapter_path
        and module.config.model_type == "qwen3_5"
        and not getattr(module.config, "quantization_config", None)
        and module.dtype == torch.bfloat16
        and torch.cuda.is_available()
        and torch.cuda.device_count() == 1
        and torch.cuda.get_device_capability() == (9, 0)
        and "H100" in torch.cuda.get_device_name().split()
    )


def complete(report) -> bool:
    return _REQUIRED.issubset(engaged(report))


def _installed(value) -> bool:
    if value in (False, None) or isinstance(value, str):
        # chalk reports a deliberate skip as a string ("superseded_by_lora_fold", "needs_lora_fold")
        return False
    if isinstance(value, dict):
        return "error" not in value and bool(value.get("installed", True))
    return bool(value)


def engaged(report) -> list[str]:
    """kernels an apply report says actually installed (not declined, skipped or errored)."""
    return sorted(
        name for name, value in (report or {}).items() if name != "liger" and _installed(value)
    )


def _reason(value) -> str:
    if isinstance(value, dict):
        return str(value.get("error") or value.get("reason") or "declined")[:120]
    return "declined" if value in (False, None) else str(value)[:120]


def install_chalk(module) -> dict:
    """Apply the pinned selection. Never silently run with an older API."""
    from chalk.transformers import apply_chalk_kernel_to_qwen35

    report = apply_chalk_kernel_to_qwen35(module, **KERNELS)
    active = engaged(report)
    declined = {name: _reason((report or {}).get(name)) for name in _REQUIRED.difference(active)}
    print(
        f"[flash-verl] chalk kernels engaged={active or 'none'} "
        f"declined={dict(sorted(declined.items())) or 'none'}",
        flush=True,
    )
    return report


def report_fallbacks() -> None:
    """print chalk's runtime eager fallbacks, if this chalk counts them and any happened."""
    try:
        from chalk.stats import fallbacks
    except ImportError:
        return
    counts = fallbacks()
    if counts:
        print(f"[flash-verl] chalk runtime fallbacks to eager: {counts}", flush=True)
