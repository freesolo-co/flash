"""chalk's fused training kernels, applied to the module verl just built.

runs when the Flash engine builds its module, after verl's remove-padding patch and Flash's reentrant
gradient checkpointing, before PEFT and before the FSDP2 / world-size-1 wrapper. verl's decoder layer
still calls ``input_layernorm`` / ``post_attention_layernorm`` / ``mlp`` / ``self_attn`` as modules,
and PEFT's ``lora.Linear`` is patched at class level, so everything here applies to the module PEFT
wraps next. the selection is chalk 0.6.0's GPU-validated Flash configuration (1 GPU, verl packed
batches, rank-32 all-linear LoRA, bf16):

* on: RMSNorm, SwiGLU, RoPE, the trainable QK-norm+RoPE epilogue; the cuBLAS LoRA fold with grouped
  sibling projections and the LoRA-aware fused MLP; activation-space expert LoRA + fused routing for
  qwen3.5-moe; the fused verl torch-backend logprob head; Triton GDN glue around verl's packed GDN
  forward; the recompute split (``auto`` keeps the train peak at or under the eager stack's); varlen
  FlashAttention-3 for the full-attention layers when the hopper ``flash_attn_3`` wheel imports.
* off: ``fused_linear_cross_entropy`` (labels never reach the HF forward under verl), ``gdn`` (verl
  owns that forward; causal_conv1d + fla are present), ``fused_lora_delta`` (superseded by the
  fold), ``fused_embedding``, ``moe`` (the expert-LoRA block owns MoE training), every fp8 path (an
  fp8 base trains on different weights than the bf16 vLLM rollout), ``regional_compile`` (measured
  slower) and the triton-backend logprob head (Flash runs verl's torch backend).

every installer self-tests on the gpu and keeps the exact previous forward when it declines, so a
missing or failing chalk degrades to today's eager kernels rather than failing the run.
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
    "moe_expert_lora": True,
    "moe_routing": True,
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
# report-only switches: they shape another kernel and have no report entry of their own.
_MODIFIERS = frozenset({"attn_prestep", "moe_routing"})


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
    """apply chalk to a freshly built qwen3.5 / qwen3.5-moe module; returns chalk's report."""
    try:
        from chalk.transformers import apply_chalk_kernel_to_qwen35
    except ImportError as error:
        print(f"[flash-verl] chalk kernels unavailable ({error}); eager kernels", flush=True)
        return {}
    import inspect

    # a chalk without one of these switches would raise TypeError for the whole call; pass what it
    # understands and report the rest as declined instead.
    accepted = inspect.signature(apply_chalk_kernel_to_qwen35).parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in accepted.values()):
        selection = dict(KERNELS)
    else:
        selection = {name: value for name, value in KERNELS.items() if name in accepted}
    report = apply_chalk_kernel_to_qwen35(module, **selection)
    active = engaged(report)
    declined = {
        name: _reason((report or {}).get(name)) if name in selection else "unsupported by chalk"
        for name, on in KERNELS.items()
        if on and name not in _MODIFIERS and name not in active
    }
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
