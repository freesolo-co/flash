"""chalk's fused training kernels, applied to the module verl just built.

verl's remove-padding patch replaces the qwen3.5 model, decoder-layer and gated-deltanet forwards,
and the decoder layer it installs still calls ``input_layernorm`` / ``post_attention_layernorm`` /
``mlp`` / ``self_attn`` as modules. those are exactly the eager, memory-bound pieces chalk fuses:
the fp32-upcast RMSNorm, ``silu(gate) * up``, and the attention block's q_norm/k_norm + partial
RoPE + output gate. everything else chalk ships stays off here:

* ``fused_linear_cross_entropy`` engages only when ``labels`` reach the HF forward; verl computes
  log-probs itself and already fuses the LM head (``use_fused_kernels``).
* ``gdn``: verl owns that forward for packed batches, and the venv already carries the
  ``causal_conv1d`` conv and fla's fused gated norm chalk would otherwise replace.
* ``fused_lora_delta`` measured break-even (1.005x per op); ``fused_embedding`` and the fp8 base
  patch live module instances before FSDP2 shards them, and an fp8 base makes training read
  different weights than the bf16 vLLM rollout; ``moe`` has no target in a dense model.

every installer self-tests on the gpu and keeps the exact eager module when it declines, so a
missing or failing chalk degrades to today's eager kernels rather than failing the run.
"""

from __future__ import annotations

KERNELS = {
    "rope": True,
    "rmsnorm": True,
    "swiglu": True,
    "trainable_attn_epilogue": True,
    "fused_linear_cross_entropy": False,
    "fused_lora_delta": False,
    "attn_epilogue": False,
    "fused_embedding": False,
    "gdn": False,
    "moe": False,
    "fp8_frozen_base": False,
}


def engaged(report) -> list[str]:
    """kernels an apply report says actually installed (truthy, not an error marker)."""
    return sorted(
        name
        for name, value in (report or {}).items()
        if name != "liger"
        and value not in (False, None)
        and not (isinstance(value, dict) and "error" in value)
    )


def install_chalk(module) -> dict:
    """apply chalk to a freshly built qwen3.5 module; returns chalk's per-kernel report."""
    try:
        from chalk.transformers import apply_chalk_kernel_to_qwen35
    except ImportError as error:
        print(f"[flash-verl] chalk kernels unavailable ({error}); eager kernels", flush=True)
        return {}
    report = apply_chalk_kernel_to_qwen35(module, **KERNELS)
    active = engaged(report)
    declined = sorted(name for name, on in KERNELS.items() if on and name not in active)
    print(
        f"[flash-verl] chalk kernels engaged={active or 'none'} declined={declined or 'none'}",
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
