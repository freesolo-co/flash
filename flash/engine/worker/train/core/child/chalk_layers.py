"""Instance-local BF16 kernels for the ordinary wrapped Qwen LoRA trainer."""

from types import MethodType

from flash.core.catalog import MODELS
from flash.engine.worker.train.entry.chalk_policy import LAYER_CAPABILITIES, LAYER_REVISIONS


def supported(runtime, model_config, module, torch) -> bool:
    if runtime.chalk_layer_model not in LAYER_REVISIONS:
        return False
    info = MODELS[runtime.chalk_layer_model]
    config = getattr(module, "config", None)
    arch = "qwen3_5_moe" if info.is_moe else "qwen3_5"
    if getattr(config, "model_type", None) != arch or runtime.gdn_model_type != arch:
        return False
    get_text = getattr(config, "get_text_config", None)
    text = get_text() if callable(get_text) else None
    return (
        runtime.chalk_kernels
        and not runtime.fsdp_world1_unwrapped
        and runtime.dp_cards == 1
        and not runtime.multimodal
        and not runtime.multi_turn
        and not runtime.stop_sequences
        and runtime.structured_outputs is None
        and not runtime.kl_ref_adapter
        and model_config.use_remove_padding
        and not model_config.lora_adapter_path
        and not getattr(config, "quantization_config", None)
        and not getattr(text, "quantization_config", None)
        and getattr(text, "hidden_act", None) == "silu"
        and getattr(text, "hidden_size", None) == info.hidden_size
        and getattr(text, "num_hidden_layers", None) == info.num_layers
        and module.dtype == torch.bfloat16
        and torch.cuda.is_available()
        and torch.cuda.device_count() == 1
        and torch.cuda.get_device_capability() in LAYER_CAPABILITIES
        and torch.cuda.is_bf16_supported()
        and torch.distributed.get_world_size() == 1
    )


def _targets(module):
    # Only language decoder blocks. Do not replace class methods shared by another
    # model, a vision tower, or the rollout worker. Never patch expert routing.
    text = module.model.language_model
    if module.config.model_type == "qwen3_5_moe":
        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeMLP as MLP

        mlps = [block.mlp.shared_expert for block in text.layers]
        norms = []
    else:
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5MLP as MLP
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm

        mlps = [block.mlp for block in text.layers]
        norms = [text.norm]
        for block in text.layers:
            norms.extend((block.input_layernorm, block.post_attention_layernorm))
        if any(type(norm) is not Qwen3_5RMSNorm for norm in norms):
            raise ValueError("unexpected language RMSNorm")
    if not mlps or any(type(mlp) is not MLP for mlp in mlps):
        raise ValueError("unexpected language MLP")
    if any("forward" in vars(layer) for layer in mlps + norms):
        raise ValueError("already patched decoder")
    return mlps, norms


def _prepare(module):
    from chalk.ops import rmsnorm, swiglu

    mlps, norms = _targets(module)
    activation = swiglu.load_swiglu()
    normalize = rmsnorm.load_rmsnorm() if norms else None
    if activation is None or (norms and normalize is None):
        raise RuntimeError("Chalk self-test declined")
    # The pinned loaders test representative widths. Also verify forward and both
    # gradients at the actual model widths, including the smaller MoE shared expert.
    swiglu._self_test(activation, inters=sorted({layer.intermediate_size for layer in mlps}))
    if norms:
        rmsnorm._self_test(normalize, hiddens=sorted({layer.weight.numel() for layer in norms}))
    return mlps, norms, activation, normalize, swiglu.is_plain_silu


def install(module) -> bool:
    import torch

    try:
        with torch.enable_grad():
            mlps, norms, activation, normalize, is_plain_silu = _prepare(module)
    except (ImportError, AttributeError, ValueError, TypeError, RuntimeError) as exc:
        print(
            f"[flash-verl] Chalk layer preflight declined ({type(exc).__name__}); using stock training",
            flush=True,
        )
        return False

    def mlp_forward(self, x):
        gate = self.gate_proj(x)
        # Preserve HF's call order when a hook or replacement changes the live activation.
        if not (gate.is_cuda and gate.dtype == torch.bfloat16 and is_plain_silu(self.act_fn)):
            return self.down_proj(self.act_fn(gate) * self.up_proj(x))
        up = self.up_proj(x)
        if up.device == gate.device and up.dtype == gate.dtype:
            return self.down_proj(activation(gate, up))
        return self.down_proj(self.act_fn(gate) * up)

    def norm_forward(self, x):
        if (
            x.is_cuda
            and self.weight.device == x.device
            and x.dtype == self.weight.dtype == torch.bfloat16
        ):
            return normalize(x, self.weight, self.eps)
        return type(self).forward(self, x)

    # No mutation before every target and self-test passes. A partial installation
    # or a later kernel failure must propagate rather than retry a training step.
    for mlp in mlps:
        mlp.forward = MethodType(mlp_forward, mlp)
    for norm in norms:
        norm.forward = MethodType(norm_forward, norm)
    print(
        f"[flash-verl] Chalk layers installed: swiglu={len(mlps)} rmsnorm={len(norms)}; keeping FSDP",
        flush=True,
    )
    return True
