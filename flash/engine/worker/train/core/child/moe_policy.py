"""One-rank frozen-bank placement, independent of Chalk kernels and FSDP unwrapping."""

import os
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

MODEL = "Qwen/Qwen3.6-35B-A3B"
REVISION = "345d467b117d1fd5eda9b879a5988de9ae5f47a7"
# The instrumented peak was 86.74 GiB. Bank placement removes copy traffic, not
# model storage. Keep over 20% headroom even before the rank starts wrapping.
MIN_BYTES = 110 * 2**30


def pinned_snapshot(path):
    return Path(path).parts[-3:] == ("models--Qwen--Qwen3.6-35B-A3B", "snapshots", REVISION)


def sft_candidate(options, data, model, config, caps, gdn_reset_arch, thinking):
    """Match the resolved SFT recipe without initializing CUDA in the parent."""
    if options.model_id != MODEL or options.model_revision != REVISION:
        return False
    if any(type(n) is not int or n != 1 for n in (options.gpu_count, config["n_gpus_per_node"])):
        raise ValueError("Pinned MoE SFT requires exactly one GPU")
    if not (
        thinking is False
        and data.multimodal is False
        and gdn_reset_arch == "qwen3_5_moe"
        and config["use_remove_padding"] is True
        and model.reentrant_gradient_checkpointing is True
        and model.exclude_modules
        and model.warmstart_adapter is None
        and (model.lora_rank, model.lora_alpha) == (32, 64)
        and config["fused_ce_backend"] == "triton"
        and config["ulysses_sp_size"] == 1
        and config["seed"] == 42
        and config["lr"] == 1e-4
        and config["total_training_steps"] == 12
        and options.effective_batch == 16
        # The effective batch request became one unpacked example per update.
        and config["train_batch_size"] == config["micro_batch"] == 1
        and config["max_length"] == 4096
        and len(data.rows) == 208
        and model.target_modules == "all-linear"
        and config["warmup_ratio"] == 0.03
        and data.realized_max_length == config["max_token_len_per_gpu"] == 3609
        and all(
            type(config[k]) is int for k in ("train_batch_size", "micro_batch", "ulysses_sp_size")
        )
        and pinned_snapshot(config["model_path"])
    ):
        return False
    probe = options.gpu_probe
    memory = probe.get("memory_gb")
    if type(memory) not in (int, float) or not 0 < memory < float("inf"):
        return False
    if memory * 1e9 < MIN_BYTES:
        raise ValueError("MoE SFT exceeds the single-GPU memory budget including headroom")
    return (
        isinstance(probe.get("name"), str)
        and "H200" in probe["name"].split()
        and all(
            cc in ([9, 0], (9, 0)) and all(type(n) is int for n in cc)
            for cc in (probe.get("capability"), caps.get("capability"))
        )
    )


def matches_overrides(config):
    """Recheck the effective Hydra settings, before the engine loses the data config."""
    data, trainer = config.data, config.trainer
    if any(type(n) is not int or n != 1 for n in (trainer.nnodes, trainer.n_gpus_per_node)):
        raise ValueError("local expert banks require exactly one GPU")
    return (
        all(
            type(n) is int and n == 1
            for n in (data.train_batch_size, data.micro_batch_size_per_gpu)
        )
        and data.use_dynamic_bsz is True
        and data.pad_mode == "no_padding"
        and data.max_token_len_per_gpu == 3609
        and data.max_length == 4096
        and data.val_files is None
        and trainer.total_training_steps == 12
    )


def _supported_engine(engine):
    runtime, cfg = engine.runtime, engine.engine_config
    model, optim = engine.model_config, engine.optimizer_config
    precision = cfg.mixed_precision or {}
    return (
        runtime.algorithm == "sft"
        and runtime.total_steps == 12
        and runtime.seed == 42
        and runtime.gdn_model_type == "qwen3_5_moe"
        and runtime.lora_language_prefix == "model.language_model"
        and not engine._chalk_active
        and engine._is_lora
        and not engine._qat_enabled
        and not engine._is_offload_param
        and not engine._is_offload_optimizer
        and not engine._uses_fsdp2_cpu_offload_policy
        and not model.enable_activation_offload
        and not (model.lora or {}).get("merge")
        and engine.ulysses_sequence_parallel_size == 1
        and engine.use_remove_padding
        and cfg.strategy == "fsdp2"
        and cfg.reshard_after_forward is True
        and not cfg.forward_only
        and not cfg.offload_policy
        and not cfg.forward_prefetch
        and cfg.model_dtype == "bfloat16"
        and cfg.seed == 42
        and precision.get("param_dtype", "bf16") == "bf16"
        and precision.get("reduce_dtype", "fp32") == "fp32"
        and model.lora_adapter_path is None
        and model.use_fused_kernels
        and model.fused_kernel_options.get("impl_backend") == "triton"
        and not model.use_liger
        and not model.enable_gradient_checkpointing
        and pinned_snapshot(model.path)
        and model.local_path == model.path
        and os.getenv("FLASH_CHECKPOINT_MODEL_ID") == MODEL
        and os.getenv("FLASH_CHECKPOINT_MODEL_REVISION") == REVISION
        and optim.optimizer_impl == "torch.optim"
        and optim.optimizer == "AdamW"
        and optim.weight_decay == 0
        and optim.lr == 1e-4
        and optim.clip_grad == 1.0
        and tuple(optim.betas) == (0.9, 0.999)
        and dict(optim.override_optimizer_config or {}) == {"eps": 1e-8}
        and optim.total_training_steps == 12
        and optim.lr_warmup_steps_ratio == 0.03
        and optim.lr_warmup_steps <= 0
    )


_TRAINABLE_ELEMENTS = 1_890_448_640


def valid_trainables(module):
    import torch

    params = [(k, p) for k, p in module.named_parameters() if p.requires_grad]
    return (
        len(params) == 860
        and sum(p.numel() for _, p in params) == _TRAINABLE_ELEMENTS
        and all("lora_" in k and p.dtype == torch.bfloat16 for k, p in params)
    )


def _supported_model(module):
    from flash.engine.worker.train.core.child.moe_attention import text_stack

    if (
        module.config.model_type != "qwen3_5_moe"
        or set(module.peft_config) != {"default"}
        or module.active_adapter != "default"
        or not valid_trainables(module)
    ):
        return False
    lora = module.peft_config["default"]
    try:
        text = text_stack(module)
    except (ImportError, TypeError, ValueError):
        return False
    return (
        lora.r == 32
        and lora.lora_alpha == 64
        and lora.lora_dropout == 0
        and not lora.modules_to_save
        and not lora.use_dora
        and not lora.use_rslora
        and text.config.num_experts_per_tok == 8
        and list(text.config.layer_types) == (["linear_attention"] * 3 + ["full_attention"]) * 10
        and text.is_gradient_checkpointing
    )


def _pinned_stack(torch):
    try:
        return (
            torch.__version__.split("+")[0] == "2.10.0"
            and torch.version.cuda == "12.8"
            and version("transformers") == "5.12.1"
            and version("peft") == "0.21.2"
            and version("triton") == "3.6.0"
            and version("flash-attn").split("+")[0] == "2.8.3"
        )
    except PackageNotFoundError:
        return False


def rank_device(engine, module):
    """Fail closed before moving any parameters; never split an oversized job."""
    import torch
    import torch.distributed as dist

    mesh = engine.device_mesh
    if dist.get_world_size() != 1 or mesh.size() != 1 or torch.cuda.device_count() != 1:
        raise ValueError("local expert banks require exactly one visible GPU and one rank")
    device = torch.device("cuda", 0)
    free, total = torch.cuda.mem_get_info(device)
    # Some loaders have already materialized part of the model at this point.
    resident = sum(p.numel() * p.element_size() for p in module.parameters() if p.device == device)
    if min(total, free + resident) < MIN_BYTES:
        raise ValueError("insufficient single-GPU memory for MoE SFT including headroom")
    if not (
        mesh.ndim == 1
        and mesh.device_type == "cuda"
        and "cuda:nccl" in dist.get_backend_config().split(",")
        and torch.cuda.get_device_capability(device) == (9, 0)
        and "H200" in torch.cuda.get_device_name(device).split()
        and _pinned_stack(torch)
        and _supported_engine(engine)
        and _supported_model(module)
    ):
        return None
    return device
