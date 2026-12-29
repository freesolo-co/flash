"""Inkling text LoRA. Imported only inside the isolated training interpreter."""

import re
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import Inkling2LoopForConditionalGeneration

from flash.adapters.targets import resolve_lora_targeting
from flash.core.catalog import INKLING_ID, INKLING_REVISION, get_model
from flash.engine.worker.train.core.child.model import resolve_text_lora_target_modules


def attach_lora(base, rank, alpha):
    """Select physical language linears once, including FP32 message gates, not expert tensors."""
    prefix = get_model(INKLING_ID).lora_language_prefix
    targets = resolve_text_lora_target_modules(base, prefix, module_types=(torch.nn.Linear,))
    targeting = resolve_lora_targeting(INKLING_ID, algorithm="sft", multimodal=False)
    targets = [name for name in targets if not re.fullmatch(targeting.exclude_modules, name)]
    config = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        task_type="CAUSAL_LM",
        target_modules=targets,
        exclude_modules=targeting.exclude_modules,
        revision=INKLING_REVISION,
    )
    model = get_peft_model(base, config)
    config.base_model_name_or_path = INKLING_ID
    actual = {name for name, child in base.named_modules() if hasattr(child, "lora_A")}
    if actual != set(targets):
        raise RuntimeError("Inkling LoRA targets do not match the language model")
    # Messages passed between loop iterations include nested tensors. Reentrant
    # checkpointing would detach those paths and silently change gradients.
    base.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    return model


def load_model(config):
    base, report = Inkling2LoopForConditionalGeneration.from_pretrained(
        config["model_path"],
        local_files_only=True,
        # Hub kernel substitution attempts a separate mamba-ssm download even
        # with local_files_only. Use native PyTorch grouped_mm on the worker.
        use_kernels=False,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        experts_implementation="grouped_mm",
        output_loading_info=True,
    )
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if report.get(key):
            raise RuntimeError(f"Incomplete Inkling checkpoint: {key}={list(report[key])[:3]}")
    if base.config.text_config.total_num_hidden_layers != 48:
        raise RuntimeError("Inkling execution depth does not match the pinned revision")
    return attach_lora(base, config["lora_rank"], config["lora_alpha"])


def load_delta(model, directory):
    # Keep the local targeting policy. Never instantiate modules from an uploaded config.
    state = load_file(str(Path(directory) / "adapter_model.safetensors"))
    if state.keys() != get_peft_model_state_dict(model, save_embedding_layers=False).keys():
        raise ValueError("Inkling adapter does not match language LoRA targets")
    result = set_peft_model_state_dict(model, state)
    if result.unexpected_keys or any(".lora_" in key for key in result.missing_keys):
        raise ValueError("Incomplete Inkling adapter")


def _token_loss(base, hidden, labels):
    # Same cast and nonlinear softcap as Inkling2LoopForConditionalGeneration.forward.
    return F.cross_entropy(
        base.logit_softcap(base.lm_head(hidden).float()), labels, reduction="sum"
    )


def masked_loss(model, ids, positions, *, chunk_size=128):
    """Index only predictors of supervised tokens. Recompute head chunks in backward.

    A dense FP32 logit plane alone costs 1.53 GiB for a 2048-token example.
    Never apply Qwen's unconstrained fused loss to these softcapped logits.
    """
    base = model.get_base_model()
    hidden = base.model(input_ids=ids, use_cache=False).last_hidden_state[0]
    if not positions.numel():
        raise ValueError("Inkling row has no predictable assistant tokens")
    loss = hidden.new_zeros((), dtype=torch.float32)
    for index in positions.split(chunk_size):
        loss = loss + checkpoint(
            _token_loss,
            base,
            hidden.index_select(0, index - 1),
            ids[0].index_select(0, index),
            use_reentrant=False,
            preserve_rng_state=False,
        )
    return loss / positions.numel()
