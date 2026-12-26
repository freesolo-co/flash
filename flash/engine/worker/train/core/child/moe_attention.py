"""Deterministic FA2 backward for a single Qwen MoE text stack."""

import inspect
from contextlib import contextmanager


def text_stack(model):
    from transformers.modeling_flash_attention_utils import lazy_import_flash_attention
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeTextModel

    roots = [m for m in model.modules() if isinstance(m, Qwen3_5MoeTextModel)]
    if len(roots) != 1 or roots[0].config._attn_implementation != "flash_attention_2":
        raise ValueError("expected one Qwen MoE text stack using FlashAttention 2")

    # Transformers silently drops the kwarg if the varlen signature lacks it.
    kernels, _ = lazy_import_flash_attention("flash_attention_2")
    if len(kernels) < 2 or any(
        not callable(fn) or "deterministic" not in inspect.signature(fn).parameters
        for fn in kernels[:2]
    ):
        raise ValueError("FA2 kernels do not advertise deterministic backward")
    return roots[0]


@contextmanager
def deterministic_text_attention(model):
    # The decoder passes kwargs through reentrant checkpointing. Even text-only
    # verl batches can call the dummy vision tower, so never set a global flag.
    def require_determinism(module, args, kwargs):
        if not module.training:
            return None
        if kwargs.get("deterministic", True) is not True:
            raise ValueError("conflicting attention determinism request")
        return args, {**kwargs, "deterministic": True}

    with text_stack(model).register_forward_pre_hook(require_determinism, with_kwargs=True):
        yield
