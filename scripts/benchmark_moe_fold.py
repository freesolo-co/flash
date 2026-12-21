"""Isolated Qwen MoE training experiment; does not change Flash's model allowlist.

Run with the pinned worker dependencies. The default case uses the 35B projection
widths and rank, but only 16 experts and one block. Compare full reentrant forward
and backward, including the router and shared branch, not just torch.baddbmm.
"""

import argparse
import json
import statistics
import time
from contextlib import contextmanager, nullcontext
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import peft
import torch
import transformers
from peft.tuners.lora.layer import ParamWrapper, _LoraFactorsProxy
from torch import nn
from torch.nn.utils import parametrize
from torch.utils.checkpoint import checkpoint
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
    Qwen3_5MoeExperts,
    Qwen3_5MoeSparseMoeBlock,
)


class _OneUseFold(_LoraFactorsProxy):
    """Reuse PyTorch's validated tensor on its first read, only in this activation."""

    def forward(self, weight):
        key = (
            id(weight),
            weight._version,
            self.lhs._version,
            self.rhs._version,
            torch.is_grad_enabled(),
        )
        if not hasattr(self, "validated"):
            result = super().forward(weight)
            self.validated = (key, result)
            return result
        previous, self.validated = self.validated, None
        if previous is not None and previous[0] == key:
            return previous[1]
        return super().forward(weight)


def _eligible(wrapper, base, active):
    if not wrapper.training or torch.is_inference_mode_enabled() or torch.compiler.is_compiling():
        return False
    if len(active) != 1 or active[0] not in wrapper.lora_A or wrapper.num_experts <= 1:
        return False
    if (
        wrapper.disable_adapters
        or wrapper.merged
        or parametrize.is_parametrized(base, wrapper.parameter_name)
    ):
        return False
    hooks = nn.modules.module
    if (
        hooks._global_forward_hooks
        or hooks._global_forward_pre_hooks
        or hooks._global_backward_hooks
        or hooks._global_backward_pre_hooks
    ):
        return False
    for module in (wrapper, base):
        if (
            module._forward_hooks
            or module._forward_pre_hooks
            or module._backward_hooks
            or module._backward_pre_hooks
            or "forward" in vars(module)
        ):
            return False
    a, b = wrapper.lora_A[active[0]], wrapper.lora_B[active[0]]
    # Reading a parametrized weight can itself consume RNG before PEFT reads it.
    if parametrize.is_parametrized(a, "weight") or parametrize.is_parametrized(b, "weight"):
        return False
    weight = wrapper.get_param()
    factors = (a.weight, b.weight)
    return (
        not weight.requires_grad
        and weight.ndim == 3
        and all(
            type(t) in (torch.Tensor, nn.Parameter)
            and t.dtype == torch.bfloat16
            and t.device == weight.device
            and not t.is_inference()
            for t in (weight, *factors)
        )
    )


@contextmanager
def _activate(wrapper, active_adapters):
    base = wrapper.get_base_layer()
    if not _eligible(wrapper, base, active_adapters):
        with ParamWrapper._activate_lora(wrapper, active_adapters):
            yield
        return
    # Keep native dtype/shape validation, the stock baddbmm, caching scope and cleanup.
    # Do not keep an expert tensor on a persistent module or across recomputation.
    proxy = _OneUseFold(*wrapper.get_delta_factors(active_adapters[0]))
    parametrize.register_parametrization(base, wrapper.parameter_name, proxy)
    try:
        with parametrize.cached():
            yield
    finally:
        proxy.validated = None
        wrapper._remove_parametrizations()


@contextmanager
def single_fold(model):
    """Scope the candidate to this model; no changes to torch, PEFT classes or routing."""
    if (torch.__version__.split("+")[0], peft.__version__, transformers.__version__) != (
        "2.10.0",
        "0.21.2",
        "5.12.1",
    ):
        raise RuntimeError("requires the pinned worker stack")
    targets = []
    for block in model.modules():
        if not isinstance(block, Qwen3_5MoeSparseMoeBlock):
            continue
        outer = block.experts
        if type(outer) is not ParamWrapper or type(outer.base_layer) is not ParamWrapper:
            continue
        inner = outer.base_layer
        if type(inner.base_layer) is not Qwen3_5MoeExperts or {
            outer.parameter_name,
            inner.parameter_name,
        } != {"gate_up_proj", "down_proj"}:
            continue
        if any(
            "_activate_lora" in vars(w) or "get_delta_factors" in vars(w) for w in (inner, outer)
        ):
            continue
        targets.extend((inner, outer))
    if not targets or len(set(targets)) != len(targets):
        raise RuntimeError("expected distinct nested expert adapters")
    installed = []
    try:
        for wrapper in targets:
            wrapper._activate_lora = MethodType(_activate, wrapper)
            installed.append(wrapper)
        yield len(targets)
    finally:
        for wrapper in installed:
            del wrapper._activate_lora


def make_block(device, *, experts, hidden=2048, width=512):
    cfg = SimpleNamespace(
        hidden_size=hidden,
        hidden_act="silu",
        shared_expert_intermediate_size=width,
        num_experts=experts,
        num_experts_per_tok=8,
        moe_intermediate_size=width,
        _experts_implementation="grouped_mm",
    )
    holder = nn.Module()
    with torch.device("meta"):
        holder.mlp = Qwen3_5MoeSparseMoeBlock(cfg)
    holder.bfloat16().to_empty(device=device).requires_grad_(False)
    for p in holder.parameters():
        nn.init.normal_(p, std=0.02)
    peft.inject_adapter_in_model(
        peft.LoraConfig(
            r=32,
            lora_alpha=64,
            target_modules=["gate_proj", "up_proj", "down_proj", "shared_expert_gate"],
            target_parameters=["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
        ),
        holder,
    )
    holder.to(device=device, dtype=torch.bfloat16)
    for name, p in holder.named_parameters():
        if "lora_B" in name:
            nn.init.normal_(p, std=0.01)
    return holder.mlp


def train_block(block, x, cotangent):
    block.zero_grad(set_to_none=True)
    x.grad = None
    output = checkpoint(block, x, use_reentrant=True)
    output.backward(cotangent)
    return output.detach()


@contextmanager
def count_folds():
    calls = []
    original = torch.baddbmm

    def count(weight, *args, **kwargs):
        calls.append((torch.is_grad_enabled(), weight.numel() * weight.element_size()))
        return original(weight, *args, **kwargs)

    with patch.object(torch, "baddbmm", count):
        yield calls


def verify(block, x, cotangent):
    runs = []
    for enabled in (False, True):
        with single_fold(block) if enabled else nullcontext(), count_folds() as calls:
            out = train_block(block, x, cotangent)
        tensors = {
            "output": out,
            "input_grad": x.grad,
            **{n: p.grad for n, p in block.named_parameters() if p.requires_grad},
        }
        if not all(t is not None and torch.isfinite(t).all() for t in tensors.values()):
            raise RuntimeError("missing or nonfinite tensor")
        runs.append((calls, tensors))
    stock, fast = runs
    for mode in (False, True):
        a, b = [sorted(size for grad, size in calls if grad == mode) for calls, _ in runs]
        if len(b) != 2 or a != sorted(b + b):
            raise RuntimeError(f"expected 4 to 2 expert folds per forward, got {a} vs {b}")
    torch.testing.assert_close(stock[1], fast[1], rtol=0, atol=0)
    return {
        "calls": [len(calls) for calls, _ in runs],
        "fold_output_bytes": [sum(s for _, s in calls) for calls, _ in runs],
        "exact_tensors": len(fast[1]),
    }


def benchmark(args):
    torch.manual_seed(42)
    block = make_block(
        args.device, experts=args.experts, hidden=args.hidden, width=args.hidden // 4
    )
    x = torch.randn(
        1, args.tokens, args.hidden, device=args.device, dtype=torch.bfloat16, requires_grad=True
    )
    cotangent = torch.randn_like(x)
    result = verify(block, x, cotangent)

    def sync():
        if x.is_cuda:
            torch.cuda.synchronize(x.device)

    def measure(enabled):
        with single_fold(block) if enabled else nullcontext():
            sync()
            start = time.perf_counter()
            train_block(block, x, cotangent)
            sync()
            return time.perf_counter() - start

    for enabled in (True, False):
        measure(enabled)
    pairs = []
    for i in range(args.pairs):
        order = (True, False) if i % 2 else (False, True)
        times = {k: measure(k) for k in order}
        pairs.append([times[False], times[True]])
    return {
        **vars(args),
        **result,
        "seconds": pairs,
        "median_ratio": statistics.median(a / b for a, b in pairs),
        "wins": sum(a > b for a, b in pairs),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--experts", type=int, default=16, choices=(8, 16, 32, 64, 128, 256))
    parser.add_argument("--hidden", type=int, default=2048, choices=(256, 512, 1024, 2048))
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--pairs", type=int, default=8)
    args = parser.parse_args()
    if args.tokens <= 0 or args.pairs < 2 or args.pairs % 2:
        parser.error("use positive tokens and an even number of pairs")
    if args.device == "cuda" and torch.cuda.device_count() != 1:
        parser.error("one visible GPU required")
    print(json.dumps(benchmark(args), allow_nan=False))
