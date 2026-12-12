"""Many tenants' LoRA adapters over one frozen base model.

Each targeted ``nn.Linear`` is wrapped once in a :class:`MultiLoraLinear`. Adapter weights are
plain leaf tensors owned by a tenant's :class:`Adapter`, never registered as module parameters,
so the base model's ``parameters()`` stay frozen and identical for every tenant and no tenant's
optimizer can ever see another tenant's tensors.

A forward pass reads the active :class:`Route` from the registry: a list of contiguous row
ranges of the batch, each owned by one adapter (or by no adapter, for base-model rows). Rows
of different tenants can therefore share one forward/backward (batched multi-LoRA): the delta
for rows [start, end) is computed only from that range's adapter, so gradients of one tenant's
loss reach only its own tensors. The route stays set until the backward pass has finished,
which is what gradient checkpointing needs: non-reentrant recomputation re-runs the forward
during backward and must see the same routing.

Numerics follow PEFT's LoRA with ``autocast_adapter_dtype=True``: float32 A/B, the input cast
to float32 for the adapter product, scale ``alpha / r``, result cast back to the base dtype.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Route:
    """Row ranges ``(start, end, adapter or None)`` covering the batch in order."""

    spans: tuple

    @classmethod
    def single(cls, adapter, rows):
        return cls(((0, rows, adapter),))


class MultiLoraLinear:
    """Factory namespace; the real module class is built lazily so torch stays optional."""

    _cls = None

    @classmethod
    def build(cls, base, name, registry):
        if cls._cls is None:
            cls._cls = _module_class()
        return cls._cls(base, name, registry)


def _module_class():
    import torch

    class _MultiLoraLinear(torch.nn.Module):
        def __init__(self, base, name, registry):
            super().__init__()
            self.base_layer = base
            self.lora_name = name
            # a plain attribute (not a submodule) keeps the registry out of state_dict.
            object.__setattr__(self, "_registry", registry)

        @property
        def weight(self):  # HF helpers (tied embeddings, dtype probes) read .weight
            return self.base_layer.weight

        @property
        def in_features(self):
            return self.base_layer.in_features

        @property
        def out_features(self):
            return self.base_layer.out_features

        def forward(self, x):
            result = self.base_layer(x)
            route = self._registry.route
            if route is None:
                return result
            deltas, any_adapter = [], False
            for start, end, adapter in route.spans:
                if adapter is None:
                    deltas.append(None)
                    continue
                any_adapter = True
                deltas.append(adapter.delta(self.lora_name, x[start:end]))
            if not any_adapter:
                return result
            if len(route.spans) == 1:
                return result + deltas[0].to(result.dtype)
            parts = []
            for (start, end, _), delta in zip(route.spans, deltas, strict=True):
                piece = result[start:end]
                parts.append(piece if delta is None else piece + delta.to(result.dtype))
            return torch.cat(parts, dim=0)

    return _MultiLoraLinear


@dataclass
class Adapter:
    """One tenant's LoRA tensors: ``tensors[name] = (A [r, in], B [out, r])`` in float32."""

    rank: int
    alpha: float
    tensors: dict = field(default_factory=dict)

    @property
    def scale(self):
        return self.alpha / self.rank

    def delta(self, name, x):
        a, b = self.tensors[name]
        return (x.to(a.dtype) @ a.t() @ b.t()) * self.scale

    def parameters(self):
        """Leaf tensors in module order, A before B (PEFT's named_parameters order)."""
        for a, b in self.tensors.values():
            yield a
            yield b

    def named_parameters(self, prefix):
        for name, (a, b) in self.tensors.items():
            yield f"{prefix}{name}.lora_A.default.weight", a
            yield f"{prefix}{name}.lora_B.default.weight", b

    def nbytes(self):
        return sum(t.numel() * t.element_size() for t in self.parameters())


class LoraRegistry:
    """Wraps target linears once and builds/routes per-tenant adapters."""

    def __init__(self, model, targets):
        self.model = model
        self.route = None
        self.shapes = {}
        modules = dict(model.named_modules())
        for name in targets:
            base = modules[name]
            parent_name, _, child = name.rpartition(".")
            parent = modules[parent_name] if parent_name else model
            setattr(parent, child, MultiLoraLinear.build(base, name, self))
            self.shapes[name] = (base.in_features, base.out_features)
        if not self.shapes:
            raise ValueError("no LoRA target modules found")
        self.device = next(model.parameters()).device

    def new_adapter(self, rank, alpha, generator, device=None):
        """Fresh adapter: A ~ kaiming_uniform(a=sqrt(5)) like PEFT, B = 0 (a no-op delta)."""
        import torch

        device = device or self.device
        adapter = Adapter(rank=rank, alpha=float(alpha))
        for name, (fan_in, fan_out) in self.shapes.items():
            # kaiming_uniform_(a=sqrt(5)) on [r, fan_in] has bound 1/sqrt(fan_in).
            bound = 1.0 / math.sqrt(fan_in)
            a = torch.empty(rank, fan_in, dtype=torch.float32)
            a.uniform_(-bound, bound, generator=generator)
            b = torch.zeros(fan_out, rank, dtype=torch.float32)
            adapter.tensors[name] = (
                a.to(device).requires_grad_(True),
                b.to(device).requires_grad_(True),
            )
        return adapter

    @contextmanager
    def routed(self, route):
        if self.route is not None:
            raise RuntimeError("a LoRA route is already active")
        self.route = route
        try:
            yield
        finally:
            self.route = None


def linear_targets(model, prefix=None):
    """PEFT ``all-linear`` under ``prefix``: every nn.Linear except the output projection."""
    import torch

    output = model.get_output_embeddings()
    targets = []
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear) or module is output:
            continue
        if prefix and not (name == prefix or name.startswith(prefix + ".")):
            continue
        targets.append(name)
    return targets
