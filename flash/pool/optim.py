"""Per-session optimizer factories, fixed at session creation.

A factory takes the session's LoRA leaf tensors (module order, A before B) and returns a
``torch.optim.Optimizer``. optim_step sets every param group's ``lr`` before stepping, so a
factory's initial learning rate is only a placeholder. New optimizers (for example a Muon
variant for the 2-D LoRA matrices with AdamW for the rest) plug in with
:func:`register_optimizer`; the pool keeps state_dict/load_state_dict and moves every tensor in
``optimizer.state`` when it pages a session, so any torch optimizer whose state is tensors keyed
by parameter pages exactly.
"""

from __future__ import annotations

OPTIMIZERS = {}


def register_optimizer(name, factory):
    if not isinstance(name, str) or not name or not callable(factory):
        raise ValueError("optimizer registration needs a name and a factory")
    OPTIMIZERS[name] = factory


def build_optimizer(name, parameters):
    try:
        factory = OPTIMIZERS[name]
    except KeyError:
        raise ValueError(
            f"unknown optimizer {name!r}; this worker supports {sorted(OPTIMIZERS)}"
        ) from None
    return factory(list(parameters))


def _adamw(parameters):
    import torch

    # the same optimizer and defaults as flash.custom's TorchBackend.
    return torch.optim.AdamW(parameters, lr=1e-4, weight_decay=0.0)


register_optimizer("adamw", _adamw)
