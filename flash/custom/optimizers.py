"""The optimizer a custom session trains with, fixed when the session starts.

``adamw`` (the default) is the original engine optimizer: one AdamW over every trainable
parameter, weight decay 0. ``muon`` runs ``torch.optim.Muon`` on the 2-D LoRA factor matrices
(``lora_A``/``lora_B`` weights) and that same AdamW on every other trainable parameter (biases,
1-D vectors, embedding LoRA factors, trainable heads). Muon uses momentum 0.95 with Nesterov,
weight decay 0 like AdamW, and torch's ``match_rms_adamw`` learning-rate adjustment (Moonshot's
0.2 * sqrt(max(rows, cols)) scale), which gives the orthogonalized update the per-element RMS of
an AdamW update, so the AdamW-scale ``learning_rate`` a script passes to ``optim_step`` means the
same thing for both groups.
"""

from __future__ import annotations

DEFAULT_OPTIMIZER = "adamw"
OPTIMIZERS = ("adamw", "muon")
MUON_MOMENTUM = 0.95
MUON_NESTEROV = True
MUON_ADJUST_LR = "match_rms_adamw"
# the engine sets every group's lr on each optim_step, so this initial value is never stepped with.
INITIAL_LR = 1e-4


def checkpoint_optimizer(metadata):
    """The optimizer a checkpoint was trained with; checkpoints that predate the choice are AdamW."""
    return metadata.get("optimizer") or DEFAULT_OPTIMIZER


def is_muon_parameter(name, parameter):
    """Whether Muon steps this parameter: a 2-D LoRA factor matrix."""
    return parameter.ndim == 2 and (".lora_A." in name or ".lora_B." in name)


def build_optimizer(name, named_parameters):
    """The session optimizer over these trainable (name, parameter) pairs."""
    import torch

    named = list(named_parameters)
    if name == "adamw":
        return torch.optim.AdamW([p for _, p in named], lr=INITIAL_LR, weight_decay=0.0)
    if name != "muon":
        raise ValueError(f"unknown optimizer {name!r}; expected one of: {', '.join(OPTIMIZERS)}")
    if not hasattr(torch.optim, "Muon"):
        raise RuntimeError(
            f"optimizer = muon needs torch>=2.9 (this worker has {torch.__version__})"
        )
    matrices = [p for n, p in named if is_muon_parameter(n, p)]
    others = [p for n, p in named if not is_muon_parameter(n, p)]
    if not matrices:
        raise ValueError("optimizer = muon needs 2-D LoRA matrices, but this adapter has none")
    parts = {
        "muon": torch.optim.Muon(
            matrices,
            lr=INITIAL_LR,
            weight_decay=0.0,
            momentum=MUON_MOMENTUM,
            nesterov=MUON_NESTEROV,
            adjust_lr_fn=MUON_ADJUST_LR,
        )
    }
    if others:
        parts["adamw"] = torch.optim.AdamW(others, lr=INITIAL_LR, weight_decay=0.0)
    return CompositeOptimizer(parts)


class CompositeOptimizer:
    """Several torch optimizers over disjoint parameters, stepped and checkpointed as one.

    ``param_groups`` are the parts' own group dicts, so setting a group's ``lr`` reaches the part.
    The state dict keys each part's own state dict by part name; loading requires the same parts,
    and each part's load checks its own parameter-group sizes.
    """

    def __init__(self, parts):
        self.parts = dict(parts)

    @property
    def param_groups(self):
        return [group for part in self.parts.values() for group in part.param_groups]

    def step(self):
        for part in self.parts.values():
            part.step()

    def zero_grad(self, set_to_none=True):
        for part in self.parts.values():
            part.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return {"parts": {name: part.state_dict() for name, part in self.parts.items()}}

    def load_state_dict(self, state):
        parts = state.get("parts") if isinstance(state, dict) else None
        if not isinstance(parts, dict) or set(parts) != set(self.parts):
            raise ValueError(
                "checkpoint optimizer state does not match this session's optimizer parts "
                f"({', '.join(sorted(self.parts))})"
            )
        for name, part in self.parts.items():
            part.load_state_dict(parts[name])
