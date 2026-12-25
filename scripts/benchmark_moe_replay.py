"""Qwen3.6 MoE replay experiment, separate from Flash's training policy.

Wrap both training arms (including the restarted process) in deterministic_text_attention.
For offline scalar triage, pass a JSON snapshot with attempts[arm]["steps"] lists. Compare
against uninterrupted runs, never the empty intersection of a prefix and its continuation.
Scalar agreement alone cannot establish gradient direction, adapter or checkpoint parity.
"""

import argparse
import inspect
import json
import math
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def deterministic_text_attention(model):
    """Use FA2's deterministic backward for this model's text stack only.

    The decoder passes kwargs through reentrant checkpointing. Don't switch on a
    process-wide flag: even text-only verl batches can call the dummy vision tower.
    """
    from transformers.modeling_flash_attention_utils import lazy_import_flash_attention
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeTextModel

    roots = [m for m in model.modules() if isinstance(m, Qwen3_5MoeTextModel)]
    if len(roots) != 1 or roots[0].config._attn_implementation != "flash_attention_2":
        raise ValueError("expected one Qwen MoE text stack using FlashAttention 2")

    # Transformers silently drops the kwarg if the varlen signature lacks it.
    kernels, _ = lazy_import_flash_attention("flash_attention_2")
    if any(
        not callable(fn) or "deterministic" not in inspect.signature(fn).parameters
        for fn in kernels[:2]
    ):
        raise ValueError("FA2 kernels do not advertise deterministic backward")

    def require_determinism(module, args, kwargs):
        if not module.training:
            return None
        if kwargs.get("deterministic", True) is not True:
            raise ValueError("conflicting attention determinism request")
        return args, {**kwargs, "deterministic": True}

    with roots[0].register_forward_pre_hook(require_determinism, with_kwargs=True):
        yield


def _steps(attempt, start, stop):
    rows = attempt["steps"]
    if not isinstance(rows, list) or len(rows) != stop - start:
        raise ValueError("incomplete replay window")
    for step, row in enumerate(rows, start):
        if type(row["step"]) is not int or row["step"] != step:
            raise ValueError("missing, duplicated or reordered step")
        for key in ("global_tokens", "lr", "loss", "grad_norm"):
            value = row[key]
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"invalid {key} at step {step}")
        tokens = row["global_tokens"]
        if not tokens or int(tokens) != tokens:
            raise ValueError(f"invalid token count at step {step}")
    return rows


def _differences(left, right):
    changed = {key: [] for key in ("global_tokens", "lr", "loss", "grad_norm")}
    for a, b in zip(left, right, strict=True):
        for key, steps in changed.items():
            absolute = 0.002 if key in ("loss", "grad_norm") else 0.0
            relative = 0.05 if key == "grad_norm" else 0.0
            if not math.isclose(a[key], b[key], abs_tol=absolute, rel_tol=relative):
                steps.append(a["step"])
    return changed


def compare_runs(attempts):
    """Check every step of the 12-update workload with a step-2 interruption."""
    runs = {}
    for arm in ("base", "new"):
        runs[arm] = _steps(attempts[f"{arm}0"], 1, 13)
        prefix = _steps(attempts[f"r{arm}0"], 1, 3)
        suffix = _steps(attempts[f"r{arm}1"], 3, 13)
        runs[f"r{arm}"] = prefix + suffix
    return {
        "stock_replay": _differences(runs["base"], runs["rbase"]),
        "candidate_replay": _differences(runs["new"], runs["rnew"]),
        "uninterrupted": _differences(runs["base"], runs["new"]),
        "restarted": _differences(runs["rbase"], runs["rnew"]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    args = parser.parse_args()
    violations = compare_runs(json.loads(args.snapshot.read_bytes())["attempts"])
    print(json.dumps({"scalar_violations": violations}, sort_keys=True))
    raise SystemExit(int(any(any(pair.values()) for pair in violations.values())))
