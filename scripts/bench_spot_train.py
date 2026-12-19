"""Offline TorchBackend A/B. --reference must be git show 95bef359:flash/custom/backend.py."""

import argparse
import hashlib
import json
import statistics
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from flash.custom import backend

REFERENCE = "949773e13fcfc3c5382f93621f9a8018d583e9d9f43a1acc1fce70161dd7b123"


class Decoder(nn.Module):
    """Frozen causal attention with a rank-8 update to its output projection."""

    def __init__(self, vocab, width):
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.proj = nn.Linear(width, width, bias=False)
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, vocab, bias=False)
        self.requires_grad_(False)
        self.adapter = nn.Sequential(
            nn.Linear(width, 8, bias=False), nn.Linear(8, width, bias=False)
        )

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        return self.head

    def forward(self, input_ids, use_cache=False):
        x = self.embed(input_ids)
        qkv = self.qkv(x).view(1, x.size(1), 3, 4, -1).permute(2, 0, 3, 1, 4)
        y = nn.functional.scaled_dot_product_attention(*qkv.unbind(), is_causal=True)
        y = y.transpose(1, 2).reshape_as(x)
        return SimpleNamespace(logits=self.head(self.norm(x + self.proj(y) + self.adapter(y))))


def compare(workers, operation, raw, repeats):
    # Same weights, no optimizer step. Exclude validation, gradient reset and parity checks.
    args = [w.validate(operation, raw) for w in workers]
    samples = [[], []]
    peaks = [0, 0]
    expected = None
    for step in range(-2 if repeats else -1, repeats):
        for arm in (1, 0) if step >= 0 and step % 2 else (0, 1):
            worker = workers[arm]
            worker.zero_grad()
            run = getattr(worker, operation)
            if step >= 0:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
            output = run(**args[arm])
            if step >= 0:
                torch.cuda.synchronize()
                elapsed = (time.perf_counter() - start) * 1000
                peak = torch.cuda.max_memory_allocated()
                if elapsed <= 0 or not peak:
                    raise RuntimeError("invalid CUDA measurement")
                samples[arm].append(elapsed)
                peaks[arm] = max(peaks[arm], peak)
            # Compare wire types too, and don't charge the next arm for freeing top-k rows.
            response = json.dumps(output, sort_keys=True, allow_nan=False)
            del output
            grads = []
            if operation == "forward_backward":
                for index, parameter in enumerate(worker.parameters):
                    if parameter.grad is None:
                        raise RuntimeError(
                            f"missing gradient for adapter parameter {index} on arm {arm}, step {step}"
                        )
                    grads.append(parameter.grad.detach().cpu().clone())
                if not grads or any(not g.isfinite().all() or not g.any() for g in grads):
                    raise RuntimeError("missing or invalid adapter gradients")
            if expected is None:
                expected, reference_grads = response, grads
            if response != expected:
                raise RuntimeError(f"{operation} output mismatch on arm {arm}, step {step}")
            for actual, ref in zip(grads, reference_grads, strict=True):
                torch.testing.assert_close(actual, ref, atol=0, rtol=0)
    result = {"exact_parity": True, "grad_tensors": len(reference_grads)}
    if repeats:
        for arm, name in enumerate(("reference", "current")):
            result[name] = {
                "median_ms": statistics.median(samples[arm]),
                "samples_ms": samples[arm],
                "peak_allocated_bytes": peaks[arm],
            }
        result["speedup"] = result["reference"]["median_ms"] / result["current"]["median_ms"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--cpu-smoke", action="store_true")
    parser.add_argument("--repeats", type=int, default=16)
    try:
        opts = parser.parse_args()
    except SystemExit as exc:
        if exc.code:
            print(json.dumps({"ok": False, "error": "invalid arguments"}))
        raise
    source = opts.reference.read_bytes()
    if hashlib.sha256(source).hexdigest() != REFERENCE:
        raise ValueError("expected unmodified 95bef359:flash/custom/backend.py")
    current_source = Path(backend.__file__).read_bytes()
    checkout = Path(__file__).resolve().parents[1] / "flash/custom/backend.py"
    if checkout.is_file() and current_source != checkout.read_bytes():
        raise ValueError(
            "imported backend differs from the checkout; run python -m scripts.bench_spot_train "
            "from the repository root"
        )
    current = hashlib.sha256(current_source).hexdigest()
    if current == REFERENCE:
        raise ValueError("current backend is identical to reference")
    namespace = {"__name__": "reference"}
    exec(compile(source, str(opts.reference), "exec"), namespace)
    dtype = torch.bfloat16
    if opts.cpu_smoke:
        torch.set_num_threads(1)
        device, length, vocab, width, repeats = "cpu", 32, 1024, 64, 0
    else:
        if (
            not torch.version.cuda
            or torch.cuda.device_count() != 1
            or not torch.cuda.is_bf16_supported(including_emulation=False)
        ):
            raise RuntimeError("expose exactly one CUDA device with native BF16 support")
        if opts.repeats < 2 or opts.repeats % 2:
            raise ValueError("use an even number of repeats >= 2 for balanced order")
        device, length, vocab, width, repeats = "cuda", 2048, 151936, 512, opts.repeats
    torch.manual_seed(42)
    model = Decoder(vocab, width).to(device=device, dtype=dtype)
    tokens = torch.randint(vocab, (length,)).tolist()
    dense = {"tokens": tokens, "weights": [1 / (length - 1)] * (length - 1)}
    sparse = {
        "tokens": tokens,
        "target_positions": [length - 2],
        "target_tokens": [[10, 20, 30, 40]],
        "weights": [[1.0, -0.2, 0.3, -0.1]],
    }
    cases = {}
    with tempfile.TemporaryDirectory() as directory:
        workers = [
            cls(model, None, checkpoint_dir=directory)
            for cls in (namespace["TorchBackend"], backend.TorchBackend)
        ]
        for name, row in (("sparse", sparse), ("dense", dense)):
            for op in ("forward", "forward_backward"):
                cases[f"{name}_{op}"] = compare(workers, op, {"data": [row]}, repeats)
        cases["dense_forward_top8"] = compare(
            workers, "forward", {"data": [dense], "top_k": 8}, repeats
        )
    return {
        "ok": True,
        "cpu_smoke": opts.cpu_smoke,
        "device": "cpu" if opts.cpu_smoke else torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "dtype": str(dtype),
        "tokens": length,
        "vocab": vocab,
        "width": width,
        "repeats": repeats,
        "reference_sha256": REFERENCE,
        "current_sha256": current,
        "cases": cases,
    }


if __name__ == "__main__":
    try:
        print(json.dumps(main(), allow_nan=False))
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}))
        raise SystemExit(1) from exc
