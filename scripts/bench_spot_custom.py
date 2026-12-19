"""Exercise Flash's custom training loop and export a local adapter for bench_spot_serve."""

import argparse
import hashlib
import json
import math
import os
import statistics
import time
from pathlib import Path

from scripts.bench_spot_models import REVISIONS, checkpoint_identity

REFERENCE = "949773e13fcfc3c5382f93621f9a8018d583e9d9f43a1acc1fce70161dd7b123"


def _call(worker, operation, **data):
    return worker.execute(operation, worker.validate(operation, data))


def _examples(worker):
    def encode(text):
        return _call(worker, "encode", text=text)["tokens"]

    # Identical teacher-forced arithmetic tasks; grade only the answer, not the long prefix.
    prefix = encode("Examples: 1 + 2 = 3; 5 + 4 = 9. " * 64)[:448]
    for n in range(8):
        prompt = prefix + encode(f"Question: {n} + 7 =")
        answer = encode(f" {n + 7}")
        yield {
            "tokens": prompt + answer,
            "target_positions": list(range(len(prompt) - 1, len(prompt) + len(answer) - 1)),
        }


def initial_parameters(worker):
    """Use the checkpoint digest convention before any optimizer or timing work."""
    import torch

    digest = hashlib.sha256()
    for name, tensor in sorted(worker.model.named_parameters()):
        if tensor.requires_grad:
            digest.update(name.encode())
            digest.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def restore_start(worker, initial):
    """Use the same local, trusted optimizer and RNG snapshot even on its creating arm."""
    if initial is None:
        _call(worker, "save_checkpoint", name="initial")
        initial = worker.checkpoint_dir / "initial"
    worker.zero_grad()
    metadata = worker.restore_checkpoint(initial)["checkpoint"]
    if metadata["name"] != "initial" or metadata["parameter_sha256"] != initial_parameters(worker):
        raise ValueError("initial checkpoint did not restore the expected trainable parameters")
    with (initial / "state.pt").open("rb") as state:
        return hashlib.file_digest(state, "sha256").hexdigest()


def exercise(worker, steps, synchronize):
    rows = list(_examples(worker))
    inputs = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    initial_sha = initial_parameters(worker)
    probe = rows.pop()
    prompt = probe["tokens"][: probe["target_positions"][0] + 1]

    def score():
        return _call(worker, "forward", data=[probe], top_k=8)["outputs"][0]

    initial = score()
    measured = []
    for i in range(steps + 1):
        row = rows[i % len(rows)]
        count = len(row["target_positions"])
        data = [{**row, "weights": [1 / count] * count}]
        synchronize()
        start = time.perf_counter()
        backward = _call(worker, "forward_backward", data=data)
        update = _call(worker, "optim_step", learning_rate=1e-4)["metrics"]
        synchronize()
        elapsed = time.perf_counter() - start
        loss = backward["metrics"]["surrogate_loss"]
        norm = update["grad_norm"]
        if not math.isfinite(loss) or not math.isfinite(norm) or norm <= 0 or elapsed <= 0:
            raise RuntimeError("invalid optimizer step")
        if not i:  # Record first-step divergence without including cold-start time.
            warmup = {"loss": loss, "grad_norm": norm}
        else:
            measured.append(
                {
                    "seconds": elapsed,
                    "loss": loss,
                    "grad_norm": norm,
                    "tokens": len(row["tokens"]) - 1,
                    "targets": count,
                }
            )
    trained = score()
    if initial["logprobs"] == trained["logprobs"]:
        raise RuntimeError("training did not change probe log probabilities")
    synchronize()
    start = time.perf_counter()
    saved = _call(worker, "save_checkpoint", name="final")["checkpoint"]
    synchronize()
    save_s = time.perf_counter() - start
    # Perturb the live adapter with another update so a no-op restore cannot pass.
    _call(worker, "forward_backward", data=data)
    _call(worker, "optim_step", learning_rate=1e-3)
    if trained == score():
        raise RuntimeError("restore control update did not change the probe")
    _call(worker, "load_checkpoint", name="final")
    if trained != score():
        raise RuntimeError("restored checkpoint does not reproduce probe scores and top-k")
    sequence = _call(worker, "sample", prompt=prompt, max_tokens=16, temperature=0, num_samples=1)[
        "sequences"
    ][0]
    if not sequence["tokens"] or len(sequence["tokens"]) != len(sequence["logprobs"]):
        raise RuntimeError("incomplete post-restore generation")
    return {
        "inputs_sha256": inputs,
        "initial_parameter_sha256": initial_sha,
        "warmup": warmup,
        "warmup_updates": 1,
        "steps": measured,
        "checkpoint_s": save_s,
        "parameter_sha256": saved["parameter_sha256"],
        "restore_verified": True,
        "probe_logprobs": trained["logprobs"],
        "generated_ids": sequence["tokens"],
        "median_step_s": statistics.median(s["seconds"] for s in measured),
        "input_tokens_s": sum(s["tokens"] for s in measured) / sum(s["seconds"] for s in measured),
    }


def run(args):
    # No remote reads, publication or implicit dependency installation on this path.
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    import torch

    from flash.custom import backend
    from flash.custom.placement import per_device_vram_gb

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported(
        including_emulation=False
    ):
        raise RuntimeError("expose exactly one native BF16 GPU")
    need = per_device_vram_gb(args.model, {"lora_rank": 8, "max_context_tokens": 1024}, 1)
    if torch.cuda.mem_get_info()[1] < need * 10**9:
        raise RuntimeError(f"custom training needs at least {need} GB")
    load = backend.load_backend
    source = Path(backend.__file__).read_bytes()
    if args.reference:
        source = args.reference.read_bytes()
        if hashlib.sha256(source).hexdigest() != REFERENCE:
            raise ValueError("expected 95bef359 flash/custom/backend.py")
        namespace = {"__name__": "reference"}
        exec(compile(source, str(args.reference), "exec"), namespace)
        load = namespace["load_backend"]
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    worker = load(
        args.model,
        revision=REVISIONS[args.model],
        lora_rank=8,
        seed=42,
        max_tokens=1024,
        gpu_count=1,
        checkpoint_dir=args.output,
    )
    torch.cuda.synchronize()
    load_s = time.perf_counter() - start
    initial_state = restore_start(worker, args.initial)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    results = exercise(worker, args.steps, torch.cuda.synchronize)
    report = {
        "run_id": os.urandom(16).hex(),
        "initial_state_sha256": initial_state,
        "model": args.model,
        "revision": REVISIONS[args.model],
        "seed": 42,
        "backend_sha256": hashlib.sha256(source).hexdigest(),
        "load_s": load_s,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "adapter": checkpoint_identity(args.output / "final", args.model),
        **results,
    }
    (args.output / "report.json").write_text(json.dumps(report, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=REVISIONS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--reference", type=Path, help="95bef359 backend for the baseline only")
    parser.add_argument(
        "--initial", type=Path, help="trusted initial checkpoint from the first arm"
    )
    opts = parser.parse_args()
    if opts.steps < 2:
        parser.error("require at least two measured steps")
    run(opts)
