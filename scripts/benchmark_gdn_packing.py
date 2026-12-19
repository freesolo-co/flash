"""Time only packed GDN sequence-ID expansion: python -m scripts.benchmark_gdn_packing.

Add --cpu-smoke for untimed parity checks. CUDA event intervals include stream idle
bubbles from host synchronization; they are not a sum of kernel runtimes.
"""

import argparse
import json
import os
import platform
import statistics
import time

import torch

from flash.engine.worker.train.core.child.model import _gdn_seq_idx

# Hold total tokens constant while varying the number and distribution of resets.
SHAPES = {
    "short": [32] * 512,
    "long": [4096] * 4,
    "ragged": [1, 7, 24, 99, 381, 1536, 2048] * 4,
}


def _parent(position_ids, cu_seq_lens):
    """Reference from 95bef359, including the same local import as production."""
    import torch

    lengths = cu_seq_lens.diff()
    return (
        torch.repeat_interleave(
            torch.arange(lengths.numel(), device=position_ids.device, dtype=torch.int32),
            lengths.to(torch.int64),
        )
        .unsqueeze(0)
        .contiguous()
    )


def _measure(inputs, args):
    variants = (("parent", _parent), ("production", _gdn_seq_idx))
    samples = {name: {"wall_us": [], "device_us": []} for name, _ in variants}
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    # Allocate both lazy events and warm both paths outside the measured batches.
    start.record()
    for _ in range(args.warmup):
        for _, fn in variants:
            fn(*inputs)
    end.record()
    end.synchronize()
    for rep in range(args.repetitions):
        for name, fn in variants if rep % 2 == 0 else reversed(variants):
            before = time.perf_counter_ns()
            start.record()
            for _ in range(args.iterations):
                fn(*inputs)
            end.record()
            end.synchronize()
            elapsed = time.perf_counter_ns() - before
            samples[name]["wall_us"].append(elapsed / 1000 / args.iterations)
            samples[name]["device_us"].append(start.elapsed_time(end) * 1000 / args.iterations)
    return {
        name: {key: {"median": statistics.median(xs), "samples": xs} for key, xs in metrics.items()}
        for name, metrics in samples.items()
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-smoke", action="store_true")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repetitions", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=100)
    args = parser.parse_args(argv)
    if args.warmup < 1 or args.iterations < 1 or args.repetitions < 2:
        parser.error("require positive warmup and iterations and at least two repetitions")
    device = "cpu" if args.cpu_smoke else "cuda"
    report = {
        "device": device,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "parent": "95bef359",
        "cases": {},
    }
    if not args.cpu_smoke:
        if not torch.cuda.is_available() or not torch.version.cuda:
            parser.error("CUDA required for timing; use --cpu-smoke for correctness only")
        report.update(
            cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(),
            capability=torch.cuda.get_device_capability(),
            cuda_launch_blocking=os.getenv("CUDA_LAUNCH_BLOCKING"),
            warmup=args.warmup,
            repetitions=args.repetitions,
            iterations=args.iterations,
        )
    for name, lengths in SHAPES.items():
        positions = (
            torch.cat([torch.arange(n, device="cpu") for n in lengths]).view(1, -1).to(device)
        )
        boundaries = (
            torch.tensor([0, *lengths], device="cpu").cumsum(0, dtype=torch.int32).to(device)
        )
        inputs = positions, boundaries
        torch.testing.assert_close(_gdn_seq_idx(*inputs), _parent(*inputs), rtol=0, atol=0)
        case = {"sequences": len(lengths), "tokens": positions.numel(), "parity": True}
        if not args.cpu_smoke:
            case["per_call"] = _measure(inputs, args)
        report["cases"][name] = case
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
