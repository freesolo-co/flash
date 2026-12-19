"""Paired, serial text SFT benchmark. Excludes parquet open, warmup and validation.

Pass --reference from git show 95bef359:flash/engine/worker/train/sft/child/dataset.py.
No worker prefetch or optimizer step; the same fixed causal decoder serves both loaders.
"""

import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

CURRENT = Path(__file__).resolve().parents[1] / "flash/engine/worker/train/sft/child/dataset.py"
REFERENCE_SHA256 = "c4f3a3bd2fad14e197ef49af33df94a02de41ac3c4dd11de7dbad819f2add1bf"
VOCAB = 2048


def write_rows(path, count, length):
    import pyarrow as pa
    import pyarrow.parquet as pq

    rng = np.random.default_rng(42)
    sizes = rng.integers(length // 2, length + 1, count)
    sizes[::2] += length  # Guarantee right truncation alongside shorter sequences.
    ids = [rng.integers(1, VOCAB, n) for n in sizes]
    masks = [np.arange(n) >= rng.integers(1, min(n, length) // 2) for n in sizes]
    table = pa.table(
        {
            "input_ids": pa.array(ids, pa.list_(pa.int64())),
            "loss_mask": pa.array([m.astype(np.int8) for m in masks], pa.list_(pa.int8())),
            "images": pa.array([[]] * count, pa.list_(pa.string())),
            "multimodal_inputs": pa.array([b""] * count, pa.large_binary()),
        }
    )
    pq.write_table(table, path, row_group_size=64)
    return rng.permutation(count).tolist()


class Decoder(nn.Module):
    def __init__(self, length):
        super().__init__()
        self.tokens = nn.Embedding(VOCAB, 256)
        self.positions = nn.Embedding(length, 256)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(256, 4, 1024, dropout=0, batch_first=True) for _ in range(2)
        )
        self.head = nn.Linear(256, VOCAB)
        self.register_buffer("causal", torch.ones(length, length, dtype=torch.bool).triu(1))

    def forward(self, ids, positions, mask):
        # Right padding cannot influence earlier targets under causal attention.
        x = self.tokens(ids) + self.positions(positions)
        for layer in self.layers:
            x = layer(x, src_mask=self.causal[: x.size(1), : x.size(1)], is_causal=True)
        logits = self.head(x[:, :-1]).float()
        targets = ids[:, 1:].masked_fill(mask[:, 1:] == 0, -100)
        return nn.functional.cross_entropy(logits.flatten(0, 1), targets.flatten())


def step(dataset, indices, model, device):
    model.zero_grad(set_to_none=True)
    cuda = device == "cuda"
    start = perf_counter() if cuda else 0
    rows = [dataset[i] for i in indices]
    host = tuple(
        pad_sequence([row[k] for row in rows], batch_first=True)
        for k in ("input_ids", "position_ids", "loss_mask")
    )
    prepared = perf_counter() if cuda else 0
    batch = [x.to(device, non_blocking=cuda) for x in host]
    if cuda:
        torch.cuda.synchronize()
    copied = perf_counter() if cuda else 0
    loss = model(*batch)
    loss.backward()
    if cuda:
        torch.cuda.synchronize()
    end = perf_counter() if cuda else 0
    return (rows, host), loss.item(), (prepared - start, copied - prepared, end - start)


def benchmark(args, path):
    reference = args.reference.read_bytes()
    if hashlib.sha256(reference).hexdigest() != REFERENCE_SHA256:
        raise ValueError("expected dataset.py from 95bef359")
    current = CURRENT.read_bytes()
    if current == reference:
        raise ValueError("current dataset.py is identical to reference")
    device = "cpu" if args.cpu_smoke else "cuda"
    if args.cpu_smoke:
        torch.set_num_threads(1)
    elif not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use --cpu-smoke for correctness only")
    torch.manual_seed(42)
    length, steps, size = args.length, args.steps, args.batch_size
    warmup = 0 if args.cpu_smoke else 4
    order = write_rows(path, (steps + warmup) * size, length)
    config = {"max_length": length, "truncation": "right"}
    datasets = {}
    for name, source, filename in (
        ("reference", reference, args.reference),
        ("current", current, CURRENT),
    ):
        namespace = {"__name__": name, "__file__": str(filename)}
        exec(compile(source, str(filename), "exec"), namespace)
        datasets[name] = namespace["FlashTokenizedSFTDataset"](str(path), None, config)
    model = Decoder(length).to(device)
    if not args.cpu_smoke and torch.cuda.is_bf16_supported():
        model.bfloat16()
    totals = {name: np.zeros(3) for name in datasets}
    losses = []
    for i in range(steps + warmup):
        indices = order[i * size : (i + 1) * size]
        pair = {}
        for name in reversed(datasets) if i % 2 else datasets:
            host, loss, timings = step(datasets[name], indices, model, device)
            pair[name] = (host, loss)
            if i >= warmup:
                totals[name] += timings
        a, b = pair["reference"], pair["current"]
        torch.testing.assert_close(a[0], b[0], rtol=0, atol=0)
        if not math.isfinite(a[1]) or a[1] != b[1]:
            raise ValueError(f"invalid or unequal losses at batch {i}: {a[1]}, {b[1]}")
        if i >= warmup:
            losses.append(a[1])
    result = {
        "ok": True,
        "device": device,
        "dtype": str(model.head.weight.dtype),
        "steps": steps,
        "batch_size": size,
        "max_length": length,
        "mean_loss": float(np.mean(losses)),
        "inputs_and_losses_equal": True,
    }
    if not args.cpu_smoke:
        result["gpu"] = torch.cuda.get_device_name()
        result["timing_scope"] = (
            "Mean wall ms per synthetic batch: row loading and padding, synchronized "
            "pageable H2D, tiny decoder forward/backward. No prefetch or optimizer."
        )
        for name, times in totals.items():
            if not np.all(np.isfinite(times) & (times > 0)):
                raise ValueError(f"invalid {name} timings")
            keys = ("host_ms", "h2d_ms", "pipeline_ms")
            result[name] = dict(zip(keys, times * 1000 / steps, strict=True))
        result["pipeline_speedup"] = totals["reference"][2] / totals["current"][2]
    return result


class BenchmarkParser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def main():
    parser = BenchmarkParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--cpu-smoke", action="store_true")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--length", type=int)
    args = parser.parse_args()
    if args.steps is None:
        args.steps = 4 if args.cpu_smoke else 64
    if args.length is None:
        args.length = 64 if args.cpu_smoke else 1024
    if args.steps < 1 or args.batch_size < 1 or args.length < 8:
        raise ValueError("require steps >= 1, batch-size >= 1 and length >= 8")
    with tempfile.TemporaryDirectory() as tmp:
        return benchmark(args, Path(tmp) / "rows.parquet")


if __name__ == "__main__":
    try:
        print(json.dumps(main(), allow_nan=False))
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        raise SystemExit(1) from exc
