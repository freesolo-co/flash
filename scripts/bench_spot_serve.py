"""One offline vLLM process per arm. Compare matching prompt digests and inspect output drift."""

import argparse
import hashlib
import json
import math
import os
import random
import time

REVISIONS = {
    "Qwen/Qwen3.5-0.8B-Base": "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68",
    "Qwen/Qwen3.5-9B-Base": "68c46c4b3498877f3ef123c856ecfde50c39f404",
}
# Unique suffix length, generation length, reusable prefix length.
CASES = {
    "short_decode": (128, 128, 0),
    "long_prefill": (4096, 16, 0),
    "shared_prefix": (32, 64, 4096),
}


def digest(rows):
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def workload(seed, name, batch, repeats):
    tail, decode, shared = CASES[name]
    rng = random.Random(f"{seed}/{name}/{batch}")
    prefix = rng.choices(range(1000, 32000), k=shared)
    seen = set()
    # Prime the shared prefix before the untimed batch at index 0 so it warms the
    # cache-hit path too. A separate RNG keeps the measured prompts unchanged.
    first = -1 if shared else 0
    for index in range(first, repeats + 1):
        source = random.Random(f"{seed}/{name}/{batch}/prime") if index < 0 else rng
        rows = [prefix + source.choices(range(1000, 32000), k=tail) for _ in range(batch)]
        for row in rows:
            key = tuple(row[shared : shared + 16])
            if len(row) != shared + tail or row[:shared] != prefix or key in seen:
                raise ValueError("invalid or reused synthetic prompt")
            seen.add(key)
        yield index, rows, decode


def engine_settings(args):
    return {
        "model": args.model,
        "revision": REVISIONS[args.model],
        "seed": args.seed,
        "dtype": "bfloat16",
        "generation_config": "vllm",
        "max_model_len": 4608,
        "max_num_seqs": max(args.batches),
        "max_num_batched_tokens": 8192,
        "enable_prefix_caching": args.arm == "candidate",
        "gdn_prefill_backend": "triton",  # Avoid the FlashInfer Hopper prefill hang.
        "limit_mm_per_prompt": {"image": 0, "video": 0},
        "gpu_memory_utilization": 0.85,
    }


def start(args):
    # The availability probe can initialize CUDA before vLLM starts EngineCore.
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
    os.environ.setdefault("VLLM_LOGGING_LEVEL", "ERROR")
    import torch
    import vllm

    if vllm.__version__ != "0.23.0" or not torch.cuda.is_available():
        raise RuntimeError("CUDA and stock vLLM 0.23.0 required")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("expose exactly one GPU")
    settings = engine_settings(args)
    llm = vllm.LLM(**settings)
    info = {"settings": settings, "vllm": vllm.__version__, "torch": torch.__version__}
    info.update(gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda)
    cache = llm.llm_engine.vllm_config.cache_config
    info["cache"] = {
        "enable_prefix_caching": cache.enable_prefix_caching,
        "block_size": cache.block_size,
        "num_gpu_blocks": cache.num_gpu_blocks,
        "mamba_cache_mode": cache.mamba_cache_mode,
    }
    if cache.enable_prefix_caching is not settings["enable_prefix_caching"]:
        raise ValueError(f"effective prefix caching differs from {args.arm}: {info['cache']}")

    def generate(rows, decode, shared, *, priming):
        max_hits = shared if args.arm == "candidate" else 0
        min_hits = 1 if max_hits and not priming else 0
        prompts = [{"prompt_token_ids": row} for row in rows]
        params = vllm.SamplingParams(
            temperature=0, ignore_eos=True, max_tokens=decode, detokenize=False
        )
        # Offline generate blocks until the engine returns finished CPU-side token IDs.
        before = time.perf_counter()
        outputs = llm.generate(prompts, sampling_params=params, use_tqdm=False)
        seconds = time.perf_counter() - before
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("invalid wall time")
        completions, cached = [], []
        for index, (row, request) in enumerate(zip(rows, outputs, strict=True)):
            (out,) = request.outputs
            if not request.finished or request.prompt_token_ids != row:
                raise ValueError("unfinished or mismatched request")
            if out.finish_reason != "length" or len(out.token_ids) != decode:
                raise ValueError("unexpected completion length or finish reason")
            completions.append(list(out.token_ids))
            hits = request.num_cached_tokens
            if type(hits) is not int or not min_hits <= hits <= max_hits:
                raise ValueError(
                    f"request {index}: unexpected cached tokens: {hits!r}, "
                    f"expected {min_hits}..{max_hits}, cache={info['cache']}"
                )
            cached.append(hits)
        free, total = torch.cuda.mem_get_info()
        n = len(rows) * decode
        return {
            "seconds": seconds,
            "output_tokens": n,
            "output_tokens_s": n / seconds,
            "logical_tokens_s": (n + sum(map(len, rows))) / seconds,
            "cached_tokens": sum(cached),
            "cached_tokens_by_request": cached,
            "completion_sha256": digest(completions),
            "device_used_bytes_after": total - free,
            "device_total_bytes": total,
        }

    return info, generate


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, exit_on_error=False)
    parser.add_argument("--arm", choices=("baseline", "candidate"))
    parser.add_argument("--model", choices=REVISIONS, default=next(iter(REVISIONS)))
    parser.add_argument("--cpu-smoke", action="store_true")
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 8, 32])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args, unknown = parser.parse_known_args()
    if unknown:
        raise ValueError(f"unknown arguments: {unknown}")
    if not args.cpu_smoke and not args.arm:
        raise ValueError("specify --arm baseline or candidate")
    if (
        len(set(args.batches)) != len(args.batches)
        or not 1 <= min(args.batches) <= max(args.batches) <= 256
    ):
        raise ValueError("batches must be distinct and in [1, 256]")
    if args.repeats < 2 or not 0 <= args.seed < 2**32:
        raise ValueError("require >=2 repeats and uint32 seed")
    return args


def run(args):
    report = {"args": vars(args), "cases": []}
    if not args.cpu_smoke:
        report["engine"], generate = start(args)
    for name, (_, _, shared) in CASES.items():
        for batch in args.batches:
            samples = []
            for i, rows, decode in workload(args.seed, name, batch, args.repeats):
                sample = {"prompt_sha256": digest(rows)}
                if not args.cpu_smoke:
                    # Only the priming batch can mix cold and already cached prefixes.
                    try:
                        sample.update(generate(rows, decode, shared, priming=i < 0))
                    except Exception as exc:
                        raise RuntimeError(
                            f"{args.arm} {name} batch={batch} sample={i}: {exc}"
                        ) from exc
                if i > 0:
                    samples.append(sample)
            report["cases"].append(
                {
                    "name": name,
                    "batch": batch,
                    "prompt_tokens_each": len(rows[0]),
                    "output_tokens_each": decode,
                    "shared_tokens_each": shared,
                    "samples": samples,
                }
            )
    return {"ok": True, **report}


if __name__ == "__main__":
    # Reserve stdout for one JSON record. Native libraries and spawned workers
    # inherit fd 1, so redirect the descriptor rather than just sys.stdout.
    with os.fdopen(os.dup(1), "w") as output:
        try:
            args = parse_args()
            if not args.cpu_smoke:
                os.dup2(2, 1)
            print(json.dumps(run(args), allow_nan=False), file=output, flush=True)
        except Exception as exc:
            error = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            print(json.dumps(error), file=output, flush=True)
            raise SystemExit(1) from None
