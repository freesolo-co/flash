"""Check paired bench_spot_serve reports without importing vLLM or requiring a GPU."""

import argparse
import json
import math
import re
import statistics
from pathlib import Path

from scripts import bench_spot_serve as bench


def _check_run(report, arm):
    args = argparse.Namespace(**report["args"])
    if report["ok"] is not True or args.arm != arm or args.cpu_smoke is not False:
        raise ValueError(f"expected a successful GPU {arm} run")
    if (
        not isinstance(args.batches, list)
        or not args.batches
        or any(type(n) is not int or not 1 <= n <= 256 for n in args.batches)
        or len(set(args.batches)) != len(args.batches)
        or type(args.seed) is not int
        or not 0 <= args.seed < 2**32
        or type(args.repeats) is not int
        or args.repeats < 2
    ):
        raise ValueError("invalid workload parameters")
    if hasattr(args, "adapter") and (
        not isinstance(args.adapter, dict)
        or set(args.adapter) != {"config_sha256", "weights_sha256"}
        or not all(re.fullmatch("[0-9a-f]{64}", v) for v in args.adapter.values())
    ):
        raise ValueError("invalid adapter digests")
    engine = report["engine"]
    if engine["vllm"] != "0.23.0" or any(
        not isinstance(engine[k], str) or not engine[k].strip() for k in ("gpu", "cuda", "torch")
    ):
        raise ValueError("missing or unsupported GPU runtime")
    settings = engine["settings"]
    if settings != bench.engine_settings(args) or settings["enable_prefix_caching"] is not (
        arm == "candidate"
    ):
        raise ValueError(f"unexpected {arm} engine settings")
    cache = engine["cache"]
    if (
        cache["enable_prefix_caching"] is not settings["enable_prefix_caching"]
        or type(cache["block_size"]) is not int
        or cache["block_size"] <= 0
    ):
        raise ValueError("invalid effective cache configuration")
    if len(report["cases"]) != len(bench.CASES) * len(args.batches):
        raise ValueError("incomplete workload matrix")
    return args


def _validate_sample(sample, tokens, prompt_hash, batch, shared):
    if sample["prompt_sha256"] != prompt_hash:
        raise ValueError("prompt does not match generated workload")
    if not re.fullmatch("[0-9a-f]{64}", sample["completion_sha256"]):
        raise ValueError("invalid completion digest")
    if type(sample["output_tokens"]) is not int or sample["output_tokens"] != tokens:
        raise ValueError("incomplete generation")
    cached = sample["cached_tokens"]
    hits = sample["cached_tokens_by_request"]
    if (
        type(cached) is not int
        or not isinstance(hits, list)
        or len(hits) != batch
        or any(type(n) is not int or not int(shared > 0) <= n <= shared for n in hits)
        or sum(hits) != cached
    ):
        raise ValueError("unexpected cache hits")
    seconds = sample["seconds"]
    if type(seconds) not in (float, int) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("invalid duration")


def _case(args, name, batch, base, candidate, limit):
    tail, decode, shared = bench.CASES[name]
    for case in (base, candidate):
        if (
            case["name"] != name
            or case["batch"] != batch
            or case["prompt_tokens_each"] != tail + shared
            or case["output_tokens_each"] != decode
            or case["shared_tokens_each"] != shared
            or len(case["samples"]) != args.repeats
        ):
            raise ValueError(f"unexpected case or sample count for {name}, batch {batch}")
    mismatches = []
    tokens = batch * decode
    for index, rows, _ in bench.workload(args.seed, name, batch, args.repeats):
        if index <= 0:
            continue
        prompt_hash = bench.digest(rows)
        a, b = base["samples"][index - 1], candidate["samples"][index - 1]
        _validate_sample(a, tokens, prompt_hash, batch, 0)
        _validate_sample(b, tokens, prompt_hash, batch, shared)
        if a["completion_sha256"] != b["completion_sha256"]:
            mismatches.append(index)
    # Recompute rates from actual work and elapsed time, not averages of reported rates.
    times = [[s["seconds"] for s in case["samples"]] for case in (base, candidate)]
    before, after = map(math.fsum, times)
    hits = sum(s["cached_tokens"] for s in candidate["samples"])
    return {
        "name": name,
        "batch": batch,
        "baseline_median_s": statistics.median(times[0]),
        "candidate_median_s": statistics.median(times[1]),
        "baseline_output_tokens_s": tokens * args.repeats / before,
        "candidate_output_tokens_s": tokens * args.repeats / after,
        "cached_tokens_per_request": hits / (batch * args.repeats),
        "completion_mismatch_samples": mismatches,
        "speedup": None if mismatches else before / after,
        "regression": limit is not None and after > before * (1 + limit / 100),
    }


def compare(base, candidate, limit=None):
    if limit is not None and (not math.isfinite(limit) or limit < 0):
        raise ValueError("expected a finite nonnegative slowdown limit")
    args = _check_run(base, "baseline")
    other = _check_run(candidate, "candidate")
    if vars(args) | {"arm": "candidate"} != vars(other):
        raise ValueError("workload arguments differ")
    # Hybrid cache mode and allocation may depend on whether caching is enabled.
    for field in ("gpu", "torch", "cuda", "vllm"):
        if base["engine"][field] != candidate["engine"][field]:
            raise ValueError(f"runtime or GPU differs: {field}")
    expected = ((name, n) for name in bench.CASES for n in args.batches)
    results = [
        _case(args, name, n, a, b, limit)
        for (name, n), a, b in zip(expected, base["cases"], candidate["cases"], strict=True)
    ]
    return {
        "ok": not any(r["completion_mismatch_samples"] or r["regression"] for r in results),
        "model": args.model,
        "revision": bench.REVISIONS[args.model],
        "adapter": getattr(args, "adapter", None),
        "gpu": base["engine"]["gpu"],
        "baseline_cache": base["engine"]["cache"],
        "candidate_cache": candidate["engine"]["cache"],
        "repeats": args.repeats,
        "max_slowdown_pct": limit,
        "cases": results,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--max-slowdown-pct", type=float)
    args = parser.parse_args(argv)
    try:
        a, b = (json.loads(p.read_text(encoding="utf-8")) for p in (args.baseline, args.candidate))
        result = compare(a, b, args.max_slowdown_pct)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (AttributeError, KeyError, OSError, OverflowError, TypeError, ValueError) as exc:
        parser.error(f"invalid benchmark input: {exc}")
    return int(not result["ok"])


if __name__ == "__main__":
    raise SystemExit(main())
