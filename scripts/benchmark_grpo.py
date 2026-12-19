"""Summarize one completed Flash GRPO run or compare matched baseline/candidate directories."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

PHASES = (
    "gen",
    "gen_sample",  # Nested in gen, not additional step time.
    "gen_finalize",
    "old_log_prob",
    "ref",
    "adv",
    "update_actor",
    "update_weights",
    "save_checkpoint",
)


def _number(value, key):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"expected finite number for {key}")
    return value


def _positive_int(value, key):
    if type(value) is not int or value < 1:
        raise ValueError(f"expected positive integer for {key}")
    return value


def _fingerprint(value):
    encoded = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def _workload(metrics, *, vary_rollout_mode):
    notes = metrics["notes"]
    spec = notes["job_spec"]
    if metrics["phase"] != "rl" or notes["backend"] != "verl" or spec["algorithm"] != "grpo":
        raise ValueError("expected a Flash verl GRPO run")
    if notes["resumed"] is not False:
        raise ValueError("resumed attempts do not have a complete step journal")
    train = dict(spec["train"])
    if vary_rollout_mode:
        train.pop("rollout_mode", None)
    prompts = _positive_int(notes["prompts_per_step"], "prompts_per_step")
    group = _positive_int(notes["group_size"], "group_size")
    if prompts * group != _positive_int(notes["generations_per_step"], "generations_per_step"):
        raise ValueError("inconsistent generations_per_step")
    steps = _positive_int(notes["steps"], "steps")
    if steps != _positive_int(metrics["step"], "step"):
        raise ValueError("inconsistent final step")
    for key in ("model_id", "allocated_gpu"):
        if not isinstance(metrics[key], str) or not metrics[key].strip():
            raise ValueError(f"missing {key}")
    if (
        not spec.get("model_revision")
        or not notes["environment"]
        or not train
        or not notes["grpo_recipe"]
    ):
        raise ValueError("missing base revision, environment or training recipe")
    return {
        "model": metrics["model_id"],
        "revision": spec["model_revision"],
        "gpu": metrics["allocated_gpu"],
        "gpu_count": _positive_int(metrics["allocated_gpu_count"], "allocated_gpu_count"),
        "seed": metrics["seed"],
        "steps": steps,
        "prompts_per_step": prompts,
        "group_size": group,
        "completion_cap": _positive_int(notes["max_completion_len"], "max_completion_len"),
        "multi_turn": notes["multi_turn_accounting"] is not None,
        # Match configuration without printing environment IDs, adapter paths or stop sequences.
        "config_sha256": _fingerprint(
            [
                notes["environment"],
                spec.get("environment"),
                notes["retained_prompts"],
                notes["thinking"],
                notes["ppo_max_token_len_per_gpu"],
                notes["vllm_kv_cache_dtype"],
                notes["grpo_recipe"],
                train,
            ]
        ),
    }


def _journal(path, steps):
    rows = []
    with path.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle, 1):
            record = json.loads(line)
            if _positive_int(record["step"], "step") != index or not isinstance(
                record["data"], dict
            ):
                raise ValueError(f"expected contiguous training step {index}")
            row = record["data"]
            if _number(row["timing_s/step"], "timing_s/step") <= 0:
                raise ValueError("step duration must be positive")
            if _number(row["response_length/mean"], "response_length/mean") < 0:
                raise ValueError("negative response length")
            _number(row["critic/rewards/mean"], "critic/rewards/mean")
            rows.append(row)
    if len(rows) != steps:
        raise ValueError(f"journal contains {len(rows)} steps, expected {steps}")
    return rows


def _phase(rows, key):
    samples = [_number(row[key], key) for row in rows if key in row]
    if not samples:
        return None
    if min(samples) < 0:
        raise ValueError(f"negative duration for {key}")
    return {
        "samples": len(samples),
        "median_s": statistics.median(samples),
        "mean_s": statistics.fmean(samples),
    }


def summarize(directory: Path, *, warmup=1, vary_rollout_mode=False):
    metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    workload = _workload(metrics, vary_rollout_mode=vary_rollout_mode)
    if not 0 <= warmup < workload["steps"] - 1:
        raise ValueError("warmup must be nonnegative and leave at least two steps")
    rows = _journal(directory / "step_metrics.jsonl", workload["steps"])[warmup:]
    times = [row["timing_s/step"] for row in rows]
    notes = metrics["notes"]
    lengths = [row["response_length/mean"] for row in rows]
    skips = [
        _number(row["flash/update_skipped"], "flash/update_skipped")
        for row in rows
        if "flash/update_skipped" in row
    ]
    if skips and (len(skips) != len(rows) or not set(skips) <= {0, 1}):
        raise ValueError("invalid or incomplete update_skipped flags")
    # This is completed response throughput across the step window. Async rollouts can
    # overlap training, so dividing by timing_s/gen would not measure decode throughput.
    return {
        "workload": workload,
        "warmup_steps": warmup,
        "measured_steps": len(rows),
        "mean_step_s": statistics.fmean(times),
        "median_step_s": statistics.median(times),
        "p95_step_s": sorted(times)[math.ceil(0.95 * len(times)) - 1],
        "mean_response_tokens": statistics.fmean(lengths),
        "response_tokens_per_step_second": math.fsum(lengths)
        * notes["generations_per_step"]
        / math.fsum(times),
        "mean_reward": statistics.fmean(row["critic/rewards/mean"] for row in rows),
        "skipped_updates": int(sum(skips)) if skips else None,
        "peak_gpu_gb": notes.get("device_peak_gpu_gb"),
        "train_wall_s": _number(metrics["wall_seconds"], "wall_seconds"),
        "phases": {phase: _phase(rows, f"timing_s/{phase}") for phase in PHASES},
    }


def compare(baseline, candidate):
    mismatched = [
        key for key, value in baseline["workload"].items() if candidate["workload"][key] != value
    ]
    if baseline["warmup_steps"] != candidate["warmup_steps"]:
        mismatched.append("warmup_steps")
    if baseline["skipped_updates"] != candidate["skipped_updates"]:
        mismatched.append("skipped_updates")
    if mismatched:
        raise ValueError("unmatched runs: " + ", ".join(mismatched))
    # Equal sample counts can cover different steps. Never impute missing timings as zero.
    phase_deltas = {}
    for phase in PHASES:
        a, b = baseline["phases"][phase], candidate["phases"][phase]
        phase_deltas[phase] = (
            b["mean_s"] - a["mean_s"]
            if a and b and a["samples"] == b["samples"] == baseline["measured_steps"]
            else None
        )
    key = "response_tokens_per_step_second"
    return {
        "mean_step_speedup": baseline["mean_step_s"] / candidate["mean_step_s"],
        "mean_step_delta_s": candidate["mean_step_s"] - baseline["mean_step_s"],
        "phase_mean_delta_s": phase_deltas,
        "response_throughput_ratio": candidate[key] / baseline[key] if baseline[key] else None,
        "reward_delta": candidate["mean_reward"] - baseline["mean_reward"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path, nargs="?")
    parser.add_argument("--warmup", type=int, default=1, help="initial steps excluded in both arms")
    parser.add_argument("--vary-rollout-mode", action="store_true", help="allow scheduler A/Bs")
    parser.add_argument(
        "--max-slowdown-pct",
        type=float,
        help="fail if mean step time rises more than this percentage",
    )
    args = parser.parse_args(argv)
    limit = args.max_slowdown_pct
    if limit is not None and (not args.candidate or not math.isfinite(limit) or limit < 0):
        parser.error("--max-slowdown-pct requires a candidate and a finite nonnegative limit")
    options = {"warmup": args.warmup, "vary_rollout_mode": args.vary_rollout_mode}
    failed = False
    try:
        base = summarize(args.baseline, **options)
        report = {"baseline": base, "vary_rollout_mode": args.vary_rollout_mode}
        if args.candidate:
            candidate = summarize(args.candidate, **options)
            report["candidate"] = candidate
            report["comparison"] = compare(base, candidate)
            if limit is not None:
                failed = candidate["mean_step_s"] > base["mean_step_s"] * (1 + limit / 100)
                report["step_time_regression"] = failed
        print(json.dumps(report, indent=2, allow_nan=False))
    except (KeyError, OSError, TypeError, ValueError, OverflowError) as exc:
        parser.error(f"invalid benchmark input: {exc}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
