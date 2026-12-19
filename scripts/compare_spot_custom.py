"""Compare Flash custom optimizer reports, withholding speedups on any output drift."""

import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path

from scripts.bench_spot_custom import REFERENCE
from scripts.bench_spot_models import REVISIONS


def number(x):
    return type(x) in (float, int) and math.isfinite(x)


def validate(report):
    if report["revision"] != REVISIONS[report["model"]] or report["seed"] != 42:
        raise ValueError("unexpected model pin or seed")
    if report["restore_verified"] is not True or report["warmup_updates"] != 1:
        raise ValueError("unverified checkpoint or missing warm-up")
    for h in (
        report["backend_sha256"],
        report["parameter_sha256"],
        report["adapter"]["weights_sha256"],
        report["adapter"]["config_sha256"],
    ):
        if not re.fullmatch("[0-9a-f]{64}", h):
            raise ValueError("invalid digest")
    if any(k in report for k in ("inputs_sha256", "initial_parameter_sha256", "warmup")):
        for k in ("inputs_sha256", "initial_parameter_sha256"):
            if not re.fullmatch("[0-9a-f]{64}", report.get(k, "")):
                raise ValueError(f"invalid {k}")
        warmup = report.get("warmup", {})
        if (
            not all(number(warmup.get(k)) for k in ("loss", "grad_norm"))
            or warmup["grad_norm"] <= 0
        ):
            raise ValueError("invalid warmup")
    ids, probe = report["generated_ids"], report["probe_logprobs"]
    if not 1 <= len(ids) <= 16 or not all(type(i) is int and i >= 0 for i in ids):
        raise ValueError("invalid generation")
    if not probe or not all(number(x) for x in probe):
        raise ValueError("invalid probe")
    steps = report["steps"]
    if len(steps) < 2:
        raise ValueError("insufficient measurements")
    for step in steps:
        if (
            not all(number(step[k]) for k in ("loss", "grad_norm", "seconds"))
            or min(step["grad_norm"], step["seconds"]) <= 0
            or any(type(step[k]) is not int for k in ("targets", "tokens"))
            or not 0 < step["targets"] <= step["tokens"] <= 1024
        ):
            raise ValueError("invalid optimizer step")
    return {
        "input_tokens_s": sum(s["tokens"] for s in steps) / sum(s["seconds"] for s in steps),
        "median_step_s": statistics.median(s["seconds"] for s in steps),
    }


def _pair(baseline, candidate, *, repeat):
    rates = [validate(r) for r in (baseline, candidate)]
    if (
        baseline["backend_sha256"] != REFERENCE
        or (candidate["backend_sha256"] == REFERENCE) != repeat
    ):
        raise ValueError("expected 95bef359 for the baseline and control, and a distinct candidate")
    identity = ("model", "revision", "gpu", "torch", "cuda", "seed")
    for key in identity:
        if not baseline[key] or baseline[key] != candidate[key]:
            raise ValueError(f"mismatched {key}")
    drift = [
        k
        for k in ("parameter_sha256", "adapter", "probe_logprobs", "generated_ids")
        if baseline[k] != candidate[k]
    ]
    for key in ("inputs_sha256", "initial_parameter_sha256", "warmup"):
        if key not in baseline or key not in candidate:
            drift.append(f"missing {key}")
        elif baseline[key] != candidate[key]:
            drift.append(key)
    for i, (a, b) in enumerate(zip(baseline["steps"], candidate["steps"], strict=True), 1):
        if (a["tokens"], a["targets"]) != (b["tokens"], b["targets"]):
            raise ValueError(f"mismatched workload at step {i}")
        drift.extend(f"step {i} {k}" for k in ("loss", "grad_norm") if a[k] != b[k])
    result = {k: baseline[k] for k in identity}
    result.update(baseline=rates[0], candidate=rates[1], drift=drift, steps=len(baseline["steps"]))
    return result


def compare(baseline, candidate, *, control=None):
    result = _pair(baseline, candidate, repeat=False)
    if control is None:
        result["screen"] = "no reference repeat"
        return result
    repeat = _pair(baseline, control, repeat=True)
    result["control"] = repeat["candidate"]
    result["drift"].extend(f"control: {key}" for key in repeat["drift"])
    reports = (baseline, control, candidate)
    ids = [r.get("run_id", "") for r in reports]
    if not all(re.fullmatch("[0-9a-f]{32}", i) for i in ids) or len(set(ids)) != 3:
        raise ValueError("expected three independent run IDs")
    states = [r.get("initial_state_sha256", "") for r in reports]
    if not all(re.fullmatch("[0-9a-f]{64}", s) for s in states) or len(set(states)) != 1:
        raise ValueError("expected identical initial optimizer and RNG state")
    if result["drift"]:
        result["screen"] = "numerical or output mismatch"
        return result
    # A screening rule, not a confidence interval. Compare against the faster reference.
    low, high = sorted(result[k]["input_tokens_s"] for k in ("baseline", "control"))
    result["reference_spread"] = high / low - 1
    ratio = result["candidate"]["input_tokens_s"] / high
    if ratio >= 1.05 and ratio > high / low:
        result.update(screen="promising", speedup=ratio)
    else:
        result["screen"] = "below threshold or within reference variation"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--control", type=Path, help="independent reference repeat for screening")
    args = parser.parse_args()
    try:
        result = compare(
            json.loads(args.baseline.read_text()),
            json.loads(args.candidate.read_text()),
            control=json.loads(args.control.read_text()) if args.control else None,
        )
        print(json.dumps(result, allow_nan=False, indent=2))
    except (ValueError, KeyError, OSError, TypeError, OverflowError) as exc:
        parser.error(str(exc))
    return int(bool(result["drift"]))


if __name__ == "__main__":
    sys.exit(main())
