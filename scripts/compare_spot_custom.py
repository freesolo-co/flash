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


def compare(baseline, candidate):
    rates = [validate(r) for r in (baseline, candidate)]
    if baseline["backend_sha256"] != REFERENCE or candidate["backend_sha256"] == REFERENCE:
        raise ValueError("expected 95bef359 followed by a distinct candidate")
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
    if not drift:
        result["speedup"] = rates[1]["input_tokens_s"] / rates[0]["input_tokens_s"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    try:
        result = compare(*(json.loads(p.read_text()) for p in (args.baseline, args.candidate)))
        print(json.dumps(result, allow_nan=False, indent=2))
    except (ValueError, KeyError, OSError, TypeError, OverflowError) as exc:
        parser.error(str(exc))
    return int(bool(result["drift"]))


if __name__ == "__main__":
    sys.exit(main())
