from copy import deepcopy

import pytest

from scripts.bench_spot_custom import REFERENCE
from scripts.bench_spot_models import REVISIONS
from scripts.compare_spot_custom import compare


@pytest.fixture
def pair():
    model = next(iter(REVISIONS))
    ref = {
        "model": model,
        "revision": REVISIONS[model],
        "gpu": "H100",
        "torch": "2.10.0",
        "cuda": "12.8",
        "seed": 42,
        "backend_sha256": REFERENCE,
        "parameter_sha256": "1" * 64,
        "adapter": {"weights_sha256": "2" * 64, "config_sha256": "3" * 64},
        "warmup_updates": 1,
        "inputs_sha256": "a" * 64,
        "initial_parameter_sha256": "b" * 64,
        "warmup": {"loss": 1.5, "grad_norm": 2.0},
        "restore_verified": True,
        "generated_ids": [1, 2],
        "probe_logprobs": [-1.0],
        "steps": [
            {"loss": 1.0, "grad_norm": 2.0, "seconds": s, "tokens": 450, "targets": 2}
            for s in (1, 3)
        ],
    }
    new = deepcopy(ref)
    new["backend_sha256"] = "4" * 64
    new["steps"][1]["seconds"] = 1
    return ref, new


@pytest.mark.parametrize("key", ["inputs_sha256", "initial_parameter_sha256", "warmup"])
def test_unequal_start_or_warmup_disqualifies_result(pair, key):
    pair[1][key] = {"loss": 0.5, "grad_norm": 1.0} if key == "warmup" else "c" * 64
    result = compare(*pair)
    assert result["drift"] == [key]
    assert "speedup" not in result


def test_legacy_reports_are_descriptive_only(pair):
    for report in pair:
        for key in ("inputs_sha256", "initial_parameter_sha256", "warmup"):
            del report[key]
    result = compare(*pair)
    assert "missing initial_parameter_sha256" in result["drift"]
    assert "speedup" not in result


@pytest.fixture
def control(pair):
    repeat = deepcopy(pair[0])
    for i, report in enumerate([*pair, repeat]):
        report.update(run_id=f"{i:032x}", initial_state_sha256="5" * 64)
    return repeat


def test_compare_recomputes_throughput(pair, control):
    pair[1]["input_tokens_s"] = -1
    assert "speedup" not in compare(*pair)
    result = compare(*pair, control=control)
    assert result["speedup"] == 2
    assert result["baseline"]["input_tokens_s"] == 225
    control["steps"][1]["seconds"] = 2
    assert compare(*pair, control=control)["speedup"] == 1.5


def test_reference_drift_disqualifies_identical_candidate_outputs(pair, control):
    control["warmup"]["loss"] += 1e-6
    result = compare(*pair, control=control)
    assert result["drift"] == ["control: warmup"]
    assert "speedup" not in result


@pytest.mark.parametrize(("repeat_s", "candidate_s"), [(3, 2.99), (2, 1.8), (3, 5)])
def test_noise_and_slowdowns_do_not_qualify(pair, control, repeat_s, candidate_s):
    control["steps"][1]["seconds"] = repeat_s
    pair[1]["steps"][1]["seconds"] = candidate_s
    assert "speedup" not in compare(*pair, control=control)


def test_reused_run_or_different_optimizer_snapshot_cannot_pass(pair, control):
    with pytest.raises(ValueError, match="independent"):
        compare(*pair, control=deepcopy(pair[0]))
    pair[1]["initial_state_sha256"] = "6" * 64
    with pytest.raises(ValueError, match="initial optimizer"):
        compare(*pair, control=control)


@pytest.mark.parametrize("field", ["grad_norm", "loss"])
def test_no_claim_on_numerical_drift(pair, field):
    pair[1]["steps"][0][field] += 1e-6
    result = compare(*pair)
    assert result["drift"] == [f"step 1 {field}"]
    assert "speedup" not in result


@pytest.mark.parametrize(
    ("key", "value"),
    [("generated_ids", [1]), ("probe_logprobs", [-2.0]), ("parameter_sha256", "a" * 64)],
)
def test_no_claim_on_output_drift(pair, key, value):
    pair[1][key] = value
    assert "speedup" not in compare(*pair)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("gpu", "H200"),
        ("revision", "main"),
        ("restore_verified", False),
        ("backend_sha256", REFERENCE),
    ],
)
def test_invalid_pairs(pair, key, value):
    pair[1][key] = value
    with pytest.raises(ValueError, match=r"mismatched|expected|unverified|invalid optimizer"):
        compare(*pair)


@pytest.mark.parametrize(("key", "value"), [("tokens", 455), ("seconds", float("nan"))])
def test_invalid_work(pair, key, value):
    pair[1]["steps"][0][key] = value
    with pytest.raises(ValueError, match=r"mismatched|expected|unverified|invalid optimizer"):
        compare(*pair)
