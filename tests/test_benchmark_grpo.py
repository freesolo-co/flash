"""Offline comparisons consume the runner's metrics and the worker's full step journal."""

import json

import pytest

from scripts.benchmark_grpo import compare, main, summarize


def _run(path, *, duration=2, gpu="H100", mode=None, skipped=0):
    path.mkdir()
    train = {"lora_rank": 32}
    if mode:
        train["rollout_mode"] = mode
    metrics = {
        "model_id": "model",
        "allocated_gpu": gpu,
        "allocated_gpu_count": 1,
        "phase": "rl",
        "step": 3,
        "seed": 7,
        "wall_seconds": 80,
        "notes": {
            "backend": "verl",
            "steps": 3,
            "resumed": False,
            "prompts_per_step": 16,
            "group_size": 8,
            "generations_per_step": 128,
            "max_completion_len": 1024,
            "multi_turn_accounting": None,
            "environment": "private-environment",
            "retained_prompts": 256,
            "thinking": True,
            "ppo_max_token_len_per_gpu": 8192,
            "vllm_kv_cache_dtype": None,
            "grpo_recipe": {"seed": 7, "temperature": 0.9},
            "job_spec": {"algorithm": "grpo", "model_revision": "rev", "train": train},
        },
    }
    (path / "metrics.json").write_text(json.dumps(metrics))
    rows = [
        {
            "step": step,
            "data": {
                "timing_s/step": seconds,
                "response_length/mean": length,
                "critic/rewards/mean": reward,
                "timing_s/gen": seconds / 2,
                "flash/update_skipped": skipped,
            },
        }
        for step, (seconds, length, reward) in enumerate(
            [(60, 100, 0.9), (duration, 10, 0.2), (duration * 3, 20, 0.4)], 1
        )
    ]
    rows[-1]["data"]["timing_s/save_checkpoint"] = 0.2
    _journal(path, rows)
    return metrics, rows


def _journal(path, rows):
    (path / "step_metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_warmup_weighted_throughput_and_sparse_phases(tmp_path):
    directory = tmp_path / "run"
    _run(directory)
    result = summarize(directory)
    assert result["mean_step_s"] == 4
    assert result["median_step_s"] == 4
    assert result["p95_step_s"] == 6
    assert result["mean_reward"] == pytest.approx(0.3)
    assert result["response_tokens_per_step_second"] == 128 * 30 / 8
    assert result["phases"]["gen"] == {"samples": 2, "median_s": 2, "mean_s": 2}
    assert result["phases"]["update_actor"] is None
    assert result["phases"]["save_checkpoint"] == {"samples": 1, "median_s": 0.2, "mean_s": 0.2}
    assert result["skipped_updates"] == 0
    assert "private-environment" not in json.dumps(result)


def test_phase_deltas_expose_weight_sync_stall_hidden_by_median(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for directory, stall in ((a, 0), (b, 3)):
        _, rows = _run(directory)
        for row in rows:
            row["data"]["timing_s/update_weights"] = 0.25
        rows[-1]["data"]["timing_s/update_weights"] += stall
        rows[-1]["data"]["timing_s/step"] += stall
        _journal(directory, rows)
    base, candidate = summarize(a, warmup=0), summarize(b, warmup=0)
    for arm in (base, candidate):
        assert arm["phases"]["update_weights"]["median_s"] == 0.25
    result = compare(base, candidate)
    assert result["mean_step_delta_s"] == pytest.approx(1)
    assert result["phase_mean_delta_s"]["update_weights"] == 1
    assert result["phase_mean_delta_s"]["gen"] == 0


def test_nested_generation_times_expose_a_shift_without_double_counting(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for directory, end_time in ((a, 0.25), (b, 0.75)):
        _, rows = _run(directory)
        for row in rows:
            data = row["data"]
            data["timing_s/gen_sample"] = data["timing_s/gen"] - end_time
            data["timing_s/gen_finalize"] = end_time
        _journal(directory, rows)
    comparison = compare(summarize(a), summarize(b))
    assert comparison["mean_step_delta_s"] == 0
    phases = comparison["phase_mean_delta_s"]
    assert phases["gen"] == 0
    assert phases["gen_sample"] == -0.5
    assert phases["gen_finalize"] == 0.5


def test_archived_sparse_phase_samples_do_not_imply_a_delta(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for directory, index in ((a, 1), (b, 2)):
        _, rows = _run(directory)
        for row in rows:
            del row["data"]["flash/update_skipped"]
        rows[index]["data"]["timing_s/update_weights"] = index / 10
        _journal(directory, rows)
    result = compare(summarize(a), summarize(b))
    assert result["phase_mean_delta_s"]["update_weights"] is None
    assert result["phase_mean_delta_s"]["ref"] is None


def test_regression_exit_status_and_report(tmp_path, capsys):
    a, b = tmp_path / "a", tmp_path / "b"
    _run(a)
    _run(b, duration=3)
    assert main([str(a), str(b), "--max-slowdown-pct", "10"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["step_time_regression"] is True
    assert report["comparison"]["mean_step_speedup"] == pytest.approx(2 / 3)
    assert main([str(b), str(a), "--max-slowdown-pct", "0"]) == 0
    comparison = json.loads(capsys.readouterr().out)["comparison"]
    assert comparison["mean_step_delta_s"] == -2
    assert comparison["phase_mean_delta_s"]["gen"] == -1
    assert comparison["phase_mean_delta_s"]["update_weights"] is None


def test_scheduler_ab_is_explicit(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    _run(a)
    _run(b, mode="april")
    with pytest.raises(ValueError, match="config_sha256"):
        compare(summarize(a), summarize(b))
    result = compare(summarize(a, vary_rollout_mode=True), summarize(b, vary_rollout_mode=True))
    assert result["mean_step_speedup"] == 1


@pytest.mark.parametrize(
    ("option", "error"), [({"gpu": "H200"}, "gpu"), ({"skipped": 1}, "skipped_updates")]
)
def test_reject_mismatched_runs(tmp_path, option, error):
    a, b = tmp_path / "a", tmp_path / "b"
    _run(a)
    _run(b, **option)
    with pytest.raises(ValueError, match=error):
        compare(summarize(a), summarize(b))


@pytest.mark.parametrize(
    ("case", "error"),
    [
        ("resumed", "resumed attempts"),
        ("duplicate", "contiguous training step"),
        ("truncated", "journal contains"),
        ("zero", "step duration"),
        ("nonfinite", "finite number"),
        ("boolean", "positive integer"),
        ("partial_skips", "update_skipped"),
        ("batch", "generations_per_step"),
    ],
)
def test_reject_invalid_evidence(tmp_path, case, error):
    directory = tmp_path / "run"
    metrics, rows = _run(directory)
    if case == "resumed":
        metrics["notes"]["resumed"] = True
    elif case == "duplicate":
        rows[2]["step"] = 2
    elif case == "truncated":
        rows.pop()
    elif case == "zero":
        rows[1]["data"]["timing_s/step"] = 0
    elif case == "nonfinite":
        rows[2]["data"]["response_length/mean"] = float("nan")
    elif case == "boolean":
        rows[0]["step"] = True
    elif case == "batch":
        metrics["notes"]["generations_per_step"] = 7
    else:
        del rows[1]["data"]["flash/update_skipped"]
    (directory / "metrics.json").write_text(json.dumps(metrics))
    _journal(directory, rows)
    with pytest.raises(ValueError, match=error):
        summarize(directory)
