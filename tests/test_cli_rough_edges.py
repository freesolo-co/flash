"""`train --background` summary, dry-run rows in `runs list`, log noise filtering, SDK install hint."""

from __future__ import annotations

import json
import sys

import pytest

import flash.cli.parsing.main as cli
from flash.cli.commands.ops import runs as run_commands
from flash.cli.commands.ops import train as train_commands
from flash.cli.commands.ops.log_noise import LogNoiseFilter, is_noise
from flash.envs.loading import loader

STATUS = {
    "run_id": "flash-1-abc",
    "state": "queued",
    "estimated_cost_usd": 0.2,
    "expected_cost_usd": 0.07,
    "sha256": "f" * 64,
    "verified": True,
    "submission_id": "sub-1",
}


class _Client:
    def __init__(self, runs=None, logs="", worker=None):
        self.runs = runs or []
        self.logs = logs
        self.worker = worker or {}

    def create_run(self, *_args, **_kwargs):
        return dict(STATUS)

    def list_runs(self):
        return self.runs

    def get_logs(self, run_id, offset=0, archives=True):
        return {"logs": self.logs if offset == 0 else "", "offset": len(self.logs), "state": "done"}

    def get_run(self, run_id):
        return {"run_id": run_id, "state": "done"}

    def get_worker_output(self, run_id):
        return self.worker


@pytest.fixture(autouse=True)
def plain(monkeypatch):
    monkeypatch.setenv("FLASH_STYLE", "0")


def _use(monkeypatch, client):
    monkeypatch.setattr(run_commands, "client_from_config", lambda *a, **k: client)
    monkeypatch.setattr(train_commands, "client_from_config", lambda *a, **k: client)
    monkeypatch.setattr(train_commands, "warn_before_paid_submit", lambda *a, **k: None)


def _config(tmp_path):
    path = tmp_path / "train.toml"
    path.write_text(
        'model = "Qwen/Qwen3.5-9B"\n'
        'project = "11111111-1111-4111-8111-111111111111"\n'
        'algorithm = "sft"\n'
        '[environment]\nid = "owner/project/env"\n'
        "[train]\nepochs = 1\nmax_examples = 2\n"
    )
    return str(path)


# --- a. train --background --------------------------------------------------------------------


def test_background_prints_a_short_summary_not_the_submission_json(monkeypatch, tmp_path, capsys):
    _use(monkeypatch, _Client())
    assert cli.main(["train", _config(tmp_path), "--background"]) == 0
    out = capsys.readouterr().out
    assert "submitted flash-1-abc (state: queued)" in out
    assert "~$0.07 expected, $0.20 estimate" in out
    assert "runs status flash-1-abc" in out
    assert "runs log flash-1-abc --follow" in out
    assert "sha256" not in out
    assert "submission_id" not in out
    assert "{" not in out


def test_background_json_keeps_the_machine_output(monkeypatch, tmp_path, capsys):
    _use(monkeypatch, _Client())
    assert cli.main(["train", _config(tmp_path), "--background", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == STATUS


def test_summary_without_a_typical_quote_shows_the_estimate():
    lines = train_commands._background_summary_lines(
        {"run_id": "r", "state": "queued", "estimated_cost_usd": 1.5}
    )
    assert lines[1] == "cost: $1.50 estimate"


# --- b. dry-run rows ----------------------------------------------------------------------------

RUNS = [
    {"run_id": "flash-real", "state": "done", "spec": {"algorithm": "sft"}, "updated_at": 2},
    {"run_id": "flash-preview", "state": "dry_run", "spec": {"algorithm": "sft"}, "updated_at": 3},
]


def test_runs_list_hides_dry_run_previews_by_default(monkeypatch, capsys):
    _use(monkeypatch, _Client(runs=RUNS))
    assert cli.main(["runs", "list"]) == 0
    captured = capsys.readouterr()
    assert "flash-real" in captured.out
    assert "flash-preview" not in captured.out
    assert "1 dry-run preview(s)" in captured.err
    assert "runs list --all" in captured.err


def test_runs_list_all_includes_them(monkeypatch, capsys):
    _use(monkeypatch, _Client(runs=RUNS))
    assert cli.main(["runs", "list", "--all"]) == 0
    captured = capsys.readouterr()
    assert "flash-preview" in captured.out
    assert "dry-run" not in captured.err


def test_only_dry_runs_reads_as_no_runs_with_the_hint(monkeypatch, capsys):
    _use(monkeypatch, _Client(runs=RUNS[1:]))
    assert cli.main(["runs", "list"]) == 0
    captured = capsys.readouterr()
    assert "no runs yet" in captured.out
    assert "runs list --all" in captured.err


# --- c. log noise -------------------------------------------------------------------------------

NOISE_LINES = [
    "[state-dump] - num pinned objects: 2",
    "[state-dump] Event stats:",
    "Global stats: 991 total (15 active)",
    "Queueing time: mean = 0.08ms, max = 51.32ms, min = 0.00ms, total = 76.81ms",
    "Execution time:  mean = 134.53ms, total = 133322.19ms",
    "Event stats:",
    "\tGCSServer.deadline_timer.metrics_report - 24 total (1 active), Execution time: mean = 0.10ms",
    "\tio_context_monitor_probe - 120 total (0 active), Execution time: mean = 0.00ms",
    "- cumulative published messages: 8",
    (
        "[2026-12-12 08:11:30,219 W 827 4514] (raylet) open_telemetry_metric_recorder.cc:67: "
        "Failed to export metrics to the metrics agent. Result: 1"
    ),
    "[2026-12-12 08:11:30,126 I 827 827] (raylet) node_manager.cc:124: Stop: sending SIGTERM",
    "2026-12-12 08:07:47,637\tINFO agent.py:196 -- Loading DashboardAgentModule: <class 'x'>",
    'HEARTBEAT {"stage": "rl_step", "ts": 1.0, "gpu": {"index": 0}}',
]

KEPT_LINES = [
    "[08:12:02] worker: stage=error_rl attempt=2 error=RuntimeError: verl subprocess exited",
    "[08:08:31] worker: stage=rl_step attempt=2 step=0",
    "[verl] step:2 - actor/pg_loss:-0.0075 - critic/rewards/mean:0.66",
    "Traceback (most recent call last):",
    "RuntimeError: verl subprocess exited with status -9 after reporting no available memory",
    "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB",
    "2026-12-12 08:07:47,639\tWARNING gpu_profile_manager.py:78 -- dynolog is not installed",
    "[2026-12-12 08:11:30,219 E 827 4514] (raylet) worker_pool.cc:1: worker died",
    "attempt=0 failed (oom); retrying on a strictly larger GPU",
    # noise-shaped lines that carry a failure are never hidden
    "[state-dump] - last error: No available memory for the cache blocks",
    "[2026-12-12 08:11:30,126 I 827 827] (raylet) worker exited with exit code -9",
    "2026-12-12 08:07:52,718\tINFO gpu_providers.py:380 -- Failed to retrieve GPU util, error: x",
    'HEARTBEAT {"stage": "error_rl", "error": "RuntimeError"}',
    "[2026-12-12 08:11:30,126 I 827 827] (raylet) Traceback (most recent call last):",
]


@pytest.mark.parametrize("line", NOISE_LINES)
def test_known_noise_is_hidden(line):
    assert is_noise(line)


@pytest.mark.parametrize("line", KEPT_LINES)
def test_errors_stage_lines_and_metrics_are_never_hidden(line):
    assert not is_noise(line)


def test_streamed_pages_split_mid_line_filter_like_the_whole_text():
    text = "\n".join(NOISE_LINES + KEPT_LINES) + "\ntail without newline"
    whole = LogNoiseFilter()
    expected = whole.filter(text)
    streamed = LogNoiseFilter()
    out = "".join(streamed.feed(text[i : i + 37]) for i in range(0, len(text), 37))
    out += streamed.flush()
    assert out == expected
    assert streamed.hidden == whole.hidden == len(NOISE_LINES)
    assert expected.splitlines() == [*KEPT_LINES, "tail without newline"]


def test_runs_log_filters_by_default_and_counts_what_it_hid(monkeypatch, capsys):
    logs = "\n".join(["[08:08:31] worker: stage=rl_step attempt=2 step=0", *NOISE_LINES[:3]]) + "\n"
    worker = {"raylogs_rl.txt": "\n".join([*NOISE_LINES[3:], "Traceback (most recent call last):"])}
    _use(monkeypatch, _Client(logs=logs, worker=worker))
    assert cli.main(["runs", "log", "flash-1"]) == 0
    captured = capsys.readouterr()
    assert "stage=rl_step" in captured.out
    assert "Traceback" in captured.out
    assert "state-dump" not in captured.out
    assert "HEARTBEAT" not in captured.out
    assert f"hid {len(NOISE_LINES)} lines" in captured.err
    assert "runs log flash-1 --raw" in captured.err


def test_runs_log_raw_prints_everything(monkeypatch, capsys):
    logs = "\n".join(NOISE_LINES) + "\n"
    _use(monkeypatch, _Client(logs=logs))
    assert cli.main(["runs", "log", "flash-1", "--raw"]) == 0
    captured = capsys.readouterr()
    assert captured.out == logs
    assert "hid" not in captured.err


def test_runs_log_follow_filters_too(monkeypatch, capsys):
    logs = "\n".join(["worker: stage=rl_step step=1", *NOISE_LINES]) + "\n"
    _use(monkeypatch, _Client(logs=logs))
    assert cli.main(["runs", "log", "flash-1", "--follow"]) == 0
    captured = capsys.readouterr()
    assert "stage=rl_step" in captured.out
    assert "state-dump" not in captured.out
    assert f"hid {len(NOISE_LINES)} lines" in captured.err


# --- d. freesolo SDK install hint --------------------------------------------------------------


@pytest.mark.parametrize(
    ("exe", "command"),
    [
        (
            "/home/u/.local/share/uv/tools/freesolo-flash/bin/python",
            "uv tool install 'freesolo-flash[env]' --force",
        ),
        (
            "/home/u/.local/share/pipx/venvs/freesolo-flash/bin/python",
            "pipx install --force 'freesolo-flash[env]'",
        ),
        (
            "/work/my env/.venv/bin/python",
            (
                "uv pip install --python '/work/my env/.venv/bin/python' freesolo "
                "(or '/work/my env/.venv/bin/python' -m pip install freesolo)"
            ),
        ),
    ],
)
def test_sdk_install_command_targets_the_running_interpreter(monkeypatch, exe, command):
    from flash._internal import channel

    monkeypatch.setattr(channel, "_on_windows", lambda: False)
    assert loader.sdk_install_command(exe) == command


def test_missing_sdk_names_the_install_command_for_this_interpreter(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def missing(name, *args, **kwargs):
        if name.startswith("freesolo"):
            raise ModuleNotFoundError("No module named 'freesolo'", name="freesolo")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing)
    with pytest.raises(ImportError) as excinfo:
        loader._import_freesolo_environment_tools()
    message = str(excinfo.value)
    assert "is not installed" in message
    assert sys.executable in message
    assert "freesolo" in loader.sdk_install_command()
    assert loader.sdk_install_command() in message


def test_env_extra_declares_the_sdk_and_the_base_install_stays_empty():
    import tomllib
    from pathlib import Path

    project = tomllib.loads((Path(__file__).parent.parent / "pyproject.toml").read_text())
    assert project["project"]["dependencies"] == []
    assert any(
        dep.startswith("freesolo>=") for dep in project["project"]["optional-dependencies"]["env"]
    )


@pytest.mark.parametrize(
    "line",
    [
        "HEARTBEAT upload failed for rl_step",
        "HEARTBEAT upload-lock busy >30s; skipping commit for rl_step",
    ],
)
def test_heartbeat_upload_diagnostics_are_kept(line):
    assert not is_noise(line)


def test_tagged_heartbeat_json_is_noise():
    assert is_noise('HEARTBEAT [superseded attempt=0; current attempt=1] {"stage":"rl_step"}')


@pytest.mark.parametrize("extra", [[], ["--cost"]])
def test_json_without_background_or_dry_run_is_refused_before_submitting(
    monkeypatch, tmp_path, capsys, extra
):
    client = _Client()
    calls = []
    monkeypatch.setattr(client, "create_run", lambda *a, **k: calls.append(a) or dict(STATUS))
    _use(monkeypatch, client)
    assert cli.main(["train", _config(tmp_path), "--json", *extra]) == 2
    assert calls == []
    assert "--json applies only with --background or --dry-run" in capsys.readouterr().err
