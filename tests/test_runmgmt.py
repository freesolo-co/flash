"""Tests for run-management helpers (runs/cost/cancel) — no GPU/network."""

from __future__ import annotations

import json
import multiprocessing
import tempfile
import types

import pytest

import flash.engine.worker.entry.worker as worker_entry
import flash.runner.accounting.artifacts as runner_artifacts
import flash.runner.accounting.costs as runner_costs
import flash.runner.lifecycle.attempts as runner_attempts
import flash.runner.lifecycle.cleanup as runner_cleanup
import flash.runner.lifecycle.deadlines as runner_deadlines
import flash.runner.lifecycle.preparation as runner_preparation
import flash.runner.lifecycle.reporting as runner_reporting
import flash.runner.lifecycle.state as runner_state
import flash.runner.lifecycle.status as runner_status
import flash.runner.lifecycle.submit as runner_submit
import flash.runner.supervise.attach as runner_attach
import flash.runner.supervise.deploy as runner_deploy
import flash.runner.supervise.errors as runner_errors
import flash.runner.supervise.lifecycle as runner_lifecycle
import flash.runner.supervise.recovery as runner_recovery
from flash.providers._lifecycle.net import worker as provider_worker
from tests._helpers.modal import modal_remote as _complete_modal_remote
from tests._helpers.runner import provisioned_status
from tests._helpers.source_snapshot import valid_source_snapshot


def _modal_remote(instance_id="sb-worker", job_id=None, *, attempt=0, started_ts=1.0, **extra):
    extra.setdefault("launch_claim_token", f"claim-{attempt}")
    return _complete_modal_remote(instance_id, attempt, started_ts, **extra)


_SOURCE_SNAPSHOT = valid_source_snapshot()
_RETIRED_MODELS = ("Qwen/Qwen3.5-2B", "Qwen/Qwen3.6-27B")


def _hold_launch_claim(runs_dir: str, run_id: str, claim_queue, exit_event) -> None:
    import flash.runner.lifecycle.attempts as attempts
    import flash.runner.lifecycle.state as state

    state.RUNS_DIR = runs_dir
    claim = attempts.reserve_verified_attempt_launch(run_id)
    claim_queue.put(claim.to_dict() if claim is not None else None)
    exit_event.wait(timeout=30)


def _cleanup_remote(remote):
    return {key: value for key, value in remote.items() if key != "launch_claim_token"}


@pytest.mark.parametrize("retired_model", _RETIRED_MODELS)
def test_historical_removed_model_status_remains_listable(monkeypatch, tmp_path, retired_model):
    from flash.core.spec import JobSpec

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path))
    spec = JobSpec(run_id="historical", model="Qwen/Qwen3.5-9B", algorithm="sft")
    runner_state._save_status(
        runner_state.RunStatus(run_id=spec.run_id, state="done", spec=spec.to_dict())
    )
    path = runner_state.runs_file_path(spec.run_id, ".json")
    with open(path, encoding="utf-8") as handle:
        stored = json.load(handle)
    stored["spec"]["model"] = retired_model
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(stored, handle)

    assert runner_status.list_run_ids() == [spec.run_id]
    assert runner_status.list_runs()[0].spec["model"] == retired_model
    assert runner_status.get_status(spec.run_id).spec["model"] == retired_model


def test_background_run_redacts_private_exception_content(monkeypatch, caplog):
    import logging
    from types import SimpleNamespace

    from flash.core.spec import JobSpec

    spec = JobSpec(run_id="background-private", model="Qwen/Qwen3.5-9B", algorithm="sft")
    updates = []

    def fail_run(_spec):
        raise RuntimeError("private provider response")

    monkeypatch.setattr(runner_lifecycle, "_run_job", fail_run)
    monkeypatch.setattr(
        runner_status, "get_status", lambda _run_id: SimpleNamespace(state="running")
    )
    monkeypatch.setattr(
        runner_status,
        "_update",
        lambda run_id, state, **kwargs: updates.append((run_id, state, kwargs)),
    )

    with caplog.at_level(logging.WARNING):
        runner_lifecycle._run_job_background(spec)

    assert updates == [
        (
            spec.run_id,
            "failed",
            {"error": "RuntimeError: background run failed"},
        )
    ]
    assert "private provider response" not in caplog.text
    assert "RuntimeError: background run failed" in caplog.text


def test_list_and_cancel(monkeypatch):
    with tempfile.TemporaryDirectory() as tmp:
        # fixed constant; redirect to tmp via monkeypatch so it's restored after the test.
        monkeypatch.setattr(runner_state, "RUNS_DIR", tmp)
        from flash.core.spec import JobSpec, TrainSpec

        # two dry-run records
        for rid in ("a", "b"):
            runner_submit.submit_job(
                JobSpec(
                    run_id=rid,
                    model="Qwen/Qwen3.5-9B",
                    algorithm="grpo",
                    train=TrainSpec(max_examples=8),
                ),
                dry_run=True,
            )
        runs = {r.run_id for r in runner_status.list_runs()}
        assert {"a", "b"} <= runs

        # cancel a non-terminal run (force it to a running-ish state first; go through
        # _save_status, not _update, since _update now refuses to resurrect a terminal
        # state like the submitted dry_run).
        running = runner_status.get_status("a")
        running.state = "running"
        runner_state._save_status(running)
        status = runner_deploy.cancel_run("a")
        assert status.state == "cancelled"

        # cancelling a terminal run is a no-op
        same = runner_deploy.cancel_run("b")  # b is dry_run (terminal-ish)
        assert same.state in {"dry_run", "cancelled"}


def test_get_status_tolerates_stale_unknown_keys(monkeypatch):
    # A status JSON written by an OLDER control plane can carry a since-removed field (e.g.
    # `resume_seed_index` from the pre-#317 multi-seed era); `~/.flash/runs/*.json` is never GC'd,
    # so those files persist across an upgrade. get_status/list_runs must drop unknown keys rather
    # than 500 (a strict RunStatus(**d) would TypeError, and callers catch only FileNotFoundError).
    import json
    import os

    with tempfile.TemporaryDirectory() as tmp:
        monkeypatch.setattr(runner_state, "RUNS_DIR", tmp)
        stale = {
            "run_id": "old",
            "state": "done",
            "spec": {},
            "cost_usd": 2.0,
            "resume_seed_index": 3,  # removed field
            "totally_unknown_future_key": "x",  # forward-compat unknown field
        }
        os.makedirs(tmp, exist_ok=True)
        with open(runner_state.runs_file_path("old", ".json"), "w") as f:
            json.dump(stale, f)

        s = runner_status.get_status("old")
        assert s.run_id == "old"
        assert s.state == "done"
        assert s.cost_usd == 2.0
        assert not hasattr(s, "resume_seed_index")
        assert "old" in {r.run_id for r in runner_status.list_runs()}


def test_submit_job_persists_the_quote_without_billing_it(monkeypatch, tmp_path):
    from flash.core.spec import GpuSpec, JobSpec, TrainSpec
    from flash.cost.currency import usd_amount
    from flash.cost.spec import estimate_for_spec

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setattr(runner_artifacts, "_pin_env_sha_with_reason", lambda spec: (spec, ""))
    monkeypatch.setattr(
        provider_worker, "publish_source_snapshot", lambda _repo=None: _SOURCE_SNAPSHOT
    )

    seen: dict[str, float] = {}

    def fake_run(spec, runtime_secrets=None):
        status = runner_status.get_status(spec.run_id)
        priced_spec = JobSpec.from_dict(status.spec)
        seen["estimate"] = float(status.estimated_cost_usd)
        seen["expected"] = usd_amount(estimate_for_spec(priced_spec).total_usd)
        runner_status._update(
            spec.run_id,
            "done",
            cost_usd=runner_costs._status_estimated_charge(status, priced_spec, fallback=0.01),
        )

    monkeypatch.setattr(runner_lifecycle, "_run_job", fake_run)

    status = runner_submit.submit_job(
        JobSpec(
            run_id="quoted",
            model="Qwen/Qwen3.5-9B",
            algorithm="grpo",
            train=TrainSpec(epochs=1, max_examples=2),
            gpu=GpuSpec(type=""),
        )
    )

    assert seen["estimate"] == pytest.approx(seen["expected"])
    assert status.estimated_cost_usd == pytest.approx(seen["expected"])
    # the quote is an estimate; completion charges metered training time (here no meter was
    # reported, so the measured fallback), never the quote.
    assert status.cost_usd == pytest.approx(0.01)
    raw = runner_status._load_status_json(status.run_id)
    assert raw[runner_state._RUN_DEADLINE_AT_KEY] == pytest.approx(
        status.created_at + JobSpec.from_dict(status.spec).gpu.max_wall_seconds
    )
    assert raw[runner_state._NEXT_ATTEMPT_KEY] == 0


def test_missing_persisted_run_deadline_is_rejected(monkeypatch, tmp_path):
    import os

    from flash.core.spec import GpuSpec, JobSpec

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(
        run_id="missing-deadline",
        model="Qwen/Qwen3.5-9B",
        algorithm="sft",
        gpu=GpuSpec(max_wall_seconds=900),
    )
    runner_state._save_status(
        runner_state.RunStatus(
            run_id=spec.run_id,
            state="running",
            spec=spec.to_dict(),
            created_at=123.0,
        )
    )
    path = runner_state.runs_file_path(spec.run_id, ".json")
    raw = runner_status._load_status_json(spec.run_id)
    raw.pop(runner_state._RUN_DEADLINE_AT_KEY)
    with open(path, "w") as file:
        json.dump(raw, file)
    assert os.path.exists(path)

    with pytest.raises(RuntimeError, match="persisted run wall deadline is missing"):
        runner_deadlines._load_run_deadline_at(spec.run_id)


@pytest.mark.parametrize(
    "unsafe_now",
    [True, 0.0, -1.0, float("nan"), float("inf"), float("-inf"), "1000"],
)
def test_remaining_run_wall_seconds_rejects_unsafe_current_clock(monkeypatch, tmp_path, unsafe_now):
    from flash.core.spec import GpuSpec, JobSpec

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(
        run_id="unsafe-current-clock",
        model="Qwen/Qwen3.5-9B",
        gpu=GpuSpec(max_wall_seconds=900),
    )
    runner_state._save_status(
        runner_state.RunStatus(
            run_id=spec.run_id,
            state="running",
            spec=spec.to_dict(),
            created_at=123.0,
        ),
        _run_deadline_at=1023.0,
    )

    with pytest.raises(ValueError, match="current clock is invalid"):
        runner_deadlines._remaining_run_wall_seconds(spec.run_id, now=unsafe_now)


def test_persisted_run_deadline_must_match_canonical_value(monkeypatch, tmp_path):
    from flash.core.spec import GpuSpec, JobSpec

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(
        run_id="mismatched-deadline",
        model="Qwen/Qwen3.5-9B",
        algorithm="sft",
        gpu=GpuSpec(max_wall_seconds=900),
    )
    runner_state._save_status(
        runner_state.RunStatus(
            run_id=spec.run_id,
            state="running",
            spec=spec.to_dict(),
            created_at=123.0,
        ),
        _run_deadline_at=1024.0,
    )

    with pytest.raises(RuntimeError, match="does not match canonical"):
        runner_deadlines._load_run_deadline_at(spec.run_id)


@pytest.mark.parametrize("deadline", [0, -1, float("nan"), float("inf"), float("-inf")])
def test_persisted_run_deadline_rejects_nonpositive_or_nonfinite_values(
    monkeypatch, tmp_path, deadline
):
    from flash.core.spec import JobSpec

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(run_id="invalid-deadline", model="Qwen/Qwen3.5-9B", algorithm="sft")
    runner_state._save_status(
        runner_state.RunStatus(run_id=spec.run_id, state="running", spec=spec.to_dict()),
        _run_deadline_at=deadline,
    )

    with pytest.raises(RuntimeError, match="run wall deadline is invalid"):
        runner_deadlines._load_run_deadline_at(spec.run_id)


@pytest.mark.parametrize("created_at", [0, -1, float("nan"), float("inf"), float("-inf")])
def test_status_save_rejects_invalid_creation_time(monkeypatch, tmp_path, created_at):
    from flash.core.spec import JobSpec

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(run_id="invalid-legacy-deadline", model="Qwen/Qwen3.5-4B", algorithm="sft")
    with pytest.raises(RuntimeError, match="run wall deadline is invalid"):
        runner_state._save_status(
            runner_state.RunStatus(
                run_id=spec.run_id,
                state="running",
                spec=spec.to_dict(),
                created_at=created_at,
            )
        )


def test_record_heartbeat_updates_status_without_state_change(monkeypatch):
    with tempfile.TemporaryDirectory() as tmp:
        monkeypatch.setattr(runner_state, "RUNS_DIR", tmp)
        from flash.core.spec import EnvironmentSpec, JobSpec, TrainSpec
        from tests._helpers.profile import satisfy_sft_profile

        spec = JobSpec(
            run_id="hb",
            model="Qwen/Qwen3.5-9B",
            algorithm="sft",
            environment=EnvironmentSpec(id="team/example"),
            train=TrainSpec(max_examples=8),
        )
        status = runner_submit.submit_job(satisfy_sft_profile(monkeypatch, spec), dry_run=True)
        status.state = "running"
        runner_state._save_status(status)

        runner_status.record_heartbeat(
            "hb",
            {
                "stage": "sft_step",
                "step": 20,
                "ts": 123.0,
                "gpu": {
                    "device_name": "L40S",
                    "gpu_util_pct": 94,
                    "memory_used_gb": 19.5,
                    "processes": [{"pid": 42, "process_name": "python", "used_memory_gb": 19.0}],
                },
            },
        )

        out = runner_status.get_status("hb")
        assert out.state == "running"
        assert out.last_heartbeat["stage"] == "sft_step"
        assert out.last_heartbeat["step"] == 20
        assert out.gpu_status["device_name"] == "L40S"
        assert out.gpu_status["gpu_util_pct"] == 94


def test_an_error_heartbeat_carries_gpu_diagnostics_through_to_status(monkeypatch):
    """The failure heartbeat must spell its diagnostics `gpu`, the key the consumer reads.

    a wrong spelling loses the FAILURE's own diagnostics -- the memory figure that says whether an
    oom was the cause -- and leaves `gpu_status` showing the last healthy sample instead, which
    reads as if nothing was wrong. every other producer already spells it `gpu`.
    """
    import inspect
    import tempfile as _tempfile

    # the producer half: the error path must not reintroduce a spelling the consumer ignores.
    assert "diag=gpu_diagnostics()" not in inspect.getsource(worker_entry)

    with _tempfile.TemporaryDirectory() as tmp:
        monkeypatch.setattr(runner_state, "RUNS_DIR", tmp)
        from flash.core.spec import EnvironmentSpec, JobSpec, TrainSpec
        from tests._helpers.profile import satisfy_sft_profile

        spec = JobSpec(
            run_id="hb-oom",
            model="Qwen/Qwen3.5-9B",
            algorithm="sft",
            environment=EnvironmentSpec(id="team/example"),
            train=TrainSpec(max_examples=8),
        )
        status = runner_submit.submit_job(satisfy_sft_profile(monkeypatch, spec), dry_run=True)
        status.state = "running"
        runner_state._save_status(status)

        runner_status.record_heartbeat(
            "hb-oom",
            {"stage": "sft_step", "step": 20, "gpu": {"device_name": "B200", "gpu_util_pct": 99}},
        )
        # the consumer half: the failure heartbeat's own diagnostics must survive, and must not be
        # replaced by None just because the run is now failing.
        runner_status.record_heartbeat(
            "hb-oom",
            {
                "stage": "error_sft",
                "oom": True,
                "gpu": {"device_name": "B200", "memory_used_gb": 179.4},
            },
        )

        out = runner_status.get_status("hb-oom")
        assert out.gpu_status is not None, "the oom heartbeat cleared the gpu snapshot"
        assert out.gpu_status["memory_used_gb"] == 179.4


def test_a_heartbeat_without_gpu_keeps_the_attempts_snapshot(monkeypatch):
    """Only 8 of the ~51 heartbeat producers send `gpu`; the rest must not blank the snapshot.

    the periodic liveness tick samples the card, but a checkpoint upload can run for minutes
    between two of them, and every heartbeat in that window omits `gpu`. assigning it
    unconditionally made `flash runs status` and the `gpuStatus` API field report no GPU for a
    healthy running job -- and the longer the upload, the longer the blank.

    a NEW attempt still starts clean: it is a different card, so carrying the old one forward would
    describe hardware this attempt never touched.
    """
    import tempfile as _tempfile

    with _tempfile.TemporaryDirectory() as tmp:
        monkeypatch.setattr(runner_state, "RUNS_DIR", tmp)
        from flash.core.spec import EnvironmentSpec, JobSpec, TrainSpec
        from tests._helpers.profile import satisfy_sft_profile

        spec = JobSpec(
            run_id="hb-carry",
            model="Qwen/Qwen3.5-9B",
            algorithm="sft",
            environment=EnvironmentSpec(id="team/example"),
            train=TrainSpec(max_examples=8),
        )
        status = runner_submit.submit_job(satisfy_sft_profile(monkeypatch, spec), dry_run=True)
        status.state = "running"
        runner_state._save_status(status)

        runner_status.record_heartbeat(
            "hb-carry",
            {"stage": "sft_step", "attempt": 1, "gpu": {"device_name": "B200", "gpu_util_pct": 91}},
        )
        # the long silent stretch: a checkpoint upload, which sends no gpu sample at all.
        runner_status.record_heartbeat("hb-carry", {"stage": "checkpoint_uploading", "attempt": 1})

        out = runner_status.get_status("hb-carry")
        assert out.gpu_status is not None, "a checkpoint heartbeat blanked the gpu snapshot"
        assert out.gpu_status["device_name"] == "B200"
        assert out.gpu_status["gpu_util_pct"] == 91

        # a retry is a different card; nothing from attempt 1 may describe it.
        runner_status.record_heartbeat("hb-carry", {"stage": "boot", "attempt": 2})
        assert runner_status.get_status("hb-carry").gpu_status is None, (
            "attempt 2 inherited attempt 1's gpu snapshot"
        )


def test_status_sanitizer_preserves_metric_backlog_and_bounds_other_lists():

    metrics = [{"step": step, "reward": step / 1025} for step in range(1025)]
    sanitized = runner_status._sanitize_status_value(
        {"metrics_last": metrics, "other": list(range(32))}
    )

    assert len(sanitized["metrics_last"]) == 1024
    assert sanitized["metrics_last"][0]["step"] == 1
    assert sanitized["metrics_last"][-1]["step"] == 1024
    assert sanitized["other"] == list(range(16))


def test_record_heartbeat_persists_finalize_liveness_ping_with_step(monkeypatch):
    """The finalize-phase daemon pings (liveness=True, stage sft_finalizing, step stamped) must
    land in status.last_heartbeat intact: cancel billing reads .step from the freshest persisted
    heartbeat, and the CLI reads .stage/.ts/.liveness for the status panel."""
    with tempfile.TemporaryDirectory() as tmp:
        monkeypatch.setattr(runner_state, "RUNS_DIR", tmp)
        from flash.core.spec import EnvironmentSpec, JobSpec, TrainSpec
        from tests._helpers.profile import satisfy_sft_profile

        spec = JobSpec(
            run_id="hbf",
            model="Qwen/Qwen3.5-9B",
            algorithm="sft",
            environment=EnvironmentSpec(id="team/example"),
            train=TrainSpec(max_examples=8),
        )
        status = runner_submit.submit_job(satisfy_sft_profile(monkeypatch, spec), dry_run=True)
        status.state = "running"
        runner_state._save_status(status)

        runner_status.record_heartbeat(
            "hbf",
            {"stage": "sft_finalizing", "step": 126, "ts": 123.0, "liveness": True},
        )
        out = runner_status.get_status("hbf")
        assert out.last_heartbeat["stage"] == "sft_finalizing"
        assert out.last_heartbeat["step"] == 126
        assert out.last_heartbeat["liveness"] is True
        assert runner_costs.actual_steps_run(out) == 126, (
            "a cancel during finalize must bill the actual steps trained"
        )


def test_finished_at_frozen_at_terminal_survives_later_updated_at_bumps(monkeypatch):
    """finished_at freezes the training-teardown time on the FIRST terminal transition and is NOT
    moved by later heartbeat or deployment updates, so the training end time remains accurate."""
    with tempfile.TemporaryDirectory() as tmp:
        monkeypatch.setattr(runner_state, "RUNS_DIR", tmp)
        from flash.core.spec import JobSpec, TrainSpec

        runner_submit.submit_job(
            JobSpec(
                run_id="fa",
                model="Qwen/Qwen3.5-9B",
                algorithm="grpo",
                train=TrainSpec(max_examples=8),
            ),
            dry_run=True,
        )
        s = runner_status.get_status("fa")
        s.state = "running"
        s.finished_at = None  # dry_run created via direct state set, never stamped finished_at
        runner_state._save_status(s)

        # first terminal transition stamps finished_at to the teardown time
        assert runner_status._update("fa", "done", cost_usd=1.0) is True
        done = runner_status.get_status("fa")
        assert done.finished_at is not None
        teardown = done.finished_at
        assert teardown == done.updated_at

        # a later updated_at bump (a late heartbeat after terminal) must NOT move finished_at
        runner_status.record_heartbeat("fa", {"stage": "rl", "step": 1, "ts": 123.0})
        bumped = runner_status.get_status("fa")
        assert bumped.updated_at >= done.updated_at
        assert bumped.finished_at == teardown

        # a same-state terminal re-write (e.g. terminal cost fields) keeps the original too
        runner_status._update("fa", "done", cost_usd=2.0)
        assert runner_status.get_status("fa").finished_at == teardown


def test_persist_metrics_unstamped_zero_uses_wall_projection(monkeypatch):
    import json
    import os

    with tempfile.TemporaryDirectory() as tmp:
        monkeypatch.setattr(runner_state, "RESULTS_DIR", tmp)
        monkeypatch.setattr(runner_costs, "_gpu_rate", lambda gpu, provider="": 3600.0)
        from flash.core.spec import JobSpec

        spec = JobSpec(run_id="r0", model="Qwen/Qwen3.5-9B", algorithm="grpo")
        # No provider stamped the field, so this zero is a placeholder: use wall pricing.
        metrics = {
            "cost_usd": 0.0,
            "wall_seconds": 1.0,
        }
        out = runner_status._persist_metrics(spec, metrics)
        assert out == 1.0
        with open(os.path.join(runner_state.artifacts_dir(spec), "metrics.json")) as f:
            on_disk = json.load(f)
        assert on_disk["cost_usd"] == 1.0
        assert on_disk["notes"]["provider"] == "unknown"


@pytest.mark.parametrize("provider", ["modal"])
@pytest.mark.parametrize("stamped", [0.0, "0.0", 0, "0"])
def test_persist_metrics_keeps_provider_authoritative_zero(monkeypatch, provider, stamped):
    """Lambda and Vast stamp cost themselves, so their zero is settled, not missing.

    A run torn down before it billed legitimately prices at zero. Re-deriving it from the wall rate
    would invent a charge the provider never made.
    """
    import json
    import os

    with tempfile.TemporaryDirectory() as tmp:
        monkeypatch.setattr(runner_state, "RESULTS_DIR", tmp)
        monkeypatch.setattr(runner_costs, "_gpu_rate", lambda gpu, provider="": 3600.0)
        from flash.core.spec import JobSpec

        spec = JobSpec(run_id=f"r-{provider}-zero", model="Qwen/Qwen3.5-9B", algorithm="grpo")
        out = runner_status._persist_metrics(
            spec,
            {
                "cost_usd": stamped,
                "wall_seconds": 1.0,
                "allocated_gpu": "L40S",
                "allocated_provider": provider,
            },
        )
        assert out == 0.0
        with open(os.path.join(runner_state.artifacts_dir(spec), "metrics.json")) as f:
            on_disk = json.load(f)
        assert on_disk["cost_usd"] == 0.0


def test_persist_metrics_normalizes_a_string_cost(monkeypatch):
    """A provider-stamped cost can arrive as a JSON string; it is still authoritative."""
    import json
    import os

    with tempfile.TemporaryDirectory() as tmp:
        monkeypatch.setattr(runner_state, "RESULTS_DIR", tmp)
        monkeypatch.setattr(runner_costs, "_gpu_rate", lambda gpu, provider="": 3600.0)
        from flash.core.spec import JobSpec

        spec = JobSpec(run_id="r-str-cost", model="Qwen/Qwen3.5-9B", algorithm="grpo")
        out = runner_status._persist_metrics(
            spec,
            {
                "cost_usd": "2.5",
                "wall_seconds": 1.0,
                "allocated_gpu": "L40S",
                "allocated_provider": "modal",
            },
        )
        assert out == pytest.approx(2.5)
        with open(os.path.join(runner_state.artifacts_dir(spec), "metrics.json")) as f:
            on_disk = json.load(f)
        # persisted as a number so downstream float() and JSON readers agree
        assert on_disk["cost_usd"] == pytest.approx(2.5)


def test_persist_metrics_falls_back_on_an_unparseable_cost(monkeypatch):
    """A malformed stamp is not a settled charge; price it from the wall rather than crashing."""
    import json
    import os

    with tempfile.TemporaryDirectory() as tmp:
        monkeypatch.setattr(runner_state, "RESULTS_DIR", tmp)
        monkeypatch.setattr(runner_costs, "_gpu_rate", lambda gpu, provider="": 3600.0)
        from flash.core.spec import JobSpec

        spec = JobSpec(run_id="r-bad-cost", model="Qwen/Qwen3.5-9B", algorithm="grpo")
        out = runner_status._persist_metrics(
            spec,
            {
                "cost_usd": "not-a-number",
                "wall_seconds": 1.0,
                "allocated_gpu": "L40S",
                "allocated_provider": "modal",
            },
        )
        assert out == 1.0
        with open(os.path.join(runner_state.artifacts_dir(spec), "metrics.json")) as f:
            on_disk = json.load(f)
        assert on_disk["cost_usd"] == 1.0


def test_persist_metrics_attributes_the_provider_that_billed_the_run(monkeypatch):
    """The note records the substrate that ran the job, not a hardcoded default.

    A plane with no provider key still prices its runs, and a Lambda/provider run is not filed under
    provider's rate table.
    """
    import json
    import os

    with tempfile.TemporaryDirectory() as tmp:
        monkeypatch.setattr(runner_state, "RESULTS_DIR", tmp)
        seen = {}

        def _rate(gpu, provider=""):
            seen["gpu"], seen["provider"] = gpu, provider
            return 3600.0

        monkeypatch.setattr(runner_costs, "_gpu_rate", _rate)
        from flash.core.spec import JobSpec

        spec = JobSpec(run_id="r-vast", model="Qwen/Qwen3.5-9B", algorithm="grpo")
        runner_status._persist_metrics(
            spec,
            {"wall_seconds": 1.0, "allocated_gpu": "L40S", "allocated_provider": "modal"},
        )
        assert seen == {"gpu": "L40S", "provider": "modal"}
        with open(os.path.join(runner_state.artifacts_dir(spec), "metrics.json")) as f:
            on_disk = json.load(f)
        assert on_disk["notes"]["provider"] == "modal"
        assert on_disk["notes"]["gpu"] == "L40S"
        assert on_disk["notes"]["gpu_rate_usd_hr"] == 3600.0


def test_persist_metrics_falls_back_when_cost_absent(monkeypatch):
    import json
    import os

    with tempfile.TemporaryDirectory() as tmp:
        monkeypatch.setattr(runner_state, "RESULTS_DIR", tmp)
        monkeypatch.setattr(runner_costs, "_gpu_rate", lambda gpu, provider="": 3600.0)
        from flash.core.spec import JobSpec

        spec = JobSpec(run_id="r1", model="Qwen/Qwen3.5-9B", algorithm="grpo")
        # No cost_usd stamped: fall back to wall * rate.
        out = runner_status._persist_metrics(spec, {"wall_seconds": 1.0, "allocated_gpu": "L40S"})
        assert out == 1.0  # 1s / 3600 * 3600/hr
        with open(os.path.join(runner_state.artifacts_dir(spec), "metrics.json")) as f:
            on_disk = json.load(f)
        assert on_disk["notes"]["provider"] == "unknown"


def test_persist_metrics_bills_training_wall_not_setup(monkeypatch):
    import json
    import os

    with tempfile.TemporaryDirectory() as tmp:
        monkeypatch.setattr(runner_state, "RESULTS_DIR", tmp)
        monkeypatch.setattr(runner_costs, "_gpu_rate", lambda gpu, provider="": 3600.0)
        from flash.core.spec import JobSpec

        spec = JobSpec(run_id="r-train-only", model="Qwen/Qwen3.5-9B", algorithm="sft")
        metrics = {
            "wall_seconds": 10.0,  # worker training loop only
            "setup_seconds": 590.0,  # reported for observability, not customer cost
            "train_tokens": 190_679,
            "allocated_gpu": "L40S",
        }
        out = runner_status._persist_metrics(spec, metrics)
        assert out == pytest.approx(10.0)  # 10s / 3600 * $3600/hr
        with open(os.path.join(runner_state.artifacts_dir(spec), "metrics.json")) as f:
            on_disk = json.load(f)
        assert on_disk["cost_usd"] == pytest.approx(10.0)
        assert on_disk["setup_seconds"] == pytest.approx(590.0)


def test_run_training_charges_metered_training_time_not_the_quote(monkeypatch, tmp_path):
    import io

    from flash.core.spec import GpuSpec, JobSpec, TrainSpec
    from flash.runner.supervise import lifecycle

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setattr(runner_state, "RESULTS_DIR", str(tmp_path / "results"))
    spec = JobSpec(
        run_id="quote",
        model="Qwen/Qwen3.5-9B",
        algorithm="grpo",
        train=TrainSpec(epochs=1, max_examples=2),
        gpu=GpuSpec(type=""),
    )
    runner_state._save_status(
        runner_state.RunStatus(
            run_id=spec.run_id,
            state="queued",
            spec=spec.to_dict(),
            estimated_cost_usd=7.77,
        )
    )
    monkeypatch.setattr(
        runner_lifecycle,
        "_run_attempts_supervised",
        lambda *a, **k: {
            "wall_seconds": 1.0,
            "cost_usd": 0.01,
            "allocated_provider": "modal",
            "allocated_gpu": "H100",
            "allocated_gpu_count": 1,
            "notes": {"training_timing": {"billable_train_s": 1800.0}},
        },
    )

    monkeypatch.setattr(
        runner_status,
        "validate_terminal_source_metrics",
        lambda _status, metrics, expected_attempt=None: (metrics, expected_attempt),
    )
    lifecycle._run_training(spec, io.StringIO(), source_snapshot=_SOURCE_SNAPSHOT)

    st = runner_status.get_status(spec.run_id)
    assert st.state == "done"
    # half an hour of metered training on 1x H100, not the $7.77 submit quote.
    assert st.cost_usd == pytest.approx(0.5 * runner_costs._gpu_rate("H100", "modal"))


def test_supervised_attempt_identities_start_at_zero_and_increment_without_expanding_budget(
    monkeypatch, tmp_path
):
    import io

    import flash.providers.core.allocator as allocator
    from flash.core.spec import GpuSpec, JobSpec, TrainSpec
    from flash.providers.core import registry as providers
    from flash.providers.core.base import Allocation, Candidate, PollResult
    from flash.runner.supervise import lifecycle
    from tests._helpers.profile import attach_sft_profile, stub_revision_geometry

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    # the attached profile pins a model revision, which makes the post-allocation quote refresh
    # resolve revision-specific geometry from the hub. read the catalog's numbers instead.
    stub_revision_geometry(monkeypatch)
    spec = attach_sft_profile(
        JobSpec(
            run_id="attempt-sequence",
            model="Qwen/Qwen3.5-9B",
            algorithm="sft",
            train=TrainSpec(max_examples=1),
            gpu=GpuSpec(type="", max_retries=1),
        )
    )
    runner_state._save_status(
        runner_state.RunStatus(run_id=spec.run_id, state="running", spec=spec.to_dict()),
        _next_attempt=0,
    )
    candidates = (
        Candidate("modal", "L4", 0.69, 24),
        Candidate("modal", "H100", 1.99, 80),
    )
    monkeypatch.setattr(
        allocator,
        "allocate",
        lambda *args, **kwargs: Allocation(
            provider="modal",
            gpu="L4",
            hourly_usd=0.69,
            min_vram_gb=24,
            candidates=candidates,
        ),
    )
    monkeypatch.setattr(lifecycle.time, "sleep", lambda *_args: None)

    class FakeProvider:
        supports_weight_cache = False

        def __init__(self):
            self.attempts = []

        def submit_attempt(self, _spec, *, on_handle, attempt, **_kwargs):
            self.attempts.append(attempt)
            on_handle(
                _modal_remote(
                    instance_id=f"endpoint-{attempt}",
                    job_id=f"job-{attempt}",
                    attempt=attempt,
                    started_ts=float(attempt + 1),
                )
            )
            if attempt == 0:
                return PollResult(False, failure="poll_error", detail="transient")
            return PollResult(True, metrics={"wall_seconds": 1.0})

        def cancel(self, _handle):
            return None

        def destroy(self, _handle):
            return None

    provider = FakeProvider()
    monkeypatch.setattr(providers, "get_provider", lambda _name: provider)

    metrics = lifecycle._run_attempts_supervised(
        spec, io.StringIO(), source_snapshot=_SOURCE_SNAPSHOT
    )

    assert metrics["wall_seconds"] == 1.0
    assert provider.attempts == [0, 1]
    # the winning attempt settles on success: teardown is confirmed and the active remote is
    # cleared, so the attempt identity survives on the confirmed-teardown record rather than on
    # `remote`. a live remote here would let a crash before `done` reattach a dead handle.
    status = runner_status.get_status(spec.run_id)
    assert status.remote is None
    assert status.cleanup_confirmed_remote["attempt"] == 1


def test_spot_capacity_refusal_requeues_until_capacity_frees(monkeypatch, tmp_path):
    # Reproduces the failure: Spot refused a third concurrent H100 create (quota), Flash
    # reported "provider create could not be reconciled" and ended the run ("not retrying").
    # A definitive capacity refusal must instead wait and requeue on the same shape.
    import io
    from dataclasses import replace

    import flash.providers.core.allocator as allocator
    import flash.runner.supervise.execution as execution
    from flash.core.spec import GpuSpec, JobSpec, TrainSpec
    from flash.providers.core import registry as providers
    from flash.providers.core.base import (
        Allocation,
        Candidate,
        CapacityUnavailableError,
        PollResult,
    )
    from flash.runner.supervise import lifecycle
    from tests._helpers.profile import attach_sft_profile, stub_revision_geometry

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    stub_revision_geometry(monkeypatch)
    spec = attach_sft_profile(
        JobSpec(
            run_id="spot-capacity-requeue",
            model="Qwen/Qwen3.5-9B",
            algorithm="sft",
            train=TrainSpec(max_examples=1),
            gpu=GpuSpec(type="", max_retries=0),
        )
    )
    spec = replace(spec, gpu=replace(spec.gpu, spot=True))
    runner_state._save_status(
        runner_state.RunStatus(run_id=spec.run_id, state="running", spec=spec.to_dict()),
        _next_attempt=0,
    )
    h100 = Candidate("spot", "H100", 1.0, 80)
    monkeypatch.setattr(
        allocator,
        "allocate",
        lambda *args, **kwargs: Allocation(
            provider="spot", gpu="H100", hourly_usd=1.0, min_vram_gb=80, candidates=(h100,)
        ),
    )
    pauses = []
    monkeypatch.setattr(execution, "pause", pauses.append)
    monkeypatch.setattr(lifecycle.time, "sleep", lambda *_args: None)

    class SpotProvider:
        supports_weight_cache = False

        def __init__(self):
            self.attempts = []

        def submit_attempt(self, _spec, *, on_handle, attempt, **_kwargs):
            self.attempts.append(attempt)
            if attempt < 2:
                raise CapacityUnavailableError(
                    "Nebius Spot H100 capacity unavailable", cause="nebius ResourceExhausted"
                )
            from flash.providers.core.base import JobHandle
            from flash.providers.nebius.handles import SpotJobHandle

            handle = SpotJobHandle(
                instance_id=f"computeinstance-{attempt}",
                gpu="H100",
                hourly_usd=1,
                attempt=attempt,
                started_ts=float(attempt + 1),
                name=f"{spec.run_id}-a{attempt}",
                run_id=spec.run_id,
                hf_repo="org/artifacts",
                phase="sft",
                scope="test",
            )
            on_handle(JobHandle.from_dict(handle.to_dict()))
            return PollResult(True, metrics={"wall_seconds": 1.0})

        def cancel(self, _handle):
            return None

        def destroy(self, _handle):
            return None

    provider = SpotProvider()
    monkeypatch.setattr(providers, "get_provider", lambda _name: provider)

    log = io.StringIO()
    metrics = lifecycle._run_attempts_supervised(spec, log, source_snapshot=_SOURCE_SNAPSHOT)

    assert metrics["wall_seconds"] == 1.0
    assert provider.attempts == [0, 1, 2]
    # the provider's refusal status survives into the persisted failure detail.
    assert "(CapacityUnavailableError after nebius ResourceExhausted)" in log.getvalue()
    assert pauses == [execution.SPOT_CAPACITY_REQUEUE_SECONDS] * 2


def test_modal_quota_refusal_requeues_until_quota_frees(monkeypatch, tmp_path):
    # Modal's workspace GPU quota refused creates (ResourceExhaustedError) and the run ended as
    # unreconciled_create (2026-12-03, 4 of 31 submissions). It must wait and requeue instead.
    import io

    import flash.providers.core.allocator as allocator
    import flash.runner.supervise.execution as execution
    from flash.core.spec import GpuSpec, JobSpec, TrainSpec
    from flash.providers.core import registry as providers
    from flash.providers.core.base import (
        Allocation,
        Candidate,
        CapacityUnavailableError,
        PollResult,
    )
    from flash.runner.supervise import lifecycle
    from tests._helpers.profile import attach_sft_profile, stub_revision_geometry

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    stub_revision_geometry(monkeypatch)
    spec = attach_sft_profile(
        JobSpec(
            run_id="modal-quota-requeue",
            model="Qwen/Qwen3.5-9B",
            algorithm="sft",
            train=TrainSpec(max_examples=1),
            gpu=GpuSpec(type="", max_retries=0),
        )
    )
    runner_state._save_status(
        runner_state.RunStatus(run_id=spec.run_id, state="running", spec=spec.to_dict()),
        _next_attempt=0,
    )
    h100 = Candidate("modal", "H100", 1.0, 80)
    monkeypatch.setattr(
        allocator,
        "allocate",
        lambda *args, **kwargs: Allocation(
            provider="modal", gpu="H100", hourly_usd=1.0, min_vram_gb=80, candidates=(h100,)
        ),
    )
    pauses = []
    monkeypatch.setattr(execution, "pause", pauses.append)
    monkeypatch.setattr(lifecycle.time, "sleep", lambda *_args: None)

    class ModalProvider:
        supports_weight_cache = False

        def __init__(self):
            self.attempts = []

        def submit_attempt(self, _spec, *, on_handle, attempt, **_kwargs):
            self.attempts.append(attempt)
            if attempt < 2:
                raise CapacityUnavailableError(
                    "Modal GPU quota exhausted", cause="ResourceExhaustedError"
                )
            on_handle(
                _modal_remote(
                    instance_id=f"endpoint-{attempt}",
                    job_id=f"job-{attempt}",
                    attempt=attempt,
                    started_ts=float(attempt + 1),
                )
            )
            return PollResult(True, metrics={"wall_seconds": 1.0})

        def cancel(self, _handle):
            return None

        def destroy(self, _handle):
            return None

    provider = ModalProvider()
    monkeypatch.setattr(providers, "get_provider", lambda _name: provider)

    log = io.StringIO()
    metrics = lifecycle._run_attempts_supervised(spec, log, source_snapshot=_SOURCE_SNAPSHOT)

    assert metrics["wall_seconds"] == 1.0
    assert provider.attempts == [0, 1, 2]
    assert "Modal GPU quota is full" in log.getvalue()
    assert pauses == [execution.SPOT_CAPACITY_REQUEUE_SECONDS] * 2


def test_attempt_is_consumed_when_provider_fails_before_handle_persistence(monkeypatch, tmp_path):
    import io

    import flash.providers.core.allocator as allocator
    from flash.core.spec import GpuSpec, JobSpec, TrainSpec
    from flash.providers.core import registry as providers
    from flash.providers.core.base import Allocation, Candidate, PollResult
    from flash.runner.supervise import lifecycle
    from tests._helpers.profile import attach_sft_profile, stub_revision_geometry

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    # the attached profile pins a model revision, which makes the post-allocation quote refresh
    # resolve revision-specific geometry from the hub. read the catalog's numbers instead.
    stub_revision_geometry(monkeypatch)
    spec = attach_sft_profile(
        JobSpec(
            run_id="pre-handle-attempt",
            model="Qwen/Qwen3.5-9B",
            algorithm="sft",
            train=TrainSpec(max_examples=1),
            gpu=GpuSpec(type="", max_retries=1),
        )
    )
    runner_state._save_status(
        runner_state.RunStatus(run_id=spec.run_id, state="running", spec=spec.to_dict()),
        _next_attempt=0,
    )
    candidates = (
        Candidate("modal", "L4", 0.69, 24),
        Candidate("modal", "H100", 1.99, 80),
    )
    monkeypatch.setattr(
        allocator,
        "allocate",
        lambda *_args, **_kwargs: Allocation(
            provider="modal",
            gpu="L4",
            hourly_usd=0.69,
            min_vram_gb=24,
            candidates=candidates,
        ),
    )
    monkeypatch.setattr(lifecycle.time, "sleep", lambda *_args: None)

    class Provider:
        supports_weight_cache = False

        def __init__(self):
            self.attempts = []

        def submit_attempt(self, _spec, *, attempt, on_handle, **_kwargs):
            self.attempts.append(attempt)
            if attempt == 0:
                raise RuntimeError("provider accepted create but response was lost")
            on_handle(
                _modal_remote(
                    instance_id="sb-endpoint-1",
                    job_id="job-1",
                    attempt=attempt,
                    started_ts=float(attempt + 1),
                )
            )
            return PollResult(True, metrics={"wall_seconds": 1.0})

    provider = Provider()
    monkeypatch.setattr(providers, "get_provider", lambda _name: provider)

    lifecycle._run_attempts_supervised(spec, io.StringIO(), source_snapshot=_SOURCE_SNAPSHOT)

    assert provider.attempts == [0, 1]
    assert runner_status.get_status(spec.run_id).remote["attempt"] == 1
    assert runner_status._load_status_json(spec.run_id)[runner_state._NEXT_ATTEMPT_KEY] == 2


def test_retry_receives_only_remaining_run_global_wall_allowance(monkeypatch, tmp_path):
    import io

    import flash.providers.core.allocator as allocator
    from flash.core.spec import GpuSpec, JobSpec, TrainSpec
    from flash.providers.core import registry as providers
    from flash.providers.core.base import Allocation, Candidate, PollResult
    from flash.runner.supervise import lifecycle
    from tests._helpers.profile import attach_sft_profile, stub_revision_geometry

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    # the attached profile pins a model revision, which makes the post-allocation quote refresh
    # resolve revision-specific geometry from the hub. read the catalog's numbers instead.
    stub_revision_geometry(monkeypatch)
    spec = attach_sft_profile(
        JobSpec(
            run_id="wall-budget",
            model="Qwen/Qwen3.5-9B",
            algorithm="sft",
            train=TrainSpec(max_examples=1),
            gpu=GpuSpec(type="", max_wall_seconds=200, max_retries=1),
        )
    )
    runner_state._save_status(
        provisioned_status(spec, state="running", created_at=100.0),
        _run_deadline_at=300.0,
        _next_attempt=0,
    )
    now = {"value": 100.0}
    monkeypatch.setattr(runner_lifecycle.time, "time", lambda: now["value"])
    candidates = (
        Candidate("modal", "L4", 0.69, 24),
        Candidate("modal", "H100", 1.99, 80),
    )
    allocation_walls = []

    def fake_allocate(*_args, **kwargs):
        allocation_walls.append(kwargs["max_wall_seconds"])
        return Allocation(
            provider="modal",
            gpu="L4",
            hourly_usd=0.69,
            min_vram_gb=24,
            candidates=candidates,
        )

    monkeypatch.setattr(allocator, "allocate", fake_allocate)
    monkeypatch.setattr(lifecycle.time, "sleep", lambda *_args: None)

    class FakeProvider:
        supports_weight_cache = False

        def __init__(self):
            self.walls = []
            self.attempts = []

        def submit_attempt(self, run_spec, *, on_handle, attempt, **_kwargs):
            self.walls.append(run_spec.gpu.max_wall_seconds)
            self.attempts.append(attempt)
            on_handle(
                _modal_remote(
                    instance_id=f"endpoint-{attempt}",
                    job_id=f"job-{attempt}",
                    attempt=attempt,
                    started_ts=float(attempt + 1),
                )
            )
            if attempt == 0:
                now["value"] = 180.0
                return PollResult(False, failure="poll_error", detail="transient")
            return PollResult(True, metrics={"wall_seconds": 1.0})

        def cancel(self, _handle):
            return None

        def destroy(self, _handle):
            return None

    provider = FakeProvider()
    monkeypatch.setattr(providers, "get_provider", lambda _name: provider)

    lifecycle._run_attempts_supervised(spec, io.StringIO(), source_snapshot=_SOURCE_SNAPSHOT)

    assert provider.attempts == [0, 1]
    assert allocation_walls == [200.0, 120.0]
    assert provider.walls == [200, 120]
    raw = runner_status._load_status_json(spec.run_id)
    assert raw[runner_state._RUN_DEADLINE_AT_KEY] == 300.0
    assert raw[runner_state._NEXT_ATTEMPT_KEY] == 2


def test_retry_backoff_cannot_cross_provider_minimum(monkeypatch, tmp_path):
    import io

    import flash.providers.core.allocator as allocator
    from flash.core.spec import GpuSpec, JobSpec, TrainSpec
    from flash.providers.core import registry as providers
    from flash.providers.core.base import Allocation, Candidate
    from flash.runner.supervise import lifecycle
    from tests._helpers.profile import attach_sft_profile, stub_revision_geometry

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    # the attached profile pins a model revision, which makes the post-allocation quote refresh
    # resolve revision-specific geometry from the hub. read the catalog's numbers instead.
    stub_revision_geometry(monkeypatch)
    spec = attach_sft_profile(
        JobSpec(
            run_id="retry-deadline-minimum",
            model="Qwen/Qwen3.5-9B",
            algorithm="sft",
            train=TrainSpec(max_examples=1),
            gpu=GpuSpec(type="", max_wall_seconds=200, max_retries=1),
        )
    )
    runner_state._save_status(
        provisioned_status(spec, state="running", created_at=100.0),
        _run_deadline_at=300.0,
        _next_attempt=0,
    )
    clock = {"now": 230.0}
    sleeps = []
    monkeypatch.setattr(runner_lifecycle.time, "time", lambda: clock["now"])

    def sleep(seconds):
        sleeps.append(seconds)
        clock["now"] += seconds

    monkeypatch.setattr(lifecycle.time, "sleep", sleep)
    candidates = (
        Candidate("modal", "L4", 0.69, 24),
        Candidate("modal", "H100", 1.99, 80),
    )
    allocations = []

    def fake_allocate(*_args, **_kwargs):
        allocations.append(True)
        return Allocation(
            provider="modal",
            gpu="L4",
            hourly_usd=0.69,
            min_vram_gb=24,
            candidates=candidates,
        )

    monkeypatch.setattr(allocator, "allocate", fake_allocate)

    class Provider:
        supports_weight_cache = False

        def __init__(self):
            self.attempts = []

        def submit_attempt(self, _spec, *, attempt, **_kwargs):
            self.attempts.append(attempt)
            clock["now"] = 245.0
            raise RuntimeError("provider body secret")

    provider = Provider()
    monkeypatch.setattr(providers, "get_provider", lambda _name: provider)

    log = io.StringIO()
    with pytest.raises(RuntimeError, match="60-second minimum provider allowance") as exc_info:
        lifecycle._run_attempts_supervised(spec, log, source_snapshot=_SOURCE_SNAPSHOT)

    assert provider.attempts == [0]
    assert allocations == [True]
    assert sleeps == [10.0]
    assert "provider body secret" not in str(exc_info.value)
    assert "provider body secret" not in log.getvalue()
    assert runner_status._load_status_json(spec.run_id)[runner_state._NEXT_ATTEMPT_KEY] == 1


def test_save_status_flushes_file_and_directory_before_return(monkeypatch, tmp_path):
    import os

    from flash.core.spec import JobSpec

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(run_id="durable-status", model="Qwen/Qwen3.5-4B", algorithm="sft")
    events = []
    directory_fd = 987654
    file_fd = {"value": None}
    original_fdopen = runner_state.os.fdopen
    original_open = runner_state.os.open
    original_close = runner_state.os.close
    original_replace = runner_state.os.replace

    class _RecordingFile:
        def __init__(self, wrapped):
            self._wrapped = wrapped

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return self._wrapped.__exit__(*args)

        def write(self, value):
            return self._wrapped.write(value)

        def flush(self):
            events.append("flush")
            return self._wrapped.flush()

        def fileno(self):
            return self._wrapped.fileno()

    def _fdopen(fd, *args, **kwargs):
        file_fd["value"] = fd
        return _RecordingFile(original_fdopen(fd, *args, **kwargs))

    def _fsync(fd):
        events.append("fsync-directory" if fd == directory_fd else "fsync-file")

    def _replace(source, destination):
        events.append("replace")
        return original_replace(source, destination)

    def _open(path, flags, *args, **kwargs):
        if path == runner_state.RUNS_DIR and flags == os.O_RDONLY:
            events.append("open-directory")
            return directory_fd
        return original_open(path, flags, *args, **kwargs)

    def _close(fd):
        if fd == directory_fd:
            events.append("close-directory")
            return None
        return original_close(fd)

    monkeypatch.setattr(runner_state.os, "fdopen", _fdopen)
    monkeypatch.setattr(runner_state.os, "fsync", _fsync)
    monkeypatch.setattr(runner_state.os, "replace", _replace)
    monkeypatch.setattr(runner_state.os, "open", _open)
    monkeypatch.setattr(runner_state.os, "close", _close)

    runner_state._save_status(
        runner_state.RunStatus(run_id=spec.run_id, state="queued", spec=spec.to_dict()),
        _run_deadline_at=500.0,
        _next_attempt=0,
    )

    assert file_fd["value"] is not None
    assert events == [
        "flush",
        "fsync-file",
        "replace",
        "open-directory",
        "fsync-directory",
        "close-directory",
    ]


def test_save_status_closes_directory_and_cleans_temp_when_directory_fsync_fails(
    monkeypatch, tmp_path
):
    import os

    from flash.core.spec import JobSpec

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(run_id="durable-failure", model="Qwen/Qwen3.5-4B", algorithm="sft")
    directory_fd = 987655
    closed = []
    temp_paths = []
    original_mkstemp = runner_state.tempfile.mkstemp
    original_open = runner_state.os.open
    original_close = runner_state.os.close
    original_fsync = runner_state.os.fsync

    def _mkstemp(*args, **kwargs):
        fd, path = original_mkstemp(*args, **kwargs)
        temp_paths.append(path)
        return fd, path

    def _open(path, flags, *args, **kwargs):
        if path == runner_state.RUNS_DIR and flags == os.O_RDONLY:
            return directory_fd
        return original_open(path, flags, *args, **kwargs)

    def _fsync(fd):
        if fd == directory_fd:
            raise OSError("directory fsync failed")
        return original_fsync(fd)

    def _close(fd):
        if fd == directory_fd:
            closed.append(fd)
            return None
        return original_close(fd)

    monkeypatch.setattr(runner_state.tempfile, "mkstemp", _mkstemp)
    monkeypatch.setattr(runner_state.os, "open", _open)
    monkeypatch.setattr(runner_state.os, "fsync", _fsync)
    monkeypatch.setattr(runner_state.os, "close", _close)

    with pytest.raises(OSError, match="directory fsync failed"):
        runner_state._save_status(
            runner_state.RunStatus(run_id=spec.run_id, state="queued", spec=spec.to_dict())
        )

    assert closed == [directory_fd]
    assert temp_paths
    assert all(not os.path.exists(path) for path in temp_paths)


def test_save_status_cleans_temp_when_replace_fails(monkeypatch, tmp_path):
    import os

    from flash.core.spec import JobSpec

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(run_id="replace-failure", model="Qwen/Qwen3.5-4B", algorithm="sft")
    temp_paths = []
    original_mkstemp = runner_state.tempfile.mkstemp

    def _mkstemp(*args, **kwargs):
        fd, path = original_mkstemp(*args, **kwargs)
        temp_paths.append(path)
        return fd, path

    monkeypatch.setattr(runner_state.tempfile, "mkstemp", _mkstemp)
    monkeypatch.setattr(
        runner_state.os,
        "replace",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("replace failed")),
    )

    with pytest.raises(OSError, match="replace failed"):
        runner_state._save_status(
            runner_state.RunStatus(run_id=spec.run_id, state="queued", spec=spec.to_dict())
        )

    assert temp_paths
    assert all(not os.path.exists(path) for path in temp_paths)


def test_concurrent_initial_attempt_reservation_has_one_winner(monkeypatch, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from flash.core.spec import JobSpec

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(run_id="threaded-attempts", model="Qwen/Qwen3.5-9B", algorithm="sft")
    runner_state._save_status(
        runner_state.RunStatus(run_id=spec.run_id, state="provisioning", spec=spec.to_dict()),
        _next_attempt=0,
    )

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(
            pool.map(
                lambda _index: runner_attempts.reserve_verified_attempt_launch(spec.run_id),
                range(16),
            )
        )

    claims = [claim for claim in results if claim is not None]
    assert len(claims) == 1
    assert claims[0].attempt == 0
    raw = runner_status._load_status_json(spec.run_id)
    assert raw[runner_state._NEXT_ATTEMPT_KEY] == 1
    assert raw[runner_state._ACTIVE_LAUNCH_CLAIM_KEY] == claims[0].to_dict()
    runner_attempts.release_launch_claim(spec.run_id, claims[0])


def test_multiprocess_launch_claim_cannot_be_stolen_until_owner_exits(monkeypatch, tmp_path):
    from flash.core.spec import JobSpec

    runs_dir = str(tmp_path / "runs")
    monkeypatch.setattr(runner_state, "RUNS_DIR", runs_dir)
    spec = JobSpec(run_id="multiprocess-claim", model="Qwen/Qwen3.5-9B", algorithm="sft")
    runner_state._save_status(
        runner_state.RunStatus(run_id=spec.run_id, state="provisioning", spec=spec.to_dict())
    )
    context = multiprocessing.get_context("spawn")
    claim_queue = context.Queue()
    exit_event = context.Event()
    process = context.Process(
        target=_hold_launch_claim,
        args=(runs_dir, spec.run_id, claim_queue, exit_event),
    )
    process.start()
    try:
        first = runner_attempts.AttemptLaunchClaim.from_dict(claim_queue.get(timeout=10))
        blocked = runner_attempts.reserve_handleless_recovery_launch(
            spec.run_id,
            expected_state="provisioning",
            provider_clear_confirmed=True,
            expected_stale_claim=first,
        )
        assert blocked.claim is None
        assert blocked.active
    finally:
        exit_event.set()
        process.join(timeout=10)
        if process.is_alive():
            process.kill()
            process.join(timeout=10)
    assert process.exitcode == 0

    recovered = runner_attempts.reserve_handleless_recovery_launch(
        spec.run_id,
        expected_state="provisioning",
        provider_clear_confirmed=True,
        expected_stale_claim=first,
    )
    assert recovered.claim is not None
    # the dead owner's launch may have reached the provider: its replacement is a new attempt.
    assert recovered.claim.attempt == first.attempt + 1
    assert recovered.claim.token != first.token
    runner_attempts.release_launch_claim(spec.run_id, recovered.claim)


def test_persisted_terminal_decision_blocks_relaunch_after_restart(monkeypatch, tmp_path):
    """A persisted stop survives restart: it is reused verbatim and authorizes no new attempt."""
    from flash.core.spec import JobSpec
    from flash.runner.supervise.retry_decision import FailureObservation

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(run_id="terminal-decision-restart", model="Qwen/Qwen3.5-9B", algorithm="sft")
    runner_state._save_status(
        runner_state.RunStatus(run_id=spec.run_id, state="provisioning", spec=spec.to_dict())
    )
    claim = runner_attempts.reserve_verified_attempt_launch(spec.run_id)
    assert claim is not None

    # candidate-less no_capacity stops: there is no larger shape left to try.
    plan = runner_attempts.decide_attempt_failure(
        spec.run_id,
        claim_token=claim.token,
        expected_remote=None,
        observation=FailureObservation(failure="no_capacity", candidates=()),
        attempt=claim.attempt,
    )
    assert plan is not None
    assert not plan.retry

    # a stop is not authorization. the normal path has no decision to read and fails closed.
    with pytest.raises(RuntimeError, match="lacks exact persisted retry authorization"):
        runner_attempts.reserve_verified_attempt_launch(spec.run_id)
    # handleless recovery reads the same persisted stop and reports it instead of launching.
    blocked = runner_attempts.reserve_handleless_recovery_launch(
        spec.run_id,
        expected_state="provisioning",
        provider_clear_confirmed=True,
        expected_stale_claim=None,
    )
    assert blocked.claim is None
    assert blocked.retry_plan is not None
    assert not blocked.retry_plan.retry
    raw = runner_status._load_status_json(spec.run_id)
    assert raw[runner_state._NEXT_ATTEMPT_KEY] == claim.attempt + 1


def test_unparseable_spec_persists_without_a_snapshot_and_authorizes_nothing(monkeypatch, tmp_path):
    """A record whose spec no longer parses still saves, and still cannot authorize a launch.

    Retry policy is derived from the spec, so such a record gets no retry snapshot. Saving must
    keep working -- the billing sweep charges these -- while every launch path fails closed,
    because a run whose spec cannot be read cannot be relaunched either.
    """
    from flash.core.spec import JobSpec
    from flash.runner.supervise.retry_decision import require_retry_authorization_from_raw

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    stale_spec = {
        "model": "Qwen/Qwen3.5-9B",
        "algorithm": "grpo",
        # a shape the current validator rejects, reachable only from an older writer on disk.
        "environment": {"path": "./local/environment.py"},
        "train": {"epochs": 1, "max_examples": 1},
    }
    run_id = "unparseable-spec-record"
    runner_state._save_status(
        runner_state.RunStatus(run_id=run_id, state="done", spec=stale_spec, created_at=1000.0),
        _run_deadline_at=2000.0,
        _next_attempt=0,
    )

    raw = runner_status._load_status_json(run_id)
    assert runner_state._RETRY_STATE_KEY not in raw

    # the deadline default is derived from the same spec, so it must not fail the save either.
    # without an explicit deadline the record persists with no deadline key, and the loader
    # refuses to provision it -- the same fail-closed posture as the missing snapshot.
    runner_state._save_status(
        runner_state.RunStatus(
            run_id="unparseable-spec-no-deadline",
            state="done",
            spec=stale_spec,
            created_at=1000.0,
        )
    )
    bare = runner_status._load_status_json("unparseable-spec-no-deadline")
    assert runner_state._RUN_DEADLINE_AT_KEY not in bare
    assert runner_state._RETRY_STATE_KEY not in bare

    # reservation reloads the spec before it reads the snapshot, so the unreadable spec itself
    # is what stops the launch. either way no attempt is authorized.
    with pytest.raises(ValueError, match="environment has unknown key"):
        runner_attempts.reserve_verified_attempt_launch(run_id, expected_state="done")

    # and the snapshot gate refuses the record directly, independent of spec parsing.
    spec = JobSpec(run_id=run_id, model="Qwen/Qwen3.5-9B", algorithm="sft")
    with pytest.raises(RuntimeError, match="persisted retry state is missing or invalid"):
        require_retry_authorization_from_raw(spec, raw, 0)


def test_duplicate_failure_for_a_live_handle_reuses_the_persisted_decision(monkeypatch, tmp_path):
    """A retried failure report for one attempt returns the first decision, never a second one."""
    from flash.core.spec import JobSpec
    from flash.runner.supervise.retry_decision import FailureObservation

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(run_id="duplicate-failure-report", model="Qwen/Qwen3.5-9B", algorithm="sft")
    runner_state._save_status(
        runner_state.RunStatus(run_id=spec.run_id, state="provisioning", spec=spec.to_dict())
    )
    claim = runner_attempts.reserve_verified_attempt_launch(spec.run_id)
    assert claim is not None
    # a persisted handle keeps the attempt owned after the decision, so the report can repeat.
    remote = {"provider": "modal", "job_id": "job-dup", "attempt": claim.attempt}
    assert runner_attempts.persist_claimed_remote(spec.run_id, claim, remote)
    persisted_remote = runner_status._load_status_json(spec.run_id)["remote"]

    observation = FailureObservation(failure="no_capacity", candidates=())
    first = runner_attempts.decide_attempt_failure(
        spec.run_id,
        claim_token=claim.token,
        expected_remote=persisted_remote,
        observation=observation,
        attempt=claim.attempt,
    )
    assert first is not None
    second = runner_attempts.decide_attempt_failure(
        spec.run_id,
        claim_token=claim.token,
        expected_remote=persisted_remote,
        observation=observation,
        attempt=claim.attempt,
    )
    assert second is not None
    assert second.retry == first.retry
    assert second.action == first.action
    raw = runner_status._load_status_json(spec.run_id)
    assert raw[runner_state._NEXT_ATTEMPT_KEY] == claim.attempt + 1


def test_terminal_claim_consumption_never_clears_newer_owner(monkeypatch, tmp_path):
    from flash.core.spec import JobSpec

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(run_id="claim-consume-fence", model="Qwen/Qwen3.5-9B", algorithm="sft")
    runner_state._save_status(
        runner_state.RunStatus(run_id=spec.run_id, state="provisioning", spec=spec.to_dict())
    )
    stale = runner_attempts.reserve_verified_attempt_launch(spec.run_id)
    assert stale is not None
    runner_attempts.release_launch_claim(spec.run_id, stale)
    newer = runner_attempts.reserve_handleless_recovery_launch(
        spec.run_id,
        expected_state="provisioning",
        provider_clear_confirmed=True,
        expected_stale_claim=stale,
    ).claim
    assert newer is not None

    assert not runner_attempts.consume_active_launch_claim(spec.run_id, stale)
    raw = runner_status._load_status_json(spec.run_id)
    assert raw[runner_state._ACTIVE_LAUNCH_CLAIM_KEY] == newer.to_dict()
    assert runner_attempts.claim_is_live(spec.run_id, newer)
    assert runner_attempts.consume_active_launch_claim(spec.run_id, newer)


@pytest.mark.parametrize("args", [(True, "token"), (-1, "token"), (0, ""), (0, None)])
def test_attempt_launch_claim_rejects_invalid_typed_fields(args):
    with pytest.raises(ValueError, match="launch claim"):
        runner_attempts.AttemptLaunchClaim(*args)


def test_provider_launch_and_handle_persistence_require_exact_claim_token(monkeypatch, tmp_path):
    from flash.core.spec import JobSpec

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(run_id="claim-fence", model="Qwen/Qwen3.5-9B", algorithm="sft")
    runner_state._save_status(
        runner_state.RunStatus(run_id=spec.run_id, state="provisioning", spec=spec.to_dict())
    )
    claim = runner_attempts.reserve_verified_attempt_launch(spec.run_id)
    assert claim is not None
    stale = runner_attempts.AttemptLaunchClaim(claim.attempt, "stale-token")

    runner_attempts.require_attempt_launch_current(spec.run_id, spec, claim)
    with pytest.raises(RuntimeError, match="claim changed"):
        runner_attempts.require_attempt_launch_current(spec.run_id, spec, stale)
    assert not runner_attempts.persist_claimed_remote(
        spec.run_id,
        stale,
        {"provider": "modal", "attempt": stale.attempt},
    )
    assert runner_attempts.persist_claimed_remote(
        spec.run_id,
        claim,
        {"provider": "modal", "attempt": claim.attempt},
    )

    raw = runner_status._load_status_json(spec.run_id)
    assert runner_state._ACTIVE_LAUNCH_CLAIM_KEY not in raw
    assert raw["remote"]["launch_claim_token"] == claim.token
    assert not runner_attempts.claim_is_live(spec.run_id, claim)


def _settled_attempt(run_id, tmp_path, monkeypatch, failure):
    """Reserve one attempt and settle it exactly as attach unwinds: no claim, no remote."""
    from flash.core.spec import JobSpec
    from flash.runner.supervise.retry_decision import FailureObservation

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(run_id=run_id, model="Qwen/Qwen3.5-4B", algorithm="sft")
    runner_state._save_status(
        runner_state.RunStatus(run_id=run_id, state="provisioning", spec=spec.to_dict())
    )
    claim = runner_attempts.reserve_verified_attempt_launch(run_id)
    assert claim is not None
    assert runner_attempts.caller_must_record_attempt_failure(run_id, claim)
    plan = None
    if failure is not None:
        plan = runner_attempts.decide_attempt_failure(
            run_id,
            claim_token=claim.token,
            expected_remote=None,
            observation=FailureObservation(failure),
            attempt=claim.attempt,
        )
        assert plan is not None
    else:
        assert runner_attempts.consume_active_launch_claim(run_id, claim)
    raw = runner_status._load_status_json(run_id)
    assert runner_state._ACTIVE_LAUNCH_CLAIM_KEY not in raw
    assert raw.get("remote") is None
    assert raw["state"] not in runner_state.TERMINAL_STATES
    return claim, plan


def test_replacement_reservation_clears_the_consumed_teardown_marker(monkeypatch, tmp_path):
    """Consuming `cleanup_confirmed_remote` must clear it in the same atomic reservation.

    Reservation accepts a confirmed-teardown remote as the expected owner. If the marker survives,
    a crash before the replacement handle persists makes startup classify the run as confirmed-handle
    recovery: it reattaches the old attempt, its reservation loses to the already-advanced counter,
    and the run is left in `provisioning` with no handleless pass scheduled.
    """
    from flash.core.spec import JobSpec
    from flash.runner.lifecycle.cleanup import _compare_and_confirm_remote_teardown

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(run_id="consumed-teardown-marker", model="Qwen/Qwen3.5-4B", algorithm="sft")
    runner_state._save_status(
        runner_state.RunStatus(run_id=spec.run_id, state="provisioning", spec=spec.to_dict())
    )
    claim = runner_attempts.reserve_verified_attempt_launch(spec.run_id)
    assert claim is not None
    remote = _complete_modal_remote(
        provider="modal",
        instance_id="i-teardown",
        attempt=claim.attempt,
        started_ts=1.0,
        gpu="B200",
        hourly_usd=1.0,
        instance_type="gpu_1x_b200",
        region="us-west-1",
        name="worker",
    )
    assert runner_attempts.persist_claimed_remote(spec.run_id, claim, remote)
    persisted_remote = runner_status._load_status_json(spec.run_id)["remote"]

    from flash.runner.supervise.retry_decision import FailureObservation

    plan = runner_attempts.decide_attempt_failure(
        spec.run_id,
        claim_token=claim.token,
        expected_remote=persisted_remote,
        observation=FailureObservation("poll_error"),
        attempt=claim.attempt,
    )
    assert plan is not None
    assert plan.retry is True
    # teardown is confirmed against the still-persisted remote, which is what leaves the marker.
    assert _compare_and_confirm_remote_teardown(spec.run_id, persisted_remote)
    status = runner_status.get_status(spec.run_id)
    assert status.remote is None
    assert status.cleanup_confirmed_remote is not None

    replacement = runner_attempts.reserve_verified_attempt_launch(
        spec.run_id,
        expected_remote=status.cleanup_confirmed_remote,
        expected_next_attempt=claim.attempt + 1,
        transition_state="provisioning",
    )
    assert replacement is not None
    settled = runner_status.get_status(spec.run_id)
    assert settled.remote is None
    # the consumed marker is gone, so startup cannot misread this as confirmed-handle recovery.
    assert settled.cleanup_confirmed_remote is None
    # the accounting copy is carried separately and must survive.
    assert settled.billing_remote is not None


def _undecided_torn_down_attempt(monkeypatch, tmp_path, run_id, *, observation=None):
    """A live attempt whose teardown was confirmed before any failure decision was persisted.

    This is the state 14 runs (9 GRPO, 5 SFT) were left in on 2026-11-19 03:34-03:41 UTC: the
    control plane ran out of file descriptors mid-poll, attach reconciliation tore the healthy
    workers down, and nothing recorded an outcome for the attempt being replaced.
    """
    from flash.core.spec import JobSpec
    from flash.runner.lifecycle.cleanup import _compare_and_confirm_remote_teardown

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(run_id=run_id, model="Qwen/Qwen3.5-4B", algorithm="grpo")
    runner_state._save_status(
        runner_state.RunStatus(run_id=spec.run_id, state="provisioning", spec=spec.to_dict())
    )
    claim = runner_attempts.reserve_verified_attempt_launch(spec.run_id)
    assert claim is not None
    remote = _complete_modal_remote(
        provider="modal",
        instance_id="i-undecided",
        attempt=claim.attempt,
        started_ts=1.0,
        gpu="B200",
        hourly_usd=1.0,
        instance_type="gpu_1x_b200",
        region="us-west-1",
        name="worker",
    )
    assert runner_attempts.persist_claimed_remote(spec.run_id, claim, remote)
    persisted_remote = runner_status._load_status_json(spec.run_id)["remote"]
    if observation is not None:
        runner_attempts.decide_attempt_failure(
            spec.run_id,
            claim_token=claim.token,
            expected_remote=persisted_remote,
            observation=observation,
            attempt=claim.attempt,
        )
    assert _compare_and_confirm_remote_teardown(spec.run_id, persisted_remote)
    return spec, claim, runner_status.get_status(spec.run_id).cleanup_confirmed_remote


def test_resume_over_an_undecided_torn_down_attempt_records_the_loss(monkeypatch, tmp_path):
    """Attach resume must not fail the run because the replaced attempt never reached a decision."""
    from flash.runner.supervise.retry_decision import RetryState

    spec, claim, confirmed = _undecided_torn_down_attempt(monkeypatch, tmp_path, "undecided-resume")

    replacement = runner_attempts.reserve_verified_attempt_launch(
        spec.run_id,
        expected_remote=confirmed,
        expected_next_attempt=claim.attempt + 1,
        transition_state="provisioning",
    )

    assert replacement is not None
    assert replacement.attempt == claim.attempt + 1
    raw = runner_status._load_status_json(spec.run_id)
    retry_state = RetryState.from_snapshot(spec, raw[runner_state._RETRY_STATE_KEY])
    decision = retry_state.last_decision
    assert decision.attempt == claim.attempt
    assert decision.failure == "poll_error"
    assert decision.plan.retry is True
    # the synthesized loss spends the bounded infrastructure budget, so it cannot loop forever.
    assert retry_state.infra_used == 1
    runner_attempts.release_launch_claim(spec.run_id, replacement)


def test_resume_over_a_terminal_decision_raises_instead_of_stranding_the_run(monkeypatch, tmp_path):
    """A persisted stop still blocks the resume, and loudly: attach callers fail the run on a raise,
    while a quiet None would leave it nonterminal with no owner."""
    from flash.runner.supervise.retry_decision import FailureObservation

    spec, claim, confirmed = _undecided_torn_down_attempt(
        monkeypatch,
        tmp_path,
        "terminal-decision-resume",
        observation=FailureObservation(failure="no_capacity", candidates=()),
    )

    with pytest.raises(RuntimeError, match=f"attempt {claim.attempt} ended: not retrying"):
        runner_attempts.reserve_verified_attempt_launch(
            spec.run_id,
            expected_remote=confirmed,
            expected_next_attempt=claim.attempt + 1,
            transition_state="provisioning",
        )
    raw = runner_status._load_status_json(spec.run_id)
    assert runner_status.decode_next_attempt(raw) == claim.attempt + 1


def test_setup_failure_releases_the_reserved_launch_claim(monkeypatch, tmp_path):
    """A raise during `_run_job` setup must still consume a claim handleless recovery reserved.

    The initial status read and the `provisioning` update all run before the
    submission path exists. `_run_job_background` catches whatever they raise but cannot consume the
    claim itself, so an unconsumed claim holds its flock for the process lifetime and reads as live
    to every later observer, which then refuses to resume a run nobody is working on.
    """
    from flash.core.spec import JobSpec
    from flash.runner.supervise import lifecycle

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(run_id="setup-raise-claim", model="Qwen/Qwen3.5-4B", algorithm="sft")
    runner_state._save_status(
        runner_state.RunStatus(run_id=spec.run_id, state="queued", spec=spec.to_dict())
    )
    claim = runner_attempts.reserve_verified_attempt_launch(spec.run_id)
    assert claim is not None
    assert runner_attempts.claim_is_live(spec.run_id, claim)

    real_update = runner_status._update

    def fail_provisioning(run_id, state, **kwargs):
        if state == "provisioning":
            raise RuntimeError("status update failed during setup")
        return real_update(run_id, state, **kwargs)

    monkeypatch.setattr(runner_status, "_update", fail_provisioning)

    # this is the real entry point handleless recovery uses, and it swallows the exception.
    lifecycle._run_job_background(spec, reserved_claim=claim)

    raw = runner_status._load_status_json(spec.run_id)
    assert runner_state._ACTIVE_LAUNCH_CLAIM_KEY not in raw
    assert not runner_attempts.claim_is_live(spec.run_id, claim)


def test_reservation_write_failure_rolls_back_the_persisted_claim(monkeypatch, tmp_path):
    """A reservation write that raises after `os.replace` must not leave a stale claim.

    The caller never receives the claim, and attach compares against the old remote, gets a plain
    `False` rather than an exception, and schedules no reconciler. The run is then handleless behind
    an unlocked stale claim until another control-plane restart.
    """
    from flash.core.spec import JobSpec

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(run_id="reservation-write-raises", model="Qwen/Qwen3.5-4B", algorithm="sft")
    runner_state._save_status(
        runner_state.RunStatus(run_id=spec.run_id, state="provisioning", spec=spec.to_dict())
    )

    real_save = runner_state._save_status_unlocked

    def _save_then_raise(status, **kwargs):
        # the write lands, exactly as it does when the following directory fsync fails.
        real_save(status, **kwargs)
        if kwargs.get("_active_launch_claim") is not None:
            raise OSError("directory fsync failed after os.replace")

    monkeypatch.setattr(runner_state, "_save_status_unlocked", _save_then_raise)

    with pytest.raises(OSError, match="directory fsync failed"):
        runner_attempts.reserve_verified_attempt_launch(spec.run_id)

    monkeypatch.setattr(runner_state, "_save_status_unlocked", real_save)
    raw = runner_status._load_status_json(spec.run_id)
    # no stale claim survives, so nothing later reads an abandoned reservation as a live owner.
    assert runner_state._ACTIVE_LAUNCH_CLAIM_KEY not in raw


def test_settled_terminal_attempt_still_owes_the_run_a_terminal_outcome(monkeypatch, tmp_path):
    """A caller that settled a terminal decision must still be the one to fail an unwound run.

    After a `retry=False` decision clears the active claim and teardown clears the remote, nothing
    is owned any more. If that reads as "not mine", attach's except block skips failing the run and
    leaves it nonterminal with no owner that will ever write its terminal state.
    """
    claim, plan = _settled_attempt("settled-terminal", tmp_path, monkeypatch, "no_capacity")
    assert plan.retry is False
    assert runner_attempts.caller_must_record_attempt_failure("settled-terminal", claim)


def test_settled_retryable_attempt_is_not_this_callers_to_fail(monkeypatch, tmp_path):
    """An authorized `retry=True` decision is replacement work, not a run to mark failed.

    The settled shape is byte-identical to the terminal one -- no claim, no remote, nonterminal --
    so only the persisted plan separates them. Failing here destroys a retry the policy granted and
    that handleless recovery is entitled to relaunch.
    """
    claim, plan = _settled_attempt("settled-retryable", tmp_path, monkeypatch, "poll_error")
    assert plan.retry is True
    assert not runner_attempts.caller_must_record_attempt_failure("settled-retryable", claim)

    # a newer reserved attempt is the further boundary: its owner, not the stale caller, holds it.
    replacement = runner_attempts.reserve_verified_attempt_launch("settled-retryable")
    assert replacement is not None
    assert replacement.attempt == claim.attempt + 1
    assert not runner_attempts.caller_must_record_attempt_failure("settled-retryable", claim)
    assert runner_attempts.caller_must_record_attempt_failure("settled-retryable", replacement)


def test_settled_attempt_without_a_decision_is_not_this_callers_to_fail(monkeypatch, tmp_path):
    """An attempt that never reached a decision belongs to adoption, not to a terminal write.

    A success that settled its remote unwinds into the same claimless, remoteless shape. Failing it
    would overwrite completed work with `failed`.
    """
    claim, plan = _settled_attempt("settled-undecided", tmp_path, monkeypatch, None)
    assert plan is None
    assert not runner_attempts.caller_must_record_attempt_failure("settled-undecided", claim)


def test_replacement_reservation_requires_exact_previous_authorization(monkeypatch, tmp_path):
    from flash.core.spec import JobSpec
    from flash.runner.supervise.retry_decision import FailureObservation

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(run_id="authorized-attempts", model="Qwen/Qwen3.5-4B", algorithm="sft")
    runner_state._save_status(
        runner_state.RunStatus(run_id=spec.run_id, state="provisioning", spec=spec.to_dict())
    )
    first = runner_attempts.reserve_verified_attempt_launch(spec.run_id)
    assert first is not None
    assert first.attempt == 0
    assert runner_attempts.reserve_verified_attempt_launch(spec.run_id) is None
    decision = runner_attempts.decide_attempt_failure(
        spec.run_id,
        claim_token=first.token,
        expected_remote=None,
        observation=FailureObservation("poll_error"),
        attempt=0,
    )
    assert decision is not None
    assert decision.retry
    second = runner_attempts.reserve_verified_attempt_launch(spec.run_id)
    assert second is not None
    assert second.attempt == 1


@pytest.mark.parametrize(
    "remote",
    [
        _modal_remote(attempt=2),
        _modal_remote(job_id=None, attempt=2),
    ],
)
def test_compare_and_clear_remote_uses_exact_provider_resource_identity(
    monkeypatch, tmp_path, remote
):
    from flash.core.spec import JobSpec

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(run_id="compare-clear", model="Qwen/Qwen3.5-9B", algorithm="sft")
    runner_state._save_status(
        runner_state.RunStatus(
            run_id=spec.run_id,
            state="running",
            spec=spec.to_dict(),
            remote=remote,
        )
    )

    assert runner_cleanup._compare_and_clear_remote(spec.run_id, remote) is True
    assert runner_status.get_status(spec.run_id).remote is None


@pytest.mark.parametrize(
    ("original", "newer"),
    [
        (
            _modal_remote(job_id="job-old", attempt=1),
            _modal_remote(job_id="job-new", attempt=2, started_ts=2.0),
        ),
        (
            _modal_remote(job_id=None, attempt=1),
            _modal_remote(job_id="job-new", attempt=2, started_ts=2.0),
        ),
        (
            _modal_remote(instance_id="instance-old", attempt=1),
            _modal_remote(instance_id="instance-new", attempt=2, started_ts=2.0),
        ),
    ],
)
def test_compare_and_clear_remote_preserves_newer_resource(monkeypatch, tmp_path, original, newer):
    from flash.core.spec import JobSpec

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(run_id="compare-preserve", model="Qwen/Qwen3.5-9B", algorithm="sft")
    runner_state._save_status(
        runner_state.RunStatus(
            run_id=spec.run_id,
            state="running",
            spec=spec.to_dict(),
            remote=newer,
        )
    )

    assert runner_cleanup._compare_and_clear_remote(spec.run_id, original) is False
    assert runner_status.get_status(spec.run_id).remote == newer


def test_cleanup_collection_deduplicates_and_survives_status_writes_and_reload(
    monkeypatch, tmp_path
):
    from flash.core.spec import JobSpec

    runs_dir = str(tmp_path / "runs")
    monkeypatch.setattr(runner_state, "RUNS_DIR", runs_dir)
    spec = JobSpec(run_id="cleanup-dedup", model="Qwen/Qwen3.5-4B", algorithm="sft")
    public_remote = _modal_remote("endpoint-a", "job-a", attempt=0)
    cleanup_remote = _modal_remote("endpoint-b", None, attempt=1, started_ts=2.0)
    runner_state._save_status(
        runner_state.RunStatus(
            run_id=spec.run_id,
            state="cancelled",
            spec=spec.to_dict(),
            remote=public_remote,
        )
    )

    assert runner_cleanup._preserve_cleanup_remote(spec.run_id, cleanup_remote) is True
    assert runner_cleanup._preserve_cleanup_remote(spec.run_id, cleanup_remote) is True
    assert runner_status._update(spec.run_id, "cancelled", error="unchanged terminal state") is True

    raw = runner_status._load_status_json(spec.run_id)
    assert raw["remote"] == public_remote
    assert raw[runner_state._CLEANUP_REMOTES_KEY] == [_cleanup_remote(cleanup_remote)]

    monkeypatch.setattr(runner_state, "RUNS_DIR", runs_dir)
    reloaded = runner_status._load_status_json(spec.run_id)
    assert reloaded["remote"] == public_remote
    assert reloaded[runner_state._CLEANUP_REMOTES_KEY] == [_cleanup_remote(cleanup_remote)]


def test_record_cleanup_remote_does_not_revive_cleared_remote(monkeypatch, tmp_path):
    from flash.core.spec import JobSpec

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(run_id="cleanup-record", model="Qwen/Qwen3.5-4B", algorithm="sft")
    remote = _modal_remote("endpoint-cleanup", "job-cleanup", attempt=1)
    runner_state._save_status(
        runner_state.RunStatus(run_id=spec.run_id, state="running", spec=spec.to_dict())
    )

    assert runner_cleanup._record_cleanup_remote(spec.run_id, remote) is True
    assert runner_cleanup._record_cleanup_remote(spec.run_id, remote) is True

    status = runner_status.get_status(spec.run_id)
    assert status.remote is None
    assert runner_status._load_status_json(spec.run_id)[runner_state._CLEANUP_REMOTES_KEY] == [
        _cleanup_remote(remote)
    ]


def test_recovered_completion_does_not_overwrite_concurrent_cancel(monkeypatch, tmp_path):
    from flash.core.spec import JobSpec

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(run_id="completion-cancel", model="Qwen/Qwen3.5-4B", algorithm="sft")
    remote = _modal_remote("endpoint-active", "job-active", attempt=0)
    runner_state._save_status(
        runner_state.RunStatus(
            run_id=spec.run_id,
            state="running",
            spec=spec.to_dict(),
            remote=remote,
        )
    )
    real_record = runner_cleanup._record_cleanup_remote

    def clear_then_record(run_id, cleanup_remote):
        with runner_state._status_guard(run_id):
            status = runner_status.get_status(run_id)
            status.remote = None
            runner_state._save_status_unlocked(status)
        return real_record(run_id, cleanup_remote)

    monkeypatch.setattr(runner_cleanup, "_record_cleanup_remote", clear_then_record)
    monkeypatch.setattr(runner_status, "_persist_metrics", lambda *_args, **_kwargs: 0.0)

    assert runner_cleanup._compare_and_complete_remote(spec.run_id, remote, spec, {}) is False
    assert runner_status.get_status(spec.run_id).state == "running"
    assert runner_status._update(spec.run_id, "cancelled")

    status = runner_status.get_status(spec.run_id)
    assert status.state == "cancelled"
    assert status.remote is None
    assert runner_status._load_status_json(spec.run_id)[runner_state._CLEANUP_REMOTES_KEY] == [
        _cleanup_remote(remote)
    ]


@pytest.mark.parametrize("terminal_state", ["done", "failed"])
def test_recovered_terminal_runs_keep_remote_for_cleanup(monkeypatch, tmp_path, terminal_state):
    from flash.core.spec import JobSpec

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(run_id=f"recovered-{terminal_state}", model="Qwen/Qwen3.5-9B", algorithm="sft")
    remote = _modal_remote("endpoint-cost", "job-cost", attempt=0, started_ts=100.0)
    runner_state._save_status(
        runner_state.RunStatus(
            run_id=spec.run_id,
            state="running",
            spec=spec.to_dict(),
            created_at=90.0,
            remote=remote,
        )
    )
    if terminal_state == "done":
        monkeypatch.setattr(runner_status, "_persist_metrics", lambda *_args, **_kwargs: 0.5)
        assert runner_cleanup._compare_and_complete_remote(spec.run_id, remote, spec, {}) is True
    else:
        assert (
            runner_cleanup._compare_and_fail_remote(spec.run_id, remote, "provider failed") is True
        )

    status = runner_status.get_status(spec.run_id)
    assert status.state == terminal_state
    assert status.remote == remote
    assert status.finished_at is not None


def test_cleanup_collection_removes_only_confirmed_exact_records(monkeypatch, tmp_path):
    from flash.core.spec import JobSpec
    from flash.providers.core import registry as providers

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(run_id="cleanup-drain", model="Qwen/Qwen3.5-4B", algorithm="sft")
    runner_state._save_status(
        runner_state.RunStatus(run_id=spec.run_id, state="cancelled", spec=spec.to_dict())
    )
    confirmed = _modal_remote("sb-endpoint-confirmed", "job-confirmed", attempt=1)
    endpoint_only = _modal_remote(
        "sb-endpoint-only",
        None,
        attempt=2,
        started_ts=2.0,
    )
    unconfirmed = _modal_remote(
        "sb-endpoint-unconfirmed",
        "job-unconfirmed",
        attempt=3,
        started_ts=3.0,
    )
    for remote in (confirmed, endpoint_only, unconfirmed):
        assert runner_cleanup._preserve_cleanup_remote(spec.run_id, remote) is True

    events = []

    class Provider:
        def cancel(self, handle):
            data = handle.to_dict()
            events.append(("cancel", data["instance_id"]))
            if data["instance_id"] == "sb-endpoint-unconfirmed":
                raise RuntimeError("cancellation unconfirmed")

        def destroy(self, handle):
            instance_id = handle.to_dict()["instance_id"]
            events.append(("destroy", instance_id))
            if instance_id == "sb-endpoint-unconfirmed":
                raise RuntimeError("endpoint deletion unconfirmed")

    monkeypatch.setattr(providers, "get_provider", lambda _name: Provider())

    attempted = runner_cleanup._drain_cleanup_remotes(spec.run_id)

    assert attempted == {
        ("modal", 1, "sb-endpoint-confirmed", "flash-test-s0-a1", "flash-test"),
        ("modal", 2, "sb-endpoint-only", "flash-test-s0-a2", "flash-test"),
        ("modal", 3, "sb-endpoint-unconfirmed", "flash-test-s0-a3", "flash-test"),
    }
    assert events == [
        ("destroy", "sb-endpoint-confirmed"),
        ("destroy", "sb-endpoint-only"),
        ("destroy", "sb-endpoint-unconfirmed"),
    ]
    raw = runner_status._load_status_json(spec.run_id)
    assert raw[runner_state._CLEANUP_REMOTES_KEY] == [_cleanup_remote(unconfirmed)]
    assert raw["remote"] is None
    assert raw["cleanup_confirmed_remote"] == confirmed


def _retry_snapshot_authorizing(spec, attempt: int, *, infra_used: int = 1, floor: float = 0.0):
    from dataclasses import replace

    from flash.runner.supervise.retry_decision import (
        PersistedRetryDecision,
        RetryPlan,
        RetryState,
    )

    state = RetryState.initial_for_spec(spec)
    if attempt == 0:
        return state.to_snapshot()
    state = replace(
        state,
        infra_used=infra_used,
        usable_vram_floor=floor,
        last_decision=PersistedRetryDecision(
            attempt - 1,
            "poll_error",
            RetryPlan(
                True,
                "retrying allocation (resume from last checkpoint)",
                infra_used,
            ),
        ),
    )
    return state.to_snapshot()


def test_next_attempt_requires_persisted_integer_identity():

    assert runner_status.decode_next_attempt({"next_attempt": 0}) == 0
    assert runner_status.decode_next_attempt({"next_attempt": 7}) == 7
    for raw in ({}, {"next_attempt": True}, {"next_attempt": -1}, {"next_attempt": "1"}):
        with pytest.raises(RuntimeError, match="next attempt identity"):
            runner_status.decode_next_attempt(raw)


def test_handleless_state_without_next_attempt_is_rejected(monkeypatch, tmp_path):
    from flash.core.spec import JobSpec

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(run_id="missing-next-attempt", model="Qwen/Qwen3.5-9B", algorithm="sft")
    runner_state._save_status(
        runner_state.RunStatus(run_id=spec.run_id, state="running", spec=spec.to_dict())
    )
    raw = runner_status._load_status_json(spec.run_id)
    raw.pop(runner_state._NEXT_ATTEMPT_KEY)
    with open(runner_state.runs_file_path(spec.run_id, ".json"), "w") as file:
        json.dump(raw, file)

    with pytest.raises(RuntimeError, match="next attempt identity is missing"):
        runner_attempts.reserve_verified_attempt_launch(spec.run_id)


def test_new_attempt_requires_full_provider_minimum_before_allocation(monkeypatch, tmp_path):
    import io

    import flash.providers.core.allocator as allocator
    from flash.core.spec import GpuSpec, JobSpec
    from flash.runner.supervise import lifecycle

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(
        run_id="wall-minimum",
        model="Qwen/Qwen3.5-9B",
        algorithm="sft",
        gpu=GpuSpec(max_wall_seconds=60),
    )
    runner_state._save_status(
        provisioned_status(spec, state="running", created_at=99.0),
        _run_deadline_at=159.0,
        _next_attempt=0,
    )
    monkeypatch.setattr(runner_lifecycle.time, "time", lambda: 100.0)
    allocations = []
    monkeypatch.setattr(allocator, "allocate", lambda *_args, **_kwargs: allocations.append(True))

    with pytest.raises(RuntimeError, match="60-second minimum provider allowance"):
        lifecycle._run_attempts_supervised(spec, io.StringIO(), source_snapshot=_SOURCE_SNAPSHOT)

    assert allocations == []
    assert runner_status._load_status_json(spec.run_id)[runner_state._NEXT_ATTEMPT_KEY] == 0


def test_reserved_attempt_survives_handleless_restart_without_reusing_zero(monkeypatch, tmp_path):
    from flash.core.spec import GpuSpec, JobSpec

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(
        run_id="reserved-restart",
        model="Qwen/Qwen3.5-9B",
        algorithm="sft",
        gpu=GpuSpec(max_wall_seconds=200),
    )
    runner_state._save_status(
        provisioned_status(spec, state="provisioning", created_at=100.0),
        _run_deadline_at=300.0,
        _next_attempt=0,
    )

    assert (
        runner_deadlines._spec_with_remaining_wall(
            spec, require_provider_minimum=True, now=100.0
        ).gpu.max_wall_seconds
        == 200
    )
    first = runner_attempts.reserve_verified_attempt_launch(spec.run_id)
    assert first is not None
    assert first.attempt == 0
    assert runner_status.get_status(spec.run_id).remote is None
    assert (
        runner_deadlines._spec_with_remaining_wall(
            spec, require_provider_minimum=True, now=180.0
        ).gpu.max_wall_seconds
        == 120
    )
    runner_attempts.release_launch_claim(spec.run_id, first)
    recovered = runner_attempts._reserve_attempt_launch(
        spec.run_id,
        expected_state="provisioning",
        recover_handleless=True,
        provider_clear_confirmed=True,
        expected_stale_claim=first,
        transition_state="provisioning",
    ).claim
    assert recovered is not None
    assert recovered.attempt == 1
    assert recovered.token != first.token
    raw = runner_status._load_status_json(spec.run_id)
    assert raw[runner_state._NEXT_ATTEMPT_KEY] == 2
    assert raw[runner_state._RUN_DEADLINE_AT_KEY] == 300.0


def test_stale_attach_failure_cannot_fail_newer_launch_owner(monkeypatch, tmp_path):
    import io

    from flash.core.spec import GpuSpec, JobSpec

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(
        run_id="stale-attach-failure",
        model="Qwen/Qwen3.5-9B",
        algorithm="sft",
        gpu=GpuSpec(max_wall_seconds=200),
    )
    remote = _modal_remote(
        "endpoint-stale",
        "job-stale",
        attempt=0,
        allocated_gpu="L4",
        allocated_gpu_count=1,
        allocated_usable_vram_gb=24.0,
    )
    status = provisioned_status(spec, state="running", remote=remote)
    status.source_snapshot = _SOURCE_SNAPSHOT
    runner_state._save_status(
        status,
        _run_deadline_at=status.created_at + 200,
        _next_attempt=1,
        _retry_state=_retry_snapshot_authorizing(spec, 1),
    )
    monkeypatch.setattr(runner_artifacts, "stage_environment_package", lambda worker, **_k: worker)
    monkeypatch.setattr(runner_submit, "_persist_effective_worker_spec", lambda _spec: True)
    newer = []

    def replace_owner(_spec, _log, **kwargs):
        stale = kwargs["reserved_claim"]
        runner_attempts.release_launch_claim(spec.run_id, stale)
        replacement = runner_attempts._reserve_attempt_launch(
            spec.run_id,
            expected_state="provisioning",
            recover_handleless=True,
            provider_clear_confirmed=True,
            expected_stale_claim=stale,
            transition_state="provisioning",
        ).claim
        assert replacement is not None
        newer.append(replacement)
        raise RuntimeError("stale supervisor failed")

    monkeypatch.setattr(runner_lifecycle, "_run_training", replace_owner)

    with pytest.raises(RuntimeError, match="stale supervisor failed"):
        runner_attach._resume_after_confirmed_teardown(
            spec.run_id,
            spec,
            remote,
            1,
            _SOURCE_SNAPSHOT,
            io.StringIO(),
        )

    current = runner_status.get_status(spec.run_id)
    raw = runner_status._load_status_json(spec.run_id)
    assert current.state == "provisioning"
    assert current.error is None
    assert raw[runner_state._ACTIVE_LAUNCH_CLAIM_KEY] == newer[0].to_dict()


def test_attach_failed_worker_resumes_with_next_attempt_identity(monkeypatch, tmp_path):
    persisted_attempt = 1
    expected_next = 2
    import io

    from flash.core.spec import GpuSpec, JobSpec
    from flash.providers.core import registry as providers
    from flash.providers.core.base import PollResult

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setattr(runner_state, "RESULTS_DIR", str(tmp_path / "results"))
    spec = JobSpec(
        run_id=f"attach-attempt-{expected_next}",
        model="Qwen/Qwen3.5-9B",
        algorithm="sft",
        gpu=GpuSpec(max_wall_seconds=200),
    )
    remote = _modal_remote(
        "endpoint-old",
        "job-old",
        attempt=persisted_attempt,
        allocated_gpu="L4",
        allocated_gpu_count=1,
        allocated_usable_vram_gb=24.0,
    )
    status = provisioned_status(spec, state="running", created_at=100.0, remote=remote)
    status.source_snapshot = _SOURCE_SNAPSHOT
    runner_state._save_status(
        status,
        _run_deadline_at=300.0,
        _next_attempt=2,
        _retry_state=_retry_snapshot_authorizing(spec, 1),
    )
    monkeypatch.setattr(runner_lifecycle.time, "time", lambda: 100.0)
    poll_walls = []

    class FailedProvider:
        def poll_attempt(self, _handle, poll_spec, *_args, **_kwargs):
            poll_walls.append(poll_spec.gpu.max_wall_seconds)
            return PollResult(False, failure="stalled", detail="worker stopped")

        def cancel(self, _handle):
            return None

        def destroy(self, _handle):
            return None

    monkeypatch.setattr(providers, "get_provider", lambda _name: FailedProvider())
    monkeypatch.setattr(runner_recovery, "_gc_run_sandboxes", lambda _spec: None)
    resumed = []

    def fake_run_training(_spec, _log, **kwargs):
        assert kwargs["reserved_claim"].attempt == expected_next
        runner_status._update(spec.run_id, "running")
        resumed.append(expected_next)

    monkeypatch.setattr(runner_lifecycle, "_run_training", fake_run_training)

    status = runner_attach.attach_run(spec.run_id, log_stream=io.StringIO())

    assert resumed == [expected_next]
    assert poll_walls == [200]
    assert status.state == "running"
    assert status.remote is None


def test_attach_failure_restores_floor_and_skips_equal_cross_provider_candidates(
    monkeypatch, tmp_path
):
    import io

    import flash.providers.core.allocator as allocator
    from flash.core.spec import GpuSpec, JobSpec
    from flash.providers.core import registry as providers
    from flash.providers.core.base import Allocation, Candidate, PollResult

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setattr(runner_state, "RESULTS_DIR", str(tmp_path / "results"))
    spec = JobSpec(
        run_id="attach-floor",
        model="Qwen/Qwen3.5-9B",
        algorithm="grpo",
        gpu=GpuSpec(max_retries=2, max_wall_seconds=200),
    )
    remote = _modal_remote(
        "endpoint-old",
        "job-old",
        attempt=0,
        allocated_gpu="L4",
        allocated_gpu_count=1,
        allocated_usable_vram_gb=24.0,
    )
    status = provisioned_status(spec, state="running", remote=remote)
    status.source_snapshot = _SOURCE_SNAPSHOT
    runner_state._save_status(status, _next_attempt=1)
    candidates = (
        Candidate("modal", "A10", 1.0, 24),
        Candidate("modal", "L4", 1.0, 24),
        Candidate("modal", "H100", 2.0, 80),
    )
    monkeypatch.setattr(
        allocator,
        "allocate",
        lambda *a, **k: Allocation("modal", "A10", 1.0, 12, candidates),
    )
    submitted = []

    class Provider:
        supports_weight_cache = False

        def poll_attempt(self, *_args, **_kwargs):
            # a stall now retries the same shape; poll_error still raises the usable-VRAM floor.
            return PollResult(False, failure="poll_error", detail="worker stopped")

        def cancel(self, _handle):
            return None

        def destroy(self, _handle):
            return None

        def submit_attempt(self, run_spec, *, on_handle, attempt, **_kwargs):
            submitted.append((run_spec.gpu.type, run_spec.gpu.count))
            on_handle(_modal_remote(instance_id=8, attempt=attempt))
            return PollResult(True, metrics={"train_tokens": 1})

    provider = Provider()
    monkeypatch.setattr(providers, "get_provider", lambda _name: provider)
    monkeypatch.setattr(runner_recovery, "_gc_run_sandboxes", lambda _spec: None)

    def resume(run_spec, log, **kwargs):
        runner_lifecycle._run_attempts_supervised(
            run_spec,
            log,
            source_snapshot=kwargs["source_snapshot"],
            reserved_claim=kwargs["reserved_claim"],
        )

    monkeypatch.setattr(runner_lifecycle, "_run_training", resume)

    runner_attach.attach_run(spec.run_id, log_stream=io.StringIO())

    assert submitted == [("H100", 1)]
    raw = runner_status._load_status_json(spec.run_id)
    retry = raw[runner_state._RETRY_STATE_KEY]
    assert retry["usable_vram_floor"] == 24.0
    assert retry["infra_used"] == 1


def test_attach_cache_fallback_restores_exact_shape_and_drops_managed_cache(monkeypatch, tmp_path):
    import io

    import flash.providers.core.allocator as allocator
    from flash.core.spec import GpuSpec, JobSpec
    from flash.providers.core import registry as providers
    from flash.providers.core.base import Allocation, Candidate, PollResult
    from flash.runner.accounting.weight_cache import WEIGHT_CACHE_VOLUME_NAME

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(
        run_id="attach-cache",
        model="Qwen/Qwen3.5-9B",
        algorithm="grpo",
        gpu=GpuSpec(
            type="H100",
            count=2,
            max_retries=1,
            max_wall_seconds=200,
            network_volume=WEIGHT_CACHE_VOLUME_NAME,
            network_volume_gb=100,
        ),
    )
    remote = _modal_remote(
        "endpoint-old",
        "job-old",
        attempt=0,
        allocated_gpu="H100",
        allocated_gpu_count=2,
        allocated_usable_vram_gb=130.4,
    )
    status = provisioned_status(spec, state="running", remote=remote)
    status.source_snapshot = _SOURCE_SNAPSHOT
    runner_state._save_status(status, _next_attempt=1)
    candidates = (
        Candidate("modal", "H100", 1.0, 80, 2),
        Candidate("modal", "B200", 2.0, 180, 1),
    )
    monkeypatch.setattr(
        allocator,
        "allocate",
        lambda *a, **k: Allocation("modal", "H100", 1.0, 12, candidates, 2),
    )
    submitted = []

    class Provider:
        supports_weight_cache = True

        def poll_attempt(self, *_args, **_kwargs):
            return PollResult(False, failure="no_capacity", detail="cached region unavailable")

        def cancel(self, _handle):
            return None

        def destroy(self, _handle):
            return None

        def submit_attempt(self, run_spec, *, on_handle, attempt, **_kwargs):
            submitted.append((run_spec.gpu.type, run_spec.gpu.count, run_spec.gpu.network_volume))
            on_handle(_modal_remote("endpoint-new", "job-new", attempt=attempt))
            return PollResult(True, metrics={"train_tokens": 1})

    provider = Provider()
    monkeypatch.setattr(providers, "get_provider", lambda _name: provider)
    monkeypatch.setattr(runner_recovery, "_gc_run_sandboxes", lambda _spec: None)

    def resume(run_spec, log, **kwargs):
        assert run_spec.gpu.network_volume is None
        runner_lifecycle._run_attempts_supervised(
            run_spec,
            log,
            source_snapshot=kwargs["source_snapshot"],
            reserved_claim=kwargs["reserved_claim"],
        )

    monkeypatch.setattr(runner_lifecycle, "_run_training", resume)

    runner_attach.attach_run(spec.run_id, log_stream=io.StringIO())

    assert submitted == [("H100", 2, None)]
    retry = runner_status._load_status_json(spec.run_id)[runner_state._RETRY_STATE_KEY]
    assert "cache_used" not in retry
    assert retry["drop_weight_cache"] is True
    assert retry["cache_retry_shape"] == ["modal", "H100", 2]


@pytest.mark.parametrize("failure", ["job_failed", "job_preempted"])
def test_nonretryable_attached_failure_tears_down_without_resubmitting(
    monkeypatch, tmp_path, failure
):
    import io

    from flash.core.spec import GpuSpec, JobSpec
    from flash.providers.core import registry as providers
    from flash.providers.core.base import PollResult

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(
        run_id="attach-terminal-failure",
        model="Qwen/Qwen3.5-9B",
        algorithm="sft",
        gpu=GpuSpec(max_retries=2),
    )
    remote = _modal_remote(
        attempt=0,
        allocated_gpu="L4",
        allocated_gpu_count=1,
        allocated_usable_vram_gb=24.0,
    )
    runner_state._save_status(
        provisioned_status(spec, state="running", remote=remote),
        _next_attempt=1,
    )
    teardown = []

    class Provider:
        def poll_attempt(self, *_args, **_kwargs):
            return PollResult(False, failure=failure, detail="worker stopped")

        def cancel(self, _handle):
            teardown.append("cancel")

        def destroy(self, _handle):
            teardown.append("destroy")

    monkeypatch.setattr(providers, "get_provider", lambda _name: Provider())
    monkeypatch.setattr(runner_recovery, "_completed_worker_metrics", lambda *_a, **_k: None)
    monkeypatch.setattr(runner_recovery, "_gc_run_sandboxes", lambda _spec: None)
    monkeypatch.setattr(
        runner_lifecycle,
        "_run_training",
        lambda *_a, **_k: pytest.fail("nonretryable attached failure resubmitted"),
    )

    status = runner_attach.attach_run(spec.run_id, log_stream=io.StringIO())

    assert teardown == ["destroy"]
    assert status.state == "failed"
    retry = runner_status._load_status_json(spec.run_id)[runner_state._RETRY_STATE_KEY]
    assert retry["infra_used"] == 0
    assert retry["oom_used"] == 0


def test_attach_does_not_reset_a_consumed_infrastructure_budget(monkeypatch, tmp_path):
    import io
    from dataclasses import replace

    from flash.core.spec import GpuSpec, JobSpec
    from flash.providers.core import registry as providers
    from flash.providers.core.base import PollResult
    from flash.runner.supervise.retry_decision import (
        PersistedRetryDecision,
        RetryPlan,
        RetryState,
    )

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(
        run_id="attach-consumed-budget",
        model="Qwen/Qwen3.5-9B",
        algorithm="sft",
        gpu=GpuSpec(max_retries=1),
    )
    remote = _modal_remote(
        attempt=5,
        allocated_gpu="H100",
        allocated_gpu_count=1,
        allocated_usable_vram_gb=80.0,
    )
    initial = RetryState.initial_for_spec(spec)
    state = replace(
        initial,
        infra_used=initial.infra_retries,
        usable_vram_floor=24.0,
        last_decision=PersistedRetryDecision(
            4,
            "stalled",
            RetryPlan(
                True,
                "retrying allocation (resume from last checkpoint)",
                initial.infra_retries,
            ),
        ),
    )
    runner_state._save_status(
        provisioned_status(spec, state="running", remote=remote),
        _next_attempt=6,
        _retry_state=state.to_snapshot(),
    )

    class Provider:
        def poll_attempt(self, *_args, **_kwargs):
            # a stall now retries the same shape; poll_error still raises the usable-VRAM floor.
            return PollResult(False, failure="poll_error", detail="worker stopped")

        def cancel(self, _handle):
            return None

        def destroy(self, _handle):
            return None

    monkeypatch.setattr(providers, "get_provider", lambda _name: Provider())
    monkeypatch.setattr(runner_recovery, "_gc_run_sandboxes", lambda _spec: None)
    monkeypatch.setattr(
        runner_lifecycle,
        "_run_training",
        lambda *_a, **_k: pytest.fail("consumed retry budget was reset"),
    )

    status = runner_attach.attach_run(spec.run_id, log_stream=io.StringIO())

    assert status.state == "failed"
    retry = runner_status._load_status_json(spec.run_id)[runner_state._RETRY_STATE_KEY]
    assert retry["infra_used"] == state.infra_retries
    assert retry["usable_vram_floor"] == 80.0


def test_attach_expired_run_adopts_completed_attempt_at_deadline(monkeypatch, tmp_path):
    import io

    import flash.providers.artifacts.channel as hf_artifacts
    from flash.core.spec import GpuSpec, JobSpec, TrainSpec

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setattr(runner_state, "RESULTS_DIR", str(tmp_path / "results"))
    spec = JobSpec(
        run_id="attach-expired-completed",
        model="Qwen/Qwen3.5-9B",
        algorithm="sft",
        train=TrainSpec(epochs=1, hf_repo="org/repo"),
        gpu=GpuSpec(max_wall_seconds=120),
    )
    remote = _modal_remote(instance_id=7, attempt=0, started_ts=101.0)
    runner_state._save_status(
        provisioned_status(spec, state="running", created_at=100.0, remote=remote),
        _run_deadline_at=220.0,
        _next_attempt=1,
    )
    monkeypatch.setattr(runner_lifecycle.time, "time", lambda: 221.0)
    completion_checks = []
    real_completed_metrics = runner_recovery._completed_attempt_metrics

    def artifact_reader(_repo, path, *, deadline_at=None):
        def read(force=False, *, deadline_at=None):
            if path.endswith("/modal_attempt0.json"):
                return (
                    '{"attempt":0,"error":"","ok":true,"retriable":false,'
                    '"run_id":"attach-expired-completed","ts":219.0}'
                )
            if path.endswith("/metrics.json"):
                return '{"wall_seconds":5.0}'
            return None

        return read

    def completed_metrics(*args, **kwargs):
        completion_checks.append((args, kwargs))
        return real_completed_metrics(*args, **kwargs)

    monkeypatch.setattr(hf_artifacts, "make_artifact_text_reader", artifact_reader)
    monkeypatch.setattr(runner_recovery, "_completed_attempt_metrics", completed_metrics)
    monkeypatch.setattr(runner_recovery, "_gc_run_sandboxes", lambda _spec: None)
    monkeypatch.setattr(
        runner_recovery,
        "_destroy_and_confirm_worker",
        lambda *_args, **_kwargs: pytest.fail(
            "completed attempt must not be torn down before adoption"
        ),
    )
    log = io.StringIO()

    status = runner_attach.attach_run(spec.run_id, log_stream=log)

    assert len(completion_checks) == 1
    _, kwargs = completion_checks[0]
    assert kwargs == {
        "provider": "modal",
        "attempt": 0,
        "launch_floor": 101.0,
        "deadline_at": 220.0,
        "log": log,
    }
    assert status.state == "done"
    assert status.remote == remote
    assert status.error is None
    cleanup_remote = runner_status._load_status_json(spec.run_id)[
        runner_state._CLEANUP_REMOTES_KEY
    ][0]
    assert "launch_claim_token" not in cleanup_remote
    assert cleanup_remote["instance_id"] == remote["instance_id"]
    assert "adopted a completed attempt at the wall deadline" in log.getvalue()


def test_attach_adoption_prices_a_multi_card_run_for_every_card(monkeypatch, tmp_path):
    import io

    import flash.providers.artifacts.channel as hf_artifacts
    from flash.core.spec import GpuSpec, JobSpec, TrainSpec

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setattr(runner_state, "RESULTS_DIR", str(tmp_path / "results"))
    spec = JobSpec(
        run_id="attach-adopt-multicard",
        model="Qwen/Qwen3.5-9B",
        algorithm="sft",
        train=TrainSpec(epochs=1, hf_repo="org/repo"),
        gpu=GpuSpec(max_wall_seconds=120),
    )
    remote = _modal_remote(
        instance_id=7,
        attempt=0,
        started_ts=101.0,
        allocated_gpu="L4",
        allocated_gpu_count=4,
    )
    runner_state._save_status(
        provisioned_status(spec, state="running", created_at=100.0, remote=remote),
        _run_deadline_at=220.0,
        _next_attempt=1,
    )
    monkeypatch.setattr(runner_lifecycle.time, "time", lambda: 221.0)

    def artifact_reader(_repo, path, *, deadline_at=None):
        def read(force=False, *, deadline_at=None):
            if path.endswith("/modal_attempt0.json"):
                return (
                    '{"attempt":0,"error":"","ok":true,"retriable":false,'
                    '"run_id":"attach-adopt-multicard","ts":219.0}'
                )
            if path.endswith("/metrics.json"):
                # exactly what the worker writes: a wall, and nothing about the allocation.
                return '{"wall_seconds":3600.0}'
            return None

        return read

    adopted = {}
    real_adopt = runner_recovery._adopt_completed_attempt

    def capture_adopt(run_id, adopt_spec, expected_remote, metrics, **kwargs):
        adopted.update(metrics)
        return real_adopt(run_id, adopt_spec, expected_remote, metrics, **kwargs)

    monkeypatch.setattr(hf_artifacts, "make_artifact_text_reader", artifact_reader)
    monkeypatch.setattr(runner_recovery, "_adopt_completed_attempt", capture_adopt)
    monkeypatch.setattr(runner_recovery, "_gc_run_sandboxes", lambda _spec: None)

    status = runner_attach.attach_run(spec.run_id, log_stream=io.StringIO())

    assert status.state == "done"
    assert adopted["allocated_gpu_count"] == 4, (
        "an adopted multi-card run reached persistence with no card count, so its wall prices "
        "as a single card"
    )
    assert adopted["allocated_gpu"] == "L4"
    # and the substrate that billed it. _gpu_rate falls back to whichever configured provider
    # offers the class, so without this the run is priced on a provider that never ran it.
    assert adopted["allocated_provider"] == "modal", (
        "an adopted sandbox run reached persistence with no provider, so it is priced on whichever "
        "provider the plane happens to try first"
    )


def test_attach_poll_success_carries_the_whole_allocation_stamp(monkeypatch):
    import io
    from types import SimpleNamespace

    import flash.runner.supervise.attach as attach
    from flash.providers.core.base import JobHandle

    remote = _modal_remote(allocated_gpu="L4", allocated_gpu_count=4)
    context = attach._AttachContext(
        worker_spec=None,
        persisted_remote=remote,
        handle=JobHandle.from_dict(_complete_modal_remote(provider="modal", instance_id=7)),
        recovered_attempt=0,
        next_attempt=1,
        source_snapshot=None,
        launch_claim_token="claim-0",
    )
    result = SimpleNamespace(ok=True, metrics={"wall_seconds": 3600.0})
    adopted = {}
    # `_adopt_attached_poll_result` imports the adopter from its owning module at call time, so the
    # patch has to land there rather than on a name bound into `attach`.

    monkeypatch.setattr(
        runner_recovery,
        "_adopt_completed_attempt",
        lambda *_a, **_k: adopted.update(result.metrics) or True,
    )

    attach._adopt_attached_poll_result("attach-poll-multicard", context, result, io.StringIO())

    assert adopted["allocated_gpu"] == "L4"
    assert adopted["allocated_gpu_count"] == 4
    assert adopted["allocated_provider"] == "modal", (
        "a polled sandbox run reached persistence with no provider, so its wall is priced at "
        "whichever provider offers the class rather than the one that billed it"
    )


def test_attach_success_marker_with_lagging_metrics_stays_pending(monkeypatch, tmp_path):
    import io

    import flash.runner.supervise.attach as attach
    from flash.core.spec import GpuSpec, JobSpec, TrainSpec

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(
        run_id="attach-metrics-pending",
        model="Qwen/Qwen3.5-9B",
        algorithm="sft",
        train=TrainSpec(hf_repo="org/repo"),
        gpu=GpuSpec(max_wall_seconds=120),
    )
    remote = _modal_remote(instance_id=7, attempt=0, started_ts=101.0)
    runner_state._save_status(
        provisioned_status(spec, state="running", created_at=100.0, remote=remote),
        _run_deadline_at=220.0,
        _next_attempt=1,
    )
    monkeypatch.setattr(runner_lifecycle.time, "time", lambda: 221.0)
    monkeypatch.setattr(
        runner_recovery,
        "_completed_attempt_metrics",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            runner_recovery._CompletedAttemptPending("successful marker; waiting for metrics.json")
        ),
    )
    scheduled = []
    monkeypatch.setattr(
        attach,
        "_schedule_attach_reconciliation",
        lambda *args, **kwargs: scheduled.append((args, kwargs)) or True,
    )

    status = runner_attach.attach_run(spec.run_id, log_stream=io.StringIO())

    assert status.state == "running"
    assert status.remote == remote
    assert len(scheduled) == 1


def test_attach_expired_run_does_not_poll_or_resubmit(monkeypatch, tmp_path):
    import io

    from flash.core.spec import GpuSpec, JobSpec
    from flash.providers.core import registry as providers

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(
        run_id="attach-expired",
        model="Qwen/Qwen3.5-9B",
        algorithm="sft",
        gpu=GpuSpec(max_wall_seconds=120),
    )
    runner_state._save_status(
        provisioned_status(
            spec,
            state="running",
            created_at=100.0,
            remote=_modal_remote("sb-endpoint-old", "job-old", attempt=0),
        ),
        _run_deadline_at=220.0,
        _next_attempt=1,
    )
    monkeypatch.setattr(runner_lifecycle.time, "time", lambda: 221.0)
    polled = []
    resumed = []
    teardown = []
    gc_runs = []
    completion_checks = []
    monkeypatch.setattr(
        runner_recovery,
        "_completed_attempt_metrics",
        lambda *args, **kwargs: completion_checks.append((args, kwargs)) or None,
    )

    class Provider:
        def poll_attempt(self, *_args, **_kwargs):
            polled.append(True)
            raise AssertionError("expired recovery must not poll")

        def cancel(self, handle):
            teardown.append(("cancel", handle.to_dict()))

        def destroy(self, handle):
            teardown.append(("destroy", handle.to_dict()))

    monkeypatch.setattr(providers, "get_provider", lambda _name: Provider())
    monkeypatch.setattr(
        runner_recovery,
        "_gc_run_sandboxes",
        lambda cleanup_spec: gc_runs.append(cleanup_spec.run_id),
    )
    monkeypatch.setattr(
        runner_lifecycle, "_run_training", lambda *_args, **_kwargs: resumed.append(True)
    )

    status = runner_attach.attach_run(spec.run_id, log_stream=io.StringIO())

    assert polled == []
    assert resumed == []
    assert len(completion_checks) == 1
    assert completion_checks[0][1]["attempt"] == 0
    assert [action for action, _handle in teardown] == ["destroy"]
    assert gc_runs == [spec.run_id]
    assert status.state == "failed"
    assert status.remote is None
    assert status.cleanup_confirmed_remote["instance_id"] == "sb-endpoint-old"
    assert "deadline exhausted" in status.error


def test_attach_expired_run_retains_handle_when_teardown_is_unconfirmed(monkeypatch, tmp_path):
    import io

    from flash.core.spec import GpuSpec, JobSpec
    from flash.providers.core import registry as providers

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(
        run_id="attach-expired-unconfirmed",
        model="Qwen/Qwen3.5-9B",
        gpu=GpuSpec(max_wall_seconds=120),
    )
    remote = _modal_remote("endpoint-old", "job-old", attempt=0)
    runner_state._save_status(
        provisioned_status(spec, state="running", created_at=100.0, remote=remote),
        _run_deadline_at=220.0,
        _next_attempt=1,
    )
    monkeypatch.setattr(runner_lifecycle.time, "time", lambda: 221.0)

    class Provider:
        def cancel(self, _handle):
            return None

        def destroy(self, _handle):
            raise RuntimeError("teardown unconfirmed")

        def poll_attempt(self, *_args, **_kwargs):
            raise AssertionError("expired recovery must not poll")

    monkeypatch.setattr(providers, "get_provider", lambda _name: Provider())
    monkeypatch.setattr(runner_recovery, "_gc_run_sandboxes", lambda _spec: None)
    resumed = []
    monkeypatch.setattr(
        runner_lifecycle, "_run_training", lambda *_args, **_kwargs: resumed.append(True)
    )

    status = runner_attach.attach_run(spec.run_id, log_stream=io.StringIO())

    assert resumed == []
    assert status.state == "failed"
    assert status.remote == remote
    assert "deadline exhausted" in status.error


def test_fail_blocked_recovery_adopts_completed_handleless_attempt(monkeypatch, tmp_path):
    import flash.server.platform.runtime as runtime
    from flash.core.spec import JobSpec

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setattr(runner_state, "RESULTS_DIR", str(tmp_path / "results"))
    spec = JobSpec(run_id="blocked-complete", model="Qwen/Qwen3.5-9B", algorithm="sft")
    runner_state._save_status(
        runner_state.RunStatus(
            run_id=spec.run_id,
            state="provisioning",
            spec=spec.to_dict(),
            created_at=100.0,
        ),
        _run_deadline_at=86500.0,
        _next_attempt=1,
    )
    monkeypatch.setattr(
        runtime,
        "_handleless_completed_metrics",
        lambda *_args, **_kwargs: {"wall_seconds": 5.0},
    )

    assert runtime._fail_blocked_recovery(spec, "recovery blocked") is True

    status = runner_status.get_status(spec.run_id)
    assert status.state == "done"
    assert status.remote is None
    assert status.error is None


def test_fail_blocked_recovery_keeps_success_with_lagging_metrics_pending(monkeypatch, tmp_path):
    import flash.server.platform.runtime as runtime
    from flash.core.spec import JobSpec

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(run_id="blocked-pending", model="Qwen/Qwen3.5-9B", algorithm="sft")
    runner_state._save_status(
        runner_state.RunStatus(
            run_id=spec.run_id,
            state="provisioning",
            spec=spec.to_dict(),
        ),
        _next_attempt=1,
    )
    monkeypatch.setattr(
        runtime,
        "_handleless_completed_metrics",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            runner_recovery._CompletedAttemptPending("successful marker; waiting for metrics.json")
        ),
    )

    assert runtime._fail_blocked_recovery(spec, "recovery blocked") is False
    status = runner_status.get_status(spec.run_id)
    assert status.state == "provisioning"
    assert status.remote is None
    assert status.error is None


def _fake_recovery_thread(monkeypatch, runtime):
    started = []
    monkeypatch.setattr(runner_reporting, "_report_status", lambda _status: None)

    monkeypatch.setattr(runner_lifecycle, "_run_job_background", lambda *args: started.append(args))
    return started


def test_two_handleless_observers_share_one_prelaunch_claim(monkeypatch, tmp_path):
    import flash.server.platform.runtime as runtime
    from flash.core.spec import GpuSpec, JobSpec

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(
        run_id="handleless-two-observers",
        model="Qwen/Qwen3.5-9B",
        algorithm="sft",
        gpu=GpuSpec(max_retries=1),
    )
    status = provisioned_status(spec, state="provisioning")
    status.source_snapshot = _SOURCE_SNAPSHOT
    runner_state._save_status(status)
    started = _fake_recovery_thread(monkeypatch, runtime)

    assert runtime._start_handleless_resubmit(spec, "provisioning") is True
    assert runtime._start_handleless_resubmit(spec, "provisioning") is None

    assert len(started) == 1
    claim = started[0][2]
    assert claim.attempt == 0
    retry_state = runner_status._load_status_json(spec.run_id)[runner_state._RETRY_STATE_KEY]
    assert retry_state["infra_used"] == 0
    assert retry_state["last_decision"] is None
    raw = runner_status._load_status_json(spec.run_id)
    assert raw[runner_state._NEXT_ATTEMPT_KEY] == 1
    assert raw[runner_state._ACTIVE_LAUNCH_CLAIM_KEY] == claim.to_dict()


def test_full_training_queue_does_not_reserve_handleless_launch(monkeypatch, tmp_path):
    import flash.server.platform.runtime as runtime
    from flash._internal.background import Limits, Supervisor
    from flash.core.spec import JobSpec

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(run_id="full-training", model="Qwen/Qwen3.5-9B", algorithm="sft")
    status = provisioned_status(spec, state="provisioning")
    status.source_snapshot = _SOURCE_SNAPSHOT
    runner_state._save_status(status)
    owner = Supervisor({"training": Limits(1, 1)})
    try:
        with owner.bind(), owner.reserve(("run", "other"), "training"):
            assert runtime._enqueue_resubmit(spec) is False
        raw = runner_status._load_status_json(spec.run_id)
        assert runner_state._ACTIVE_LAUNCH_CLAIM_KEY not in raw
        assert raw[runner_state._NEXT_ATTEMPT_KEY] == 0
    finally:
        owner.close(1)


def test_handleless_stale_claim_is_replaced_by_a_new_attempt_without_spending_budget(
    monkeypatch, tmp_path
):
    # Live incident (2026-12-07): the replacement reused the dead owner's attempt number, read that
    # attempt's own terminal marker as unverifiable and failed six runs without a retry.
    import flash.server.platform.runtime as runtime
    from flash.core.spec import JobSpec

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(run_id="stale-handleless-claim", model="Qwen/Qwen3.5-9B", algorithm="sft")
    status = provisioned_status(spec, state="provisioning")
    status.source_snapshot = _SOURCE_SNAPSHOT
    runner_state._save_status(status)
    original = runner_attempts.reserve_verified_attempt_launch(spec.run_id)
    assert original is not None
    runner_attempts.release_launch_claim(spec.run_id, original)
    started = _fake_recovery_thread(monkeypatch, runtime)

    assert runtime._start_handleless_resubmit(spec, "provisioning") is True

    replacement = started[0][2]
    assert original.attempt == 0
    assert replacement.attempt == 1
    assert replacement.token != original.token
    retry_state = runner_status._load_status_json(spec.run_id)[runner_state._RETRY_STATE_KEY]
    assert retry_state["infra_used"] == 0, "a control-plane takeover must not spend retry budget"
    assert retry_state["last_decision"]["attempt"] == 0
    assert retry_state["last_decision"]["plan"]["retry"] is True
    assert runner_status._load_status_json(spec.run_id)[runner_state._NEXT_ATTEMPT_KEY] == 2


def test_repeated_takeovers_always_launch_fresh_attempts_within_budget(monkeypatch, tmp_path):
    # A Spot run can sit in the queue (holding its launch claim) across many plane rollovers. Each
    # takeover must get a fresh attempt number, and none may spend the run's retry budget.
    from flash.core.spec import JobSpec

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(run_id="many-takeovers", model="Qwen/Qwen3.5-9B", algorithm="sft")
    runner_state._save_status(
        runner_state.RunStatus(run_id=spec.run_id, state="provisioning", spec=spec.to_dict())
    )
    claim = runner_attempts.reserve_verified_attempt_launch(spec.run_id)
    assert claim is not None
    attempts = [claim.attempt]
    for _ in range(8):
        runner_attempts.release_launch_claim(spec.run_id, claim)
        claim = runner_attempts.reserve_handleless_recovery_launch(
            spec.run_id,
            expected_state="provisioning",
            provider_clear_confirmed=True,
            expected_stale_claim=claim,
        ).claim
        assert claim is not None
        attempts.append(claim.attempt)
    assert attempts == list(range(9))
    raw = runner_status._load_status_json(spec.run_id)
    assert raw[runner_state._RETRY_STATE_KEY]["infra_used"] == 0
    runner_attempts.release_launch_claim(spec.run_id, claim)


def test_successful_supervision_settles_the_terminal_remote(monkeypatch, tmp_path):
    """A successful run must tear the provider handle down and clear the remote.

    Best-effort garbage collection cannot replace confirmed settlement. A crash before the run
    reaches `done` must not leave a remote handle that can relaunch already completed work.
    """
    from flash.core.spec import JobSpec
    from flash.runner.supervise import execution

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(run_id="settle-on-success", model="Qwen/Qwen3.5-9B", algorithm="sft")
    # a lambda handle: no endpoint_id, so gc_seen_sandboxes would reap nothing here.
    remote = _modal_remote()
    status = provisioned_status(spec, state="running", remote=remote)
    status.source_snapshot = _SOURCE_SNAPSHOT
    runner_state._save_status(status)

    torn_down = []
    monkeypatch.setattr(
        runner_recovery,
        "_destroy_and_confirm_worker",
        lambda handle, run_id: torn_down.append(run_id) or True,
    )

    ctx = types.SimpleNamespace(
        spec=spec,
        last_handle=dict(remote),
        seen_sandboxes={},
        raise_if_cancelled=lambda: None,
    )
    # enter through the success return, not the helper: the regression this guards was the success
    # path losing its settlement call while the helper itself still worked.
    metrics = execution._return_success_metrics(
        ctx, (types.SimpleNamespace(ok=True, metrics={}), None, (), False)
    )

    assert metrics == {}
    assert torn_down == [spec.run_id], "a successful attempt must tear its provider handle down"
    raw = runner_status._load_status_json(spec.run_id)
    assert raw["remote"] is None, "confirmed teardown must clear the remote off the record"
    assert raw.get("cleanup_confirmed_remote") == remote


def test_lost_ownership_failure_releases_the_launch_lease(monkeypatch, tmp_path):
    """A failure report that loses ownership must not strand this process's launch lease.

    `decide_attempt_failure` returns none when the caller no longer owns the attempt. That exit
    happens before the decision is persisted, so it must still drop the local flock: the caller
    clears its claim reference either way, so nothing downstream can consume the lease afterwards.
    Leaving it held keeps `claim_is_live` true for the process lifetime and blocks handleless
    recovery of a run that is still nonterminal.
    """
    from flash.core.spec import JobSpec
    from flash.runner.lifecycle import claim_lock
    from flash.runner.supervise.retry_decision import FailureObservation

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(run_id="lost-ownership-lease", model="Qwen/Qwen3.5-9B", algorithm="sft")
    status = provisioned_status(spec, state="provisioning")
    status.source_snapshot = _SOURCE_SNAPSHOT
    runner_state._save_status(status)

    claim = runner_attempts.reserve_verified_attempt_launch(spec.run_id)
    assert claim is not None
    assert claim_lock.owned_locally(spec.run_id, claim.token) is True

    # a competing owner takes the attempt over, so this caller's report loses the ownership check.
    runner_state._save_status(
        runner_status._run_status_from_json(runner_status._load_status_json(spec.run_id)),
        _active_launch_claim=None,
    )

    plan = runner_attempts.decide_attempt_failure(
        spec.run_id,
        claim_token=claim.token,
        expected_remote=None,
        observation=FailureObservation("poll_error"),
        attempt=claim.attempt,
    )

    assert plan is None
    # the lease must be gone: the caller drops its claim reference on this path, so a retained
    # flock could never be released by the submission `finally` fallback.
    assert claim_lock.owned_locally(spec.run_id, claim.token) is False


def test_attach_clear_and_reserve_is_atomic_against_second_observer(monkeypatch, tmp_path):
    from flash.core.spec import JobSpec

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(run_id="attach-clear-reserve", model="Qwen/Qwen3.5-9B", algorithm="sft")
    remote = _modal_remote(attempt=0)
    status = provisioned_status(spec, state="running", remote=remote)
    status.source_snapshot = _SOURCE_SNAPSHOT
    retry_snapshot = _retry_snapshot_authorizing(spec, 1)
    runner_state._save_status(status, _next_attempt=1, _retry_state=retry_snapshot)

    winner = runner_attempts.reserve_verified_attempt_launch(
        spec.run_id,
        expected_remote=remote,
        expected_next_attempt=1,
        transition_state="provisioning",
    )
    loser = runner_attempts.reserve_verified_attempt_launch(
        spec.run_id,
        expected_remote=remote,
        expected_next_attempt=1,
        transition_state="provisioning",
    )

    assert winner is not None
    assert winner.attempt == 1
    assert loser is None
    raw = runner_status._load_status_json(spec.run_id)
    assert raw["remote"] is None
    assert raw[runner_state._NEXT_ATTEMPT_KEY] == 2
    assert raw[runner_state._ACTIVE_LAUNCH_CLAIM_KEY] == winner.to_dict()


def test_recovery_launch_cas_requires_exact_snapshot_and_attempt(monkeypatch, tmp_path):
    from flash.core.spec import JobSpec

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(run_id="recovery-cas", model="Qwen/Qwen3.5-9B", algorithm="sft")
    runner_state._save_status(
        runner_state.RunStatus(run_id=spec.run_id, state="queued", spec=spec.to_dict())
    )
    assert (
        runner_attempts._reserve_attempt_launch(
            spec.run_id,
            expected_state="queued",
            expected_next_attempt=1,
        ).claim
        is None
    )
    claim = runner_attempts._reserve_attempt_launch(
        spec.run_id,
        expected_state="queued",
        expected_next_attempt=0,
    ).claim
    assert claim is not None
    assert claim.attempt == 0


@pytest.mark.parametrize("status_read_fails", [False, True])
def test_recover_runs_defers_when_resubmit_waits_for_metrics(
    monkeypatch, tmp_path, status_read_fails
):
    import flash.server.platform.runtime as runtime
    from flash.core.spec import JobSpec
    from flash.providers.core import registry as providers

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(run_id="recover-pending", model="Qwen/Qwen3.5-9B", algorithm="sft")
    runner_state._save_status(
        runner_state.RunStatus(run_id=spec.run_id, state="provisioning", spec=spec.to_dict())
    )
    monkeypatch.setattr(runtime.db, "all_runs", lambda: [{"run_id": spec.run_id}])
    monkeypatch.setattr(runner_cleanup, "_drain_cleanup_remotes", lambda _run_id: None)
    monkeypatch.setattr(runner_recovery, "_gc_run_sandboxes", lambda _spec: None)
    monkeypatch.setattr(
        runner_preparation, "_mark_warmstart_source", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(
        runner_status, "effective_spec_from_status", lambda _status, **_kwargs: spec
    )
    monkeypatch.setattr(providers, "configured_providers", list)
    monkeypatch.setattr(runtime, "_recovery_block_reason", lambda _spec: None)
    monkeypatch.setattr(runtime, "_confirm_run_clear", lambda _spec: True)
    resubmit_attempted = {"value": False}

    def start_resubmit(*_args, **_kwargs):
        resubmit_attempted["value"] = True
        return False

    real_get_status = runtime.get_status

    def get_status(run_id):
        if status_read_fails and resubmit_attempted["value"]:
            raise OSError("status store unavailable")
        return real_get_status(run_id)

    monkeypatch.setattr(runtime, "_enqueue_resubmit", start_resubmit)
    monkeypatch.setattr(runtime, "get_status", get_status)
    started = []

    from flash._internal.background import current_supervisor

    monkeypatch.setattr(
        current_supervisor(),
        "submit",
        lambda key, lane, target, **kwargs: started.append((key, lane, target)) or True,
    )

    runtime.recover_runs()

    assert len(started) == 1
    key, lane, target = started[0]
    assert key == ("retry", spec.run_id)
    assert lane == "recovery"
    assert target.func is runtime._reconcile_handleless_run
    assert target.args == (spec,)


@pytest.mark.parametrize("retired_model", _RETIRED_MODELS)
def test_recover_runs_tears_down_a_handle_backed_run_whose_model_was_removed(
    monkeypatch, tmp_path, retired_model
):
    # a model dropped from the catalog while one of its runs is still nonterminal: the
    # persisted spec remains structurally parseable, but catalog eligibility fails on the new build.
    # dispatching attach_run would otherwise leave the run active long enough to reach provider work,
    # so startup recovery must fail it and remove the resource before dispatch.
    import flash.server.platform.runtime as runtime
    from flash.core.spec import JobSpec
    from flash.providers.core import registry as providers

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    remote = _complete_modal_remote(provider="modal", endpoint_id="ep-stale", attempt=0)
    runner_state._save_status(
        runner_state.RunStatus(
            run_id="recover-unparseable",
            state="running",
            spec=JobSpec(
                run_id="recover-unparseable", model="Qwen/Qwen3.5-9B", algorithm="sft"
            ).to_dict(),
            remote=dict(remote),
        )
    )
    # write a current model first, then sabotage the stored public spec to match a run persisted by
    # the old catalog. structural parsing still succeeds, so only the new eligibility guard catches it.
    stored_path = runner_state.runs_file_path("recover-unparseable", ".json")
    with open(stored_path, encoding="utf-8") as handle:
        stored = json.load(handle)
    stored["spec"]["model"] = retired_model
    with open(stored_path, "w", encoding="utf-8") as handle:
        json.dump(stored, handle)
    assert JobSpec.from_dict(stored["spec"]).model == retired_model
    with pytest.raises(ValueError, match="unsupported model"):
        runner_status.effective_spec_from_status(runner_status.get_status("recover-unparseable"))
    monkeypatch.setattr(runtime.db, "all_runs", lambda: [{"run_id": "recover-unparseable"}])
    monkeypatch.setattr(runner_cleanup, "_drain_cleanup_remotes", lambda _run_id: None)
    monkeypatch.setattr(providers, "configured_providers", list)
    torn: list[tuple[dict, str]] = []

    def fake_teardown(handle, run_id):
        torn.append((dict(handle), run_id))
        return True

    monkeypatch.setattr(
        "flash.runner.supervise.recovery._destroy_and_confirm_worker", fake_teardown
    )
    attached: list[str] = []
    monkeypatch.setattr(runner_reporting, "_report_status", lambda status: None)
    monkeypatch.setattr(runner_attach, "attach_run", lambda rid: attached.append(rid))

    from flash._internal.background import current_supervisor

    monkeypatch.setattr(
        current_supervisor(), "submit", lambda key, lane, target, **kwargs: target() or True
    )

    runtime.recover_runs()

    assert attached == []
    assert torn == [(remote, "recover-unparseable")]
    status = runner_status.get_status("recover-unparseable")
    assert status.state == "failed"
    assert "persisted spec cannot be activated" in (status.error or "")


@pytest.mark.parametrize("cleanup_fails", [False, True])
@pytest.mark.parametrize("retired_model", _RETIRED_MODELS)
def test_recover_runs_rejects_handleless_removed_model_before_resubmit_or_gc(
    monkeypatch, tmp_path, retired_model, cleanup_fails
):
    import flash.server.platform.runtime as runtime
    from flash.core.spec import JobSpec
    from flash.providers.core import registry as providers

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(run_id="retired-handleless", model="Qwen/Qwen3.5-9B", algorithm="sft")
    runner_state._save_status(
        runner_state.RunStatus(run_id=spec.run_id, state="provisioning", spec=spec.to_dict())
    )
    path = runner_state.runs_file_path(spec.run_id, ".json")
    with open(path, encoding="utf-8") as handle:
        stored = json.load(handle)
    stored["spec"]["model"] = retired_model
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(stored, handle)

    monkeypatch.setattr(runtime.db, "all_runs", lambda: [{"run_id": spec.run_id}])
    monkeypatch.setattr(providers, "configured_providers", list)
    monkeypatch.setattr(runner_cleanup, "_drain_cleanup_remotes", lambda _run_id: None)
    monkeypatch.setattr(
        runner_recovery,
        "_gc_run_sandboxes",
        lambda _spec: pytest.fail("removed model reached active endpoint gc"),
    )
    monkeypatch.setattr(
        runner_attach, "attach_run", lambda _run_id: pytest.fail("attach dispatched")
    )
    monkeypatch.setattr(
        runtime,
        "_start_handleless_resubmit",
        lambda *_args, **_kwargs: pytest.fail("resubmit"),
    )
    terminated = []

    def cleanup(run_id):
        terminated.append(run_id)
        if cleanup_fails:
            raise RuntimeError("temporary Modal outage")

    monkeypatch.setattr("flash.providers.core.registry.terminate_persisted_resources", cleanup)

    from flash._internal.background import current_supervisor

    monkeypatch.setattr(
        current_supervisor(), "submit", lambda key, lane, target, **kwargs: target() or True
    )

    runtime.recover_runs()

    assert terminated == [spec.run_id]
    status = runner_status.get_status(spec.run_id)
    assert status.state == "failed"
    assert "unsupported model" in (status.error or "")


def test_unparseable_spec_retries_a_teardown_it_could_not_confirm(monkeypatch, tmp_path):
    # when `_destroy_and_confirm_worker` cannot confirm the delete, the handle is recorded for the
    # cleanup drain -- but this run's drain was already dispatched at the top of the loop and had
    # snapshotted an empty list, and it returns early on empty. so the record sat there with nothing
    # scheduled to retry it, and the worker kept billing until the next restart.
    import flash.server.platform.runtime as runtime
    from flash.core.spec import JobSpec
    from flash.providers.core import registry as providers

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    # a COMPLETE handle: `_record_cleanup_remote` drops anything it cannot resolve to an exact
    # provider resource identity, so a partial one would make this test pass for the wrong reason.
    remote = _complete_modal_remote(
        provider="modal",
        endpoint_id="ep-unconfirmed",
        endpoint_name="flash-recover-unconfirmed",
        key_fingerprint="rpk-" + "0" * 64,
        attempt=0,
        started_ts=1.0,
    )
    assert runner_cleanup._remote_resource_identity(remote) is not None
    runner_state._save_status(
        runner_state.RunStatus(
            run_id="recover-unconfirmed",
            state="running",
            spec=JobSpec(
                run_id="recover-unconfirmed", model="Qwen/Qwen3.5-9B", algorithm="sft"
            ).to_dict(),
            remote=dict(remote),
        )
    )
    stored_path = runner_state.runs_file_path("recover-unconfirmed", ".json")
    with open(stored_path, encoding="utf-8") as handle:
        stored = json.load(handle)
    stored["spec"]["algorithm"] = "retired-algorithm"
    with open(stored_path, "w", encoding="utf-8") as handle:
        json.dump(stored, handle)
    monkeypatch.setattr(runtime.db, "all_runs", lambda: [{"run_id": "recover-unconfirmed"}])
    monkeypatch.setattr(providers, "configured_providers", list)

    torn: list[str] = []

    def fake_teardown(handle, run_id):
        # the direct teardown is handed the raw dict; the drain rebuilds a JobHandle from the
        # persisted record, so the two call sites are distinguishable here.
        torn.append("drain" if hasattr(handle, "provider") else "direct")
        return False  # unconfirmed, both times: this is the case that records for the drain

    monkeypatch.setattr(
        "flash.runner.supervise.recovery._destroy_and_confirm_worker", fake_teardown
    )
    monkeypatch.setattr(runner_attach, "attach_run", lambda rid: None)
    # persisting a cleanup record reports the new status, which blocks on its reporter thread. that
    # thread is real in production; here the fake below would stand in for it and never run.
    monkeypatch.setattr(runner_reporting, "_report_status", lambda status: None)

    from flash._internal.background import current_supervisor

    monkeypatch.setattr(
        current_supervisor(), "submit", lambda key, lane, target, **kwargs: target() or True
    )

    runtime.recover_runs()

    # the drain runs twice: once before the teardown (nothing recorded yet, so it tears down
    # nothing) and once after, which is the retry. without the second dispatch the sequence is
    # ["direct"] and the recorded resource is never attempted at all.
    assert torn == ["direct", "drain"]
    # and it is still recorded, because the retry did not confirm the delete either -- so the next
    # restart's drain will find it and try again, rather than the record being dropped unconfirmed.
    with open(stored_path, encoding="utf-8") as handle:
        assert json.load(handle)["cleanup_remotes"] == [remote]


def test_deferred_handleless_loop_resubmits_when_clear_before_deadline(monkeypatch, tmp_path):
    import time as time_mod

    import flash.server.platform.runtime as runtime
    from flash.core.spec import JobSpec

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec.from_dict(
        {
            "run_id": "deferred-clear",
            "model": "Qwen/Qwen3.5-9B",
            "algorithm": "grpo",
            "train": {"epochs": 1},
        }
    )
    runner_state._save_status(
        runner_state.RunStatus(run_id=spec.run_id, state="provisioning", spec=spec.to_dict())
    )
    checks = iter([False, True])
    monkeypatch.setattr(runtime, "_confirm_run_clear", lambda _spec: next(checks))
    monkeypatch.setattr(runner_deadlines, "_load_run_deadline_at", lambda _run_id: 1000.0)
    monkeypatch.setattr(time_mod, "time", lambda: 100.0)
    monkeypatch.setattr(time_mod, "sleep", lambda _seconds: None)
    started = []
    monkeypatch.setattr(
        runtime,
        "_enqueue_resubmit",
        lambda *args, **kwargs: started.append((args, kwargs)) or True,
    )

    _drive_retries(lambda: runtime._reconcile_handleless_run(spec))

    assert started == [((spec,), {})]
    assert runner_status.get_status(spec.run_id).state == "provisioning"


def test_deferred_handleless_loop_waits_through_provider_minimum_window(monkeypatch, tmp_path):
    import time as time_mod

    import flash.server.platform.runtime as runtime
    from flash.core.spec import GpuSpec, JobSpec

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(
        run_id="deferred-minimum-window",
        model="Qwen/Qwen3.5-9B",
        algorithm="sft",
        gpu=GpuSpec(max_wall_seconds=120),
    )
    status = provisioned_status(spec, state="provisioning", created_at=10.0)
    status.source_snapshot = _SOURCE_SNAPSHOT
    runner_state._save_status(
        status,
        _run_deadline_at=130.0,
        _next_attempt=0,
    )
    clock = {"now": 100.0}
    monkeypatch.setattr(time_mod, "time", lambda: clock["now"])
    monkeypatch.setattr(runtime, "_confirm_run_clear", lambda _spec: True)
    monkeypatch.setattr(runtime, "_handleless_completed_metrics", lambda *a, **k: None)
    failures = []
    real_fail = runner_cleanup._compare_and_fail_remote

    def record_failure(*args, **kwargs):
        failures.append(clock["now"])
        return real_fail(*args, **kwargs)

    def advance(seconds):
        assert runner_status.get_status(spec.run_id).state == "provisioning"
        clock["now"] += seconds

    monkeypatch.setattr(runner_cleanup, "_compare_and_fail_remote", record_failure)
    monkeypatch.setattr(time_mod, "sleep", advance)

    _drive_retries(lambda: runtime._reconcile_handleless_run(spec))

    status = runner_status.get_status(spec.run_id)
    assert failures == [130.0]
    assert status.state == "failed"


def test_deferred_handleless_loop_reconciles_after_resubmit_cas_loss(monkeypatch, tmp_path):
    import time as time_mod

    import flash.server.platform.runtime as runtime
    from flash.core.spec import JobSpec

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(run_id="deferred-cas-loss", model="Qwen/Qwen3.5-9B", algorithm="sft")
    runner_state._save_status(
        runner_state.RunStatus(run_id=spec.run_id, state="provisioning", spec=spec.to_dict())
    )
    monkeypatch.setattr(runtime, "_confirm_run_clear", lambda _spec: True)
    monkeypatch.setattr(runner_deadlines, "_load_run_deadline_at", lambda _run_id: 1000.0)
    monkeypatch.setattr(time_mod, "time", lambda: 100.0)
    sleeps = []
    monkeypatch.setattr(time_mod, "sleep", sleeps.append)
    attempts = []

    def start_resubmit(*args, **kwargs):
        attempts.append((args, kwargs))
        return len(attempts) == 2

    monkeypatch.setattr(runtime, "_enqueue_resubmit", start_resubmit)

    _drive_retries(lambda: runtime._reconcile_handleless_run(spec))

    assert attempts == [((spec,), {}), ((spec,), {})]
    assert sleeps == [runtime._DEFERRED_RECOVERY_RETRY_S]


def test_deferred_handleless_loop_deadline_cas_fails_with_retry(monkeypatch, tmp_path):
    import time as time_mod

    import flash.server.platform.runtime as runtime
    from flash.core.spec import JobSpec

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec.from_dict(
        {
            "run_id": "deferred-deadline",
            "model": "Qwen/Qwen3.5-9B",
            "algorithm": "grpo",
            "train": {"epochs": 1},
        }
    )
    runner_state._save_status(
        runner_state.RunStatus(run_id=spec.run_id, state="provisioning", spec=spec.to_dict())
    )
    monkeypatch.setattr(runner_deadlines, "_load_run_deadline_at", lambda _run_id: 100.0)
    monkeypatch.setattr(time_mod, "time", lambda: 101.0)
    monkeypatch.setattr(time_mod, "sleep", lambda _seconds: None)
    monkeypatch.setattr(runtime, "_handleless_completed_metrics", lambda *a, **k: None)
    real_fail = runner_cleanup._compare_and_fail_remote
    attempts = []

    def flaky_fail(*args, **kwargs):
        attempts.append(True)
        if len(attempts) == 1:
            raise PermissionError("status store unavailable")
        return real_fail(*args, **kwargs)

    monkeypatch.setattr(runner_cleanup, "_compare_and_fail_remote", flaky_fail)

    _drive_retries(lambda: runtime._reconcile_handleless_run(spec))

    status = runner_status.get_status(spec.run_id)
    assert len(attempts) == 2
    assert status.state == "failed"
    assert status.remote is None
    assert "deadline exhausted" in (status.error or "")


def test_deferred_handleless_legacy_run_without_attempt_metadata_fails_at_deadline(
    monkeypatch, tmp_path
):
    import time as time_mod

    import flash.server.platform.runtime as runtime
    from flash.core.spec import JobSpec

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(run_id="deferred-legacy", model="Qwen/Qwen3.5-9B", algorithm="sft")
    runner_state._save_status(
        runner_state.RunStatus(
            run_id=spec.run_id,
            state="provisioning",
            spec=spec.to_dict(),
            created_at=100.0,
        ),
        _run_deadline_at=86500.0,
    )
    raw = runner_status._load_status_json(spec.run_id)
    raw.pop(runner_state._NEXT_ATTEMPT_KEY, None)
    with open(runner_state.runs_file_path(spec.run_id, ".json"), "w") as file:
        json.dump(raw, file)

    monkeypatch.setattr(time_mod, "time", lambda: 86501.0)
    monkeypatch.setattr(
        time_mod,
        "sleep",
        lambda _seconds: pytest.fail("legacy recovery must converge without retrying"),
    )

    _drive_retries(lambda: runtime._reconcile_handleless_run(spec))

    status = runner_status.get_status(spec.run_id)
    assert status.state == "failed"
    assert status.remote is None
    assert "deadline exhausted" in (status.error or "")


@pytest.mark.parametrize("cleanup_confirmed", [True, False])
def test_terminal_handle_race_tears_down_or_preserves_cleanup_identity(
    monkeypatch, tmp_path, cleanup_confirmed
):
    import io

    import flash.providers.core.allocator as allocator
    from flash.core.spec import GpuSpec, JobSpec, TrainSpec
    from flash.providers.core import registry as providers
    from flash.providers.core.base import Allocation, Candidate
    from flash.runner.supervise import lifecycle
    from tests._helpers.profile import attach_sft_profile, stub_revision_geometry

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    # the attached profile pins a model revision, which makes the post-allocation quote refresh
    # resolve revision-specific geometry from the hub. read the catalog's numbers instead.
    stub_revision_geometry(monkeypatch)
    spec = attach_sft_profile(
        JobSpec(
            run_id=f"terminal-handle-race-{cleanup_confirmed}",
            model="Qwen/Qwen3.5-9B",
            algorithm="sft",
            train=TrainSpec(max_examples=1),
            gpu=GpuSpec(type="", max_retries=2),
        )
    )
    runner_state._save_status(
        runner_state.RunStatus(run_id=spec.run_id, state="running", spec=spec.to_dict()),
        _next_attempt=0,
    )
    candidate = Candidate("modal", "L4", 0.69, 24)
    monkeypatch.setattr(
        allocator,
        "allocate",
        lambda *_args, **_kwargs: Allocation(
            provider="modal",
            gpu="L4",
            hourly_usd=0.69,
            min_vram_gb=24,
            candidates=(candidate,),
        ),
    )

    class Provider:
        supports_weight_cache = False

        def __init__(self):
            self.submits = []
            self.teardown = []

        def submit_attempt(self, _spec, *, attempt, on_handle, **_kwargs):
            self.submits.append(attempt)
            runner_status._update(spec.run_id, "cancelled")
            on_handle(
                _modal_remote(
                    "sb-endpoint-race",
                    "job-race",
                    attempt=attempt,
                )
            )
            raise AssertionError("terminal handle callback must not return")

        def cancel(self, handle):
            self.teardown.append(("cancel", handle.to_dict()))

        def destroy(self, handle):
            self.teardown.append(("destroy", handle.to_dict()))
            if not cleanup_confirmed:
                raise RuntimeError("endpoint deletion unconfirmed")

    provider = Provider()
    monkeypatch.setattr(providers, "get_provider", lambda _name: provider)

    with pytest.raises(runner_errors._TerminalHandleRace):
        lifecycle._run_attempts_supervised(
            spec,
            io.StringIO(),
            source_snapshot=_SOURCE_SNAPSHOT,
        )

    status = runner_status.get_status(spec.run_id)
    assert provider.submits == [0]
    assert [event for event, _handle in provider.teardown] == ["destroy"]
    assert status.state == "cancelled"
    if cleanup_confirmed:
        assert status.remote is None
    else:
        assert status.remote["instance_id"] == "sb-endpoint-race"
        assert status.remote["name"] == "flash-test-s0-a0"
        assert status.remote["attempt"] == 0
        assert isinstance(status.remote["launch_claim_token"], str)
        raw = runner_status._load_status_json(spec.run_id)
        assert raw[runner_state._CLEANUP_REMOTES_KEY] == [
            _cleanup_remote(_modal_remote("endpoint-race", "job-race", attempt=0))
        ]


def test_handle_persistence_failure_still_tears_down_the_created_resource(monkeypatch, tmp_path):
    """A persistence raise must not hide a provider resource that already exists.

    The endpoint is live the moment the provider returns it. If `ctx.last_handle` is only populated
    after a successful status write, an fsync or replace failure leaves it empty, the retry skips
    `_cleanup_previous_attempt`, and a second endpoint runs against the same run artifacts.
    """
    import contextlib
    import io

    import flash.providers.core.allocator as allocator
    from flash.core.spec import GpuSpec, JobSpec, TrainSpec
    from flash.providers.core import registry as providers
    from flash.providers.core.base import Allocation, Candidate
    from flash.runner.supervise import execution, lifecycle
    from tests._helpers.profile import attach_sft_profile, stub_revision_geometry

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    stub_revision_geometry(monkeypatch)
    spec = attach_sft_profile(
        JobSpec(
            run_id="persist-raise-teardown",
            model="Qwen/Qwen3.5-9B",
            algorithm="sft",
            train=TrainSpec(max_examples=1),
            gpu=GpuSpec(type="", max_retries=0),
        )
    )
    runner_state._save_status(
        runner_state.RunStatus(run_id=spec.run_id, state="running", spec=spec.to_dict()),
        _next_attempt=0,
    )
    # Exercise the callback's resource adoption independently of later garbage collection.
    candidate = Candidate("modal", "A100", 1.0, 40)
    monkeypatch.setattr(
        allocator,
        "allocate",
        lambda *_args, **_kwargs: Allocation(
            provider="modal",
            gpu="A100",
            hourly_usd=1.0,
            min_vram_gb=40,
            candidates=(candidate,),
        ),
    )

    def _raise_on_persist(*_args, **_kwargs):
        raise OSError("status write failed before becoming durable")

    monkeypatch.setattr(execution, "persist_claimed_remote", _raise_on_persist, raising=False)
    monkeypatch.setattr("flash.runner.lifecycle.attempts.persist_claimed_remote", _raise_on_persist)

    class Provider:
        supports_weight_cache = False

        def __init__(self):
            self.submits = []
            self.teardown = []

        def submit_attempt(self, _spec, *, attempt, on_handle, **_kwargs):
            self.submits.append(attempt)
            on_handle(_modal_remote("instance-persist", attempt=attempt))
            raise AssertionError("handle callback must not return after a persistence failure")

        def cancel(self, handle):
            self.teardown.append(("cancel", handle.to_dict()))

        def destroy(self, handle):
            self.teardown.append(("destroy", handle.to_dict()))
            # teardown cannot be confirmed, so only a durable cleanup record keeps the resource
            # reachable. this is the shape that distinguishes rescuing the handle from losing it.
            raise RuntimeError("endpoint deletion unconfirmed")

    provider = Provider()
    monkeypatch.setattr(providers, "get_provider", lambda _name: provider)

    with contextlib.suppress(Exception):
        lifecycle._run_attempts_supervised(
            spec,
            io.StringIO(),
            source_snapshot=_SOURCE_SNAPSHOT,
        )

    # the created endpoint must stay reachable: teardown was refused, so it has to be recorded.
    raw = runner_status._load_status_json(spec.run_id)
    recorded = raw.get(runner_state._CLEANUP_REMOTES_KEY) or []
    assert provider.submits == [0]
    assert [record.get("instance_id") for record in recorded] == ["sb-instance-persist"], (
        "a created provider resource vanished after a persistence failure"
    )
    # ...and recording it must not strand the run. writing `status.remote` here while the launch
    # claim is still on disk leaves nobody able to own the run: this caller loses the ownership
    # check, attach cannot own a remote alongside an active claim, and handleless recovery refuses
    # a set remote, so a live worker keeps billing with no supervisor and no retry.
    assert raw.get("remote") is None, "a nonterminal run must not hold a remote it cannot own"


def test_handle_persistence_raise_after_replace_adopts_the_landed_remote(monkeypatch, tmp_path):
    """A raise does not prove nothing landed: `os.replace` precedes the directory `fsync`.

    If the remote is already durable and visible, tearing the resource down and unwinding leaves a
    persisted handle to a destroyed worker, and `_handle_failure` then reports `expected_remote=None`,
    loses ownership, and the run stays nonterminal. The landed write must be adopted instead.
    """
    import contextlib
    import io

    import flash.providers.core.allocator as allocator
    from flash.core.spec import GpuSpec, JobSpec, TrainSpec
    from flash.providers.core import registry as providers
    from flash.providers.core.base import Allocation, Candidate
    from flash.runner.lifecycle import attempts as lifecycle_attempts
    from flash.runner.supervise import lifecycle
    from tests._helpers.profile import attach_sft_profile, stub_revision_geometry

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    stub_revision_geometry(monkeypatch)
    spec = attach_sft_profile(
        JobSpec(
            run_id="persist-raise-after-replace",
            model="Qwen/Qwen3.5-9B",
            algorithm="sft",
            train=TrainSpec(max_examples=1),
            gpu=GpuSpec(type="", max_retries=0),
        )
    )
    runner_state._save_status(
        runner_state.RunStatus(run_id=spec.run_id, state="running", spec=spec.to_dict()),
        _next_attempt=0,
    )
    candidate = Candidate("modal", "A100", 1.0, 40)
    monkeypatch.setattr(
        allocator,
        "allocate",
        lambda *_args, **_kwargs: Allocation(
            provider="modal",
            gpu="A100",
            hourly_usd=1.0,
            min_vram_gb=40,
            candidates=(candidate,),
        ),
    )

    real_persist = lifecycle_attempts.persist_claimed_remote

    def _persist_then_raise(run_id, claim, remote):
        # the durable write wins; the raise happens afterwards, as a directory fsync failure would.
        real_persist(run_id, claim, remote)
        raise OSError("directory fsync failed after os.replace")

    monkeypatch.setattr(
        "flash.runner.lifecycle.attempts.persist_claimed_remote", _persist_then_raise
    )

    class Provider:
        supports_weight_cache = False

        def __init__(self):
            self.teardown = []

        def submit_attempt(self, _spec, *, attempt, on_handle, **_kwargs):
            on_handle(_modal_remote("instance-landed", attempt=attempt))
            raise AssertionError("handle callback must not return")

        def cancel(self, handle):
            self.teardown.append(("cancel", handle.to_dict()))

        def destroy(self, handle):
            self.teardown.append(("destroy", handle.to_dict()))

    provider = Provider()
    monkeypatch.setattr(providers, "get_provider", lambda _name: provider)

    with contextlib.suppress(Exception):
        lifecycle._run_attempts_supervised(
            spec,
            io.StringIO(),
            source_snapshot=_SOURCE_SNAPSHOT,
        )

    # the landed remote is adopted, so the attempt keeps an owner and reaches a terminal state
    # instead of stranding a durable handle to a torn-down worker.
    # ownership survived: the attempt persisted its own terminal decision. without adoption the
    # caller reports `expected_remote=None`, `decide_attempt_failure` returns None, and the attempt
    # ends with no decision at all -- nobody left to fail the run or reclaim the worker.
    raw = runner_status._load_status_json(spec.run_id)
    decision = raw[runner_state._RETRY_STATE_KEY]["last_decision"]
    assert decision is not None, "ownership was lost after a post-replace persistence raise"
    assert decision["attempt"] == 0
    assert decision["plan"]["retry"] is False


def test_terminal_handle_race_retains_second_unconfirmed_cleanup_remote(monkeypatch, tmp_path):
    import io

    import flash.providers.core.allocator as allocator
    from flash.core.spec import GpuSpec, JobSpec, TrainSpec
    from flash.providers.core import registry as providers
    from flash.providers.core.base import Allocation, Candidate
    from flash.runner.supervise import lifecycle
    from tests._helpers.profile import attach_sft_profile, stub_revision_geometry

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    # the attached profile pins a model revision, which makes the post-allocation quote refresh
    # resolve revision-specific geometry from the hub. read the catalog's numbers instead.
    stub_revision_geometry(monkeypatch)
    spec = attach_sft_profile(
        JobSpec(
            run_id="terminal-handle-race-two-remotes",
            model="Qwen/Qwen3.5-9B",
            algorithm="sft",
            train=TrainSpec(max_examples=1),
            gpu=GpuSpec(type="", max_retries=0),
        )
    )
    runner_state._save_status(
        runner_state.RunStatus(run_id=spec.run_id, state="running", spec=spec.to_dict()),
        _next_attempt=0,
    )
    candidate = Candidate("modal", "L4", 0.69, 24)
    monkeypatch.setattr(
        allocator,
        "allocate",
        lambda *_args, **_kwargs: Allocation(
            provider="modal",
            gpu="L4",
            hourly_usd=0.69,
            min_vram_gb=24,
            candidates=(candidate,),
        ),
    )
    remote_a = _modal_remote("sb-endpoint-a", "job-a", attempt=0)
    remote_b = _modal_remote("sb-endpoint-b", "job-b", attempt=0)

    class Provider:
        supports_weight_cache = False

        def submit_attempt(self, _spec, *, on_handle, **_kwargs):
            runner_status._update(spec.run_id, "cancelled", remote=remote_a)
            on_handle(remote_b)
            raise AssertionError("terminal handle callback must not return")

        def cancel(self, _handle):
            return None

        def destroy(self, _handle):
            raise RuntimeError("endpoint deletion unconfirmed")

    monkeypatch.setattr(providers, "get_provider", lambda _name: Provider())

    with pytest.raises(runner_errors._TerminalHandleRace):
        lifecycle._run_attempts_supervised(
            spec,
            io.StringIO(),
            source_snapshot=_SOURCE_SNAPSHOT,
        )

    raw = runner_status._load_status_json(spec.run_id)
    assert raw["remote"] == remote_a
    cleanup_remote = raw[runner_state._CLEANUP_REMOTES_KEY][0]
    assert cleanup_remote == _cleanup_remote(remote_b)


def test_run_training_bails_when_running_cas_rejects(monkeypatch):
    """If a run flips terminal in the race window between the pre-check and the ``running`` CAS,
    _run_training must raise _RunCancelled and never reach the PAID supervised submit. The gate is
    _update's return value (False == rejected by terminal-stickiness)."""
    import pytest

    from flash.core.spec import JobSpec
    from flash.runner.supervise import lifecycle

    spec = JobSpec(run_id="cas", model="Qwen/Qwen3.5-9B", algorithm="grpo")
    # Pre-check sees a live run...
    monkeypatch.setattr(
        runner_status,
        "get_status",
        lambda rid: runner_state.RunStatus(run_id=rid, state="running", spec={}),
    )
    # ...but the CAS rejects because the run went terminal concurrently.
    monkeypatch.setattr(runner_status, "_update", lambda *a, **k: False)
    submitted: list[bool] = []
    monkeypatch.setattr(
        runner_lifecycle,
        "_run_attempts_supervised",
        lambda *a, **k: submitted.append(True) or {},
    )

    with pytest.raises(runner_errors._RunCancelled):
        lifecycle._run_training(spec, None, source_snapshot=_SOURCE_SNAPSHOT)
    assert submitted == []  # never charged a GPU for an already-terminal run


def _drive_retries(call):
    """Exercise scheduled observations against each test's deterministic sleep/clock."""
    import time

    from flash._internal.background import Retry

    for _ in range(100):
        result = call()
        if not isinstance(result, Retry):
            return result
        time.sleep(result.delay)
    pytest.fail("reconciliation did not converge in 100 observations")


@pytest.fixture(autouse=True)
def _offline_sandbox_status(monkeypatch):
    from flash.providers.modal import api

    monkeypatch.setattr(api, "get_instance", lambda *a, **k: None)


@pytest.fixture(autouse=True)
def _offline_modal_instance_probe(monkeypatch):
    from flash.providers.modal import api

    monkeypatch.setattr(api, "get_instance", lambda *args, **kwargs: None)


@pytest.mark.parametrize(
    ("deleted", "stopped", "recorded", "safe"),
    [
        (True, True, False, True),
        (False, True, True, True),
        (False, True, False, False),
        (False, False, True, False),
        (False, False, False, False),
    ],
)
def test_cleanup_policy_requires_stop_evidence_and_retained_obligation(
    monkeypatch, deleted, stopped, recorded, safe
):
    remote = _modal_remote()
    events = []
    monkeypatch.setattr(
        runner_cleanup,
        "_record_cleanup_remote",
        lambda *_: events.append("record") or recorded,
    )

    def destroy(*_):
        events.append("destroy")
        if not deleted:
            raise TimeoutError("lost teardown response")
        return True

    monkeypatch.setattr(runner_recovery, "_destroy_and_confirm_worker", destroy)
    monkeypatch.setattr(runner_recovery, "_worker_provably_gone", lambda *_: stopped)
    monkeypatch.setattr(
        runner_cleanup,
        "_compare_and_remove_cleanup_remote",
        lambda *_: events.append("confirm") or True,
    )
    outcome = runner_cleanup.reconcile_cleanup("run", remote)
    assert outcome.replacement_safe is safe
    assert outcome.worker_stopped is stopped
    assert outcome.resource_deleted is deleted
    assert events[:2] == ["record", "destroy"]
    assert ("confirm" in events) is deleted


def test_cleanup_persistence_failure_does_not_hide_unknown_teardown(monkeypatch):
    def fail(*_):
        raise OSError("persistence unavailable")

    monkeypatch.setattr(runner_cleanup, "_record_cleanup_remote", fail)
    monkeypatch.setattr(runner_recovery, "_destroy_and_confirm_worker", fail)
    monkeypatch.setattr(runner_recovery, "_worker_provably_gone", lambda *_: False)
    result = runner_cleanup.reconcile_cleanup("run", _modal_remote())
    assert result == runner_cleanup.CleanupOutcome(False, False, False)


def test_spot_oom_retry_never_offers_the_queue_the_card_that_ran_out_of_memory(
    monkeypatch, tmp_path
):
    # The Spot queue used to re-derive its own class list from the run's static memory need, so a
    # run that OOMed on an H100 could be handed an H100 again until its OOM budget ran out. Drive
    # the real supervisor and retry state: the retry must offer Spot only strictly larger cards.
    import io
    from dataclasses import replace

    import flash.providers.core.allocator as allocator
    from flash.core.spec import GpuSpec, JobSpec, TrainSpec
    from flash.providers.core import registry as providers
    from flash.providers.core.base import Allocation, Candidate, JobHandle, PollResult
    from flash.providers.nebius import api as nebius_api
    from flash.providers.nebius import handles as nebius_handles
    from flash.providers.nebius.handles import SpotJobHandle
    from flash.runner.supervise import lifecycle
    from tests._helpers.profile import attach_sft_profile, stub_revision_geometry

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    stub_revision_geometry(monkeypatch)
    spec = attach_sft_profile(
        JobSpec(
            run_id="spot-oom-floor",
            model="Qwen/Qwen3.5-9B",
            algorithm="sft",
            train=TrainSpec(max_examples=1),
            gpu=GpuSpec(type=""),
        )
    )
    spec = replace(spec, gpu=replace(spec.gpu, spot=True))
    runner_state._save_status(
        runner_state.RunStatus(run_id=spec.run_id, state="running", spec=spec.to_dict()),
        _next_attempt=0,
    )
    candidates = (
        Candidate("spot", "H100", 2.0, 80),
        Candidate("spot", "RTX Pro 6000", 1.5, 96),
        Candidate("spot", "H200", 2.5, 141),
    )
    monkeypatch.setattr(
        allocator,
        "allocate",
        lambda *args, **kwargs: Allocation(
            provider="spot", gpu="H100", hourly_usd=2.0, min_vram_gb=48, candidates=candidates
        ),
    )
    monkeypatch.setattr(lifecycle.time, "sleep", lambda *_args: None)
    # teardown confirmation: the OOMed VM reads back as gone.
    monkeypatch.setattr(nebius_handles, "require_scope", lambda _h: None)
    monkeypatch.setattr(nebius_api, "get_instance", lambda *_a, **_kw: None)

    class SpotProvider:
        supports_weight_cache = False

        def __init__(self):
            self.offered = []
            self.planned = []

        def submit_attempt(self, run_spec, *, on_handle, attempt, _admissible_gpus=(), **_kw):
            self.offered.append(tuple(_admissible_gpus))
            self.planned.append(run_spec.gpu.type)
            handle = SpotJobHandle(
                instance_id=f"computeinstance-{attempt}",
                gpu=run_spec.gpu.type,
                hourly_usd=2,
                attempt=attempt,
                started_ts=float(attempt + 1),
                name=f"{spec.run_id}-a{attempt}",
                run_id=spec.run_id,
                hf_repo="org/artifacts",
                phase="sft",
                scope="test",
            )
            on_handle(JobHandle.from_dict(handle.to_dict()))
            if attempt == 0:
                return PollResult(False, failure="oom", detail="CUDA out of memory")
            return PollResult(True, metrics={"wall_seconds": 1.0})

        def cancel(self, _handle):
            return None

        def destroy(self, _handle):
            return None

    provider = SpotProvider()
    monkeypatch.setattr(providers, "get_provider", lambda _name: provider)

    log = io.StringIO()
    metrics = lifecycle._run_attempts_supervised(spec, log, source_snapshot=_SOURCE_SNAPSHOT)

    assert metrics["wall_seconds"] == 1.0
    # attempt 0: every fitting class may compete; it ran on the H100 and ran out of memory.
    assert provider.planned[0] == "H100"
    assert set(provider.offered[0]) == {"H100", "RTX Pro 6000", "H200"}
    # attempt 1: the H100 is gone from both the plan and the queue's choices.
    assert provider.planned[1] != "H100"
    assert "H100" not in provider.offered[1]
    assert set(provider.offered[1]) == {"RTX Pro 6000", "H200"}


def _custom_spot_run(monkeypatch, tmp_path, run_id):
    from flash.core.spec import GpuSpec, JobSpec

    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = JobSpec(
        run_id=run_id,
        model="Qwen/Qwen3.5-9B",
        algorithm="custom",
        gpu=GpuSpec(provider="spot", max_retries=0),
    )
    runner_state._save_status(
        runner_state.RunStatus(run_id=spec.run_id, state="provisioning", spec=spec.to_dict())
    )
    return spec


def _preempt_custom_spot_attempt(run_id, claim):
    """Launch one Spot worker for `claim` and persist its preemption decision, as the owner does."""
    from flash.runner.supervise.retry_decision import (
        FailureObservation,
        retry_candidate_from_remote,
    )

    remote = _complete_modal_remote(
        f"spot-{claim.attempt}",
        claim.attempt,
        1.0,
        allocated_gpu="RTX Pro 6000",
        allocated_gpu_count=1,
        allocated_usable_vram_gb=96.0,
    )
    remote.update(
        provider="spot",
        phase="custom",
        instance_id=f"computeinstance-attempt{claim.attempt}",
        region="second/eu-south1",
    )
    assert runner_attempts.persist_claimed_remote(run_id, claim, remote)
    persisted_remote = runner_status._load_status_json(run_id)["remote"]
    observation = FailureObservation(
        "job_preempted", chosen=retry_candidate_from_remote(persisted_remote)
    )
    plan = runner_attempts.decide_attempt_failure(
        run_id,
        claim_token=claim.token,
        expected_remote=persisted_remote,
        observation=observation,
        attempt=claim.attempt,
    )
    assert plan is not None
    assert plan.retry
    return persisted_remote, observation, plan


def _successor_replays_and_resumes(run_id, claim, persisted_remote, observation, plan):
    """A new control plane re-attaches the decided remote, re-decides, then resumes.

    The owner persisted its retry decision and lost the plane (blue/green rollover) before
    tearing the worker down, so the remote is still persisted. Prod 2026-12-07: every such
    custom run failed with "attempt N lacks exact persisted retry authorization for attempt N-1".
    """
    from flash.runner.lifecycle.cleanup import _compare_and_confirm_remote_teardown

    before = runner_status._load_status_json(run_id)[runner_state._RETRY_STATE_KEY]
    replayed = runner_attempts.decide_attempt_failure(
        run_id,
        claim_token=persisted_remote["launch_claim_token"],
        expected_remote=persisted_remote,
        observation=observation,
        attempt=claim.attempt,
    )
    assert replayed == plan
    raw = runner_status._load_status_json(run_id)
    # the replay re-reads the immutable decision; it spends nothing and rewrites nothing.
    assert raw[runner_state._RETRY_STATE_KEY] == before
    assert raw["state"] not in runner_state.TERMINAL_STATES
    assert _compare_and_confirm_remote_teardown(run_id, persisted_remote)
    replacement = runner_attempts.reserve_verified_attempt_launch(
        run_id,
        expected_remote=runner_status.get_status(run_id).cleanup_confirmed_remote,
        expected_next_attempt=claim.attempt + 1,
        transition_state="provisioning",
    )
    assert replacement is not None
    assert replacement.attempt == claim.attempt + 1
    return replacement


def test_custom_spot_preemption_retries_after_rollover_replays_the_decision(monkeypatch, tmp_path):
    """flash-1796671458-a6fceb32: a requeued Spot run preempted, decided, then a rollover."""
    from flash.runner.supervise.retry_decision import (
        QUOTA_EXHAUSTED_FAILURE,
        FailureObservation,
        _PersistedCandidate,
    )

    spec = _custom_spot_run(monkeypatch, tmp_path, "custom-spot-preempt-rollover")
    refused = runner_attempts.reserve_verified_attempt_launch(spec.run_id)
    assert refused is not None
    # attempt 0: the provider refused the create (quota full); nothing was provisioned.
    requeue = runner_attempts.decide_attempt_failure(
        spec.run_id,
        claim_token=refused.token,
        expected_remote=None,
        observation=FailureObservation(
            QUOTA_EXHAUSTED_FAILURE,
            chosen=_PersistedCandidate("spot", "RTX Pro 6000", 1, 96.0),
            not_started=True,
        ),
        attempt=refused.attempt,
    )
    assert requeue is not None
    assert requeue.retry
    claim = runner_attempts.reserve_verified_attempt_launch(
        spec.run_id, expected_next_attempt=refused.attempt + 1
    )
    assert claim is not None
    assert claim.attempt == 1
    remote, observation, plan = _preempt_custom_spot_attempt(spec.run_id, claim)
    replacement = _successor_replays_and_resumes(spec.run_id, claim, remote, observation, plan)
    assert replacement.attempt == 2
    runner_attempts.release_launch_claim(spec.run_id, replacement)


def test_custom_spot_two_boot_preemptions_then_rollover_keep_retrying(monkeypatch, tmp_path):
    """flash-1796676442-42739d50: preempted twice while booting, the second across a rollover."""
    from flash.runner.lifecycle.cleanup import _compare_and_confirm_remote_teardown

    spec = _custom_spot_run(monkeypatch, tmp_path, "custom-spot-two-preemptions")
    first = runner_attempts.reserve_verified_attempt_launch(spec.run_id)
    assert first is not None
    remote, _, _ = _preempt_custom_spot_attempt(spec.run_id, first)
    assert _compare_and_confirm_remote_teardown(spec.run_id, remote)
    second = runner_attempts.reserve_verified_attempt_launch(
        spec.run_id,
        expected_remote=runner_status.get_status(spec.run_id).cleanup_confirmed_remote,
        expected_next_attempt=first.attempt + 1,
        transition_state="provisioning",
    )
    assert second is not None
    assert second.attempt == first.attempt + 1
    remote, observation, plan = _preempt_custom_spot_attempt(spec.run_id, second)
    third = _successor_replays_and_resumes(spec.run_id, second, remote, observation, plan)
    assert third.attempt == 2
    raw = runner_status._load_status_json(spec.run_id)
    # preemption is queue time: it never spends the (zero) failure budget of a custom run.
    assert raw[runner_state._RETRY_STATE_KEY]["infra_used"] == 0
    runner_attempts.release_launch_claim(spec.run_id, third)


def test_custom_spot_preemption_after_takeover_fresh_attempt_still_retries(monkeypatch, tmp_path):
    """A takeover's fresh attempt (1.5.33) is then preempted and replayed across another rollover."""
    spec = _custom_spot_run(monkeypatch, tmp_path, "custom-spot-takeover-preempt")
    stale = runner_attempts.reserve_verified_attempt_launch(spec.run_id)
    assert stale is not None
    # the owning plane dies mid-launch: its durable claim stays, its os lease goes with it.
    runner_attempts.release_launch_claim(spec.run_id, stale)
    recovered = runner_attempts.reserve_handleless_recovery_launch(
        spec.run_id,
        expected_state="provisioning",
        provider_clear_confirmed=True,
        expected_stale_claim=stale,
    )
    assert recovered.claim is not None
    assert recovered.claim.attempt == stale.attempt + 1
    remote, observation, plan = _preempt_custom_spot_attempt(spec.run_id, recovered.claim)
    replacement = _successor_replays_and_resumes(
        spec.run_id, recovered.claim, remote, observation, plan
    )
    assert replacement.attempt == stale.attempt + 2
    runner_attempts.release_launch_claim(spec.run_id, replacement)
