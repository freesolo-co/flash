"""Managed controller idle allowance starts after model and checkpoint startup work."""

from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from flash.engine.worker.io.heartbeat import HeartbeatState


def test_slow_restore_does_not_consume_controller_idle_allowance(tmp_path, monkeypatch):
    from flash.custom import worker
    from flash.schema import spec_from_dict

    spec = spec_from_dict(
        {
            "model": "Qwen/Qwen3.5-9B",
            "algorithm": "custom",
            "environment": {"id": "acme/support/answers"},
            "custom": {"file": "algorithm.py", "idle_seconds": 30},
        }
    )
    spec = replace(spec, custom={**spec.custom, "resolved_resume": {"path": "saved"}})
    context = SimpleNamespace(
        config=SimpleNamespace(spec=spec, attempt=0),
        heartbeat_state=HeartbeatState(),
        remaining_wall_seconds=lambda: 3600,
    )
    clock = [100.0]
    monkeypatch.setattr(worker.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(worker, "load_backend", Mock(return_value=Mock()))
    monkeypatch.setattr(worker, "heartbeat", Mock())
    monkeypatch.setattr(worker, "liveness_heartbeat", lambda *a, **k: nullcontext())
    monkeypatch.setenv("FLASH_CUSTOM_SESSION_TOKEN", "session-token")
    monkeypatch.setattr(worker, "Path", lambda path: tmp_path / Path(path).name)
    monkeypatch.setattr(worker.hf, "upload_artifact_file", Mock())

    def restore(*args):
        clock[0] += 45
        return {"checkpoint": {"step": 2}, "algorithm_state": {"cursor": 2}}

    store = Mock()
    store.restore.side_effect = restore
    monkeypatch.setattr(worker, "RunCheckpoints", lambda *a: store)

    def serve(session, *args, **kwargs):
        assert session.step == 2
        assert session.restored_state == {"cursor": 2}
        assert not session.expired()
        clock[0] += 29
        assert not session.expired()
        clock[0] += 2
        assert session.expired()
        session.closed = True

    server = Mock(side_effect=serve)
    monkeypatch.setattr(worker, "serve_session", server)
    worker.run(context=context)
    server.assert_called_once()


def test_warm_start_downloads_verified_source_before_loading_backend(monkeypatch):
    from flash.custom import worker
    from flash.engine.worker.train.entry import sft_train
    from flash.schema import spec_from_dict

    spec = spec_from_dict(
        {
            "model": "Qwen/Qwen3.5-0.8B",
            "algorithm": "custom",
            "environment": {"id": "acme/support/answers"},
            "custom": {"file": "algorithm.py"},
            "train": {"init_from_adapter": "source-run/step-874"},
        }
    )
    spec = replace(spec, train=replace(spec.train, lora_rank=32, lora_alpha=64))
    context = SimpleNamespace(
        config=SimpleNamespace(spec=spec, attempt=0),
        heartbeat_state=HeartbeatState(),
        remaining_wall_seconds=lambda: 3600,
    )
    calls = []

    def warmstart(model, revision, rank, alpha, targeting, *, context):
        calls.append((model, rank, alpha, targeting is not None))
        return "/tmp/evdl/source/adapter"

    monkeypatch.setattr(sft_train, "_warmstart_adapter_path", warmstart)
    load = Mock(side_effect=RuntimeError("stop after model load"))
    monkeypatch.setattr(worker, "load_backend", load)
    monkeypatch.setattr(worker, "heartbeat", Mock())
    monkeypatch.setattr(worker, "liveness_heartbeat", lambda *a, **k: nullcontext())
    import pytest

    with pytest.raises(RuntimeError, match="stop after model load"):
        worker.run(context=context)
    # no modality is imposed: an image-trained source (SFT on screenshots) is a valid start.
    assert calls == [("Qwen/Qwen3.5-0.8B", 32, 64, False)]
    assert load.call_args.kwargs["init_adapter"] == "/tmp/evdl/source/adapter"
    assert load.call_args.kwargs["lora_rank"] == 32


def test_warm_start_detects_the_source_adapters_module_layout(tmp_path):
    import numpy as np
    from safetensors.numpy import save_file

    from flash.custom.backend import _uses_language_model_layout

    for name, key, expected in (
        (
            "multimodal",
            "base_model.model.model.language_model.layers.0.mlp.up_proj.lora_A.weight",
            True,
        ),
        ("text", "base_model.model.model.layers.0.mlp.up_proj.lora_A.weight", False),
    ):
        adapter = tmp_path / name
        adapter.mkdir()
        save_file(
            {key: np.zeros((2, 2), dtype=np.float32)}, str(adapter / "adapter_model.safetensors")
        )
        assert _uses_language_model_layout(adapter) is expected


def test_resume_builds_the_lora_from_the_checkpoint_adapter(monkeypatch):
    from flash.custom import worker
    from flash.schema import spec_from_dict

    spec = spec_from_dict(
        {
            "model": "Qwen/Qwen3.5-0.8B",
            "algorithm": "custom",
            "environment": {"id": "acme/support/answers"},
            "custom": {"file": "algorithm.py"},
            "train": {"lora_rank": 32, "lora_alpha": 64},
        }
    )
    resolved = {
        "repo": "org/artifacts",
        "revision": "abc",
        "path": "custom/run/checkpoints/step-50",
    }
    spec = replace(spec, custom={**spec.custom, "resolved_resume": resolved})
    context = SimpleNamespace(
        config=SimpleNamespace(spec=spec, attempt=0),
        heartbeat_state=HeartbeatState(),
        remaining_wall_seconds=lambda: 3600,
    )
    store = Mock()
    store.download_adapter.return_value = "/tmp/resume/adapter"
    monkeypatch.setattr(worker, "RunCheckpoints", lambda *a: store)
    load = Mock(side_effect=RuntimeError("stop after model load"))
    monkeypatch.setattr(worker, "load_backend", load)
    monkeypatch.setattr(worker, "heartbeat", Mock())
    monkeypatch.setattr(worker, "liveness_heartbeat", lambda *a, **k: nullcontext())
    import pytest

    with pytest.raises(RuntimeError, match="stop after model load"):
        worker.run(context=context)
    assert store.download_adapter.call_args.args[0] == resolved
    # the checkpoint's own adapter config fixes the topology that restore then overwrites.
    assert load.call_args.kwargs["init_adapter"] == "/tmp/resume/adapter"


def _managed_worker(tmp_path, monkeypatch, *, wall=3600, remaining=50_000.0):
    from flash.custom import worker
    from flash.schema import spec_from_dict

    spec = spec_from_dict(
        {
            "model": "Qwen/Qwen3.5-9B",
            "algorithm": "custom",
            "environment": {"id": "acme/support/answers"},
            "custom": {"file": "algorithm.py", "idle_seconds": 60, "max_wall_seconds": wall},
        }
    )
    context = SimpleNamespace(
        config=SimpleNamespace(spec=spec, attempt=0),
        heartbeat_state=HeartbeatState(),
        remaining_wall_seconds=lambda: remaining,
    )
    backend = Mock()
    backend.algorithm_state = {"cursor": 7}
    monkeypatch.setattr(worker, "load_backend", Mock(return_value=backend))
    beats = Mock()
    monkeypatch.setattr(worker, "heartbeat", beats)
    monkeypatch.setattr(worker, "liveness_heartbeat", lambda *a, **k: nullcontext())
    monkeypatch.setenv("FLASH_CUSTOM_SESSION_TOKEN", "session-token")
    monkeypatch.setattr(worker, "Path", lambda path: tmp_path / Path(path).name)
    monkeypatch.setattr(worker.hf, "upload_artifact_file", Mock())
    store = Mock()
    store.published = {}
    monkeypatch.setattr(worker, "RunCheckpoints", lambda *a: store)
    return worker, context, backend, beats


def test_wall_cap_counts_session_time_and_saves_the_reached_step(tmp_path, monkeypatch):
    import pytest

    worker, context, backend, _ = _managed_worker(tmp_path, monkeypatch, wall=1800)
    served = {}

    def serve(session, token, max_wall_seconds, **kwargs):
        served["cap"] = max_wall_seconds
        session.attach()
        session.step = 5  # the controller made progress, then the cap arrived
        return "wall"

    monkeypatch.setattr(worker, "serve_session", serve)
    with pytest.raises(RuntimeError, match=r"wall-clock cap; saved checkpoint .*/step-5"):
        worker.run(context=context)
    # the cap is the session allowance (queue time is not in it), minus the save reserve
    assert served["cap"] == 1800 - worker.cap_save_reserve(1800)
    backend.save_checkpoint.assert_called_once()
    assert backend.save_checkpoint.call_args.args[0] == "step-5"
    assert backend.save_checkpoint.call_args.kwargs["algorithm_state"] == {"cursor": 7}


def test_session_no_controller_reached_is_not_billed(tmp_path, monkeypatch):
    import pytest

    worker, context, backend, beats = _managed_worker(tmp_path, monkeypatch)
    monkeypatch.setattr(worker, "serve_session", lambda session, *a, **k: "ended")
    with pytest.raises(RuntimeError, match="no custom controller attached"):
        worker.run(context=context)
    backend.save_checkpoint.assert_not_called()
    waiting = [c for c in beats.call_args_list if c.args[0] == "custom_waiting"]
    assert waiting
    for call in waiting:
        assert call.kwargs["session_seconds"] == 0
        assert "session_started_at" not in call.kwargs
        assert call.kwargs["controller_attached"] is False


def test_billing_clock_starts_at_controller_attach(tmp_path, monkeypatch):
    worker, context, _, beats = _managed_worker(tmp_path, monkeypatch)
    clock = [100.0]
    monkeypatch.setattr(worker.time, "monotonic", lambda: clock[0])

    def serve(session, *args, tick, **kwargs):
        clock[0] += 500  # GPU idles with no controller: not billable
        session.attach()
        clock[0] += 61
        tick()
        session.closed = True
        return "ended"

    monkeypatch.setattr(worker, "serve_session", serve)
    worker.run(context=context)
    waiting = [c for c in beats.call_args_list if c.args[0] == "custom_waiting"]
    assert waiting[-1].kwargs["session_seconds"] == 61
    assert waiting[-1].kwargs["controller_attached"] is True
    done = next(c for c in beats.call_args_list if c.args[0] == "done")
    assert done.kwargs["session_seconds"] == 61


def test_disconnected_controller_saves_progress_but_failed_session_does_not(tmp_path, monkeypatch):
    import pytest

    worker, context, backend, _ = _managed_worker(tmp_path, monkeypatch)

    def serve(session, *args, **kwargs):
        session.attach()
        session.step = 3
        return "ended"

    monkeypatch.setattr(worker, "serve_session", serve)
    with pytest.raises(RuntimeError, match="disconnected or timed out; saved checkpoint"):
        worker.run(context=context)
    backend.save_checkpoint.assert_called_once()

    worker, context, backend, _ = _managed_worker(tmp_path, monkeypatch)

    def failed(session, *args, **kwargs):
        session.attach()
        session.step = 3
        session.failed = True  # a partially applied update must never be published
        return "ended"

    monkeypatch.setattr(worker, "serve_session", failed)
    with pytest.raises(RuntimeError, match="session operation failed; its partial update"):
        worker.run(context=context)
    backend.save_checkpoint.assert_not_called()


def test_attach_is_reported_promptly_and_a_lost_session_persists_its_time(tmp_path, monkeypatch):
    import pytest

    worker, context, _, beats = _managed_worker(tmp_path, monkeypatch)
    clock = [100.0]
    monkeypatch.setattr(worker.time, "monotonic", lambda: clock[0])

    def serve(session, *args, tick, **kwargs):
        session.attach()
        clock[0] += 5
        tick()  # the first watchdog tick after attach, well before the 60 s cadence
        attached = beats.call_args_list[-1].kwargs
        assert attached["controller_attached"] is True
        assert "session_started_at" in attached
        tick()
        assert beats.call_args_list[-1].kwargs is attached  # no duplicate beat
        clock[0] += 20
        return "ended"  # preempted or disconnected before the first optimizer step

    monkeypatch.setattr(worker, "serve_session", serve)
    with pytest.raises(RuntimeError, match="disconnected or timed out"):
        worker.run(context=context)
    final = beats.call_args_list[-1]
    assert final.args[0] == "custom_waiting"
    assert final.kwargs["session_seconds"] == 25


def _commit_steps(worker, context, monkeypatch, operations):
    """Run a session whose controller performs ``operations`` through the commit hook."""

    def serve(session, *args, **kwargs):
        session.attach()
        for operation, output in operations:
            if operation == "optim_step":
                session.step += 1
            session.on_commit(session, operation, output)
        session.closed = True
        return "ended"

    monkeypatch.setattr(worker, "serve_session", serve)
    worker.run(context=context)


def test_custom_steps_accumulate_metric_history_in_the_heartbeat(tmp_path, monkeypatch):
    worker, context, _, beats = _managed_worker(tmp_path, monkeypatch)
    _commit_steps(
        worker,
        context,
        monkeypatch,
        [
            ("forward_backward", {"metrics": {"surrogate_loss": 2.0, "reward": 0.1}}),
            ("optim_step", {"metrics": {"grad_norm": 1.5, "learning_rate": 1e-5}}),
            ("forward_backward", {"metrics": {"surrogate_loss": 1.0, "reward": 0.2}}),
            ("forward_backward", {"metrics": {"surrogate_loss": 0.5, "reward": 0.3}}),
            ("optim_step", {"metrics": {"grad_norm": 1.0, "learning_rate": 1e-5}}),
            ("optim_step", {"metrics": {"grad_norm": 0.5, "learning_rate": 1e-5}}),
        ],
    )
    steps = [c for c in beats.call_args_list if c.args[0] == "custom_step"]
    # every step heartbeat carries the whole history, not just its own row: custom_step is
    # throttled, so a dropped heartbeat must not drop its step from the chart.
    assert [len(c.kwargs["metrics_last"]) for c in steps] == [1, 2, 3]
    # each step's ping is forced past the 900s throttle so the console chart tracks training live;
    # the wrapper's force floor rate-limits the actual commits.
    assert all(c.kwargs["force"] is True for c in steps)
    assert steps[-1].kwargs["metrics_last"] == [
        {"surrogate_loss": 2.0, "reward": 0.1, "grad_norm": 1.5, "learning_rate": 1e-5, "step": 1},
        # the latest accumulation call's value wins for a repeated key.
        {"surrogate_loss": 0.5, "reward": 0.3, "grad_norm": 1.0, "learning_rate": 1e-5, "step": 2},
        # a step with no forward_backward does not inherit the previous step's metrics.
        {"grad_norm": 0.5, "learning_rate": 1e-5, "step": 3},
    ]
    done = next(c for c in beats.call_args_list if c.args[0] == "done")
    assert done.kwargs["metrics_last"] == steps[-1].kwargs["metrics_last"]
    # the worker's error path reads the same backlog.
    assert context.heartbeat_state.metrics_last == steps[-1].kwargs["metrics_last"]


def test_custom_metric_history_dedupes_steps_and_is_bounded(tmp_path, monkeypatch):
    from flash.engine.worker.io.heartbeat import METRIC_HISTORY_LIMIT

    worker, context, _, beats = _managed_worker(tmp_path, monkeypatch)
    operations = [("forward_backward", {"metrics": {"reward": 1.0}}), ("zero_grad", {})]
    operations += [("optim_step", {"metrics": {"grad_norm": float(i)}}) for i in range(1030)]
    _commit_steps(worker, context, monkeypatch, operations)
    history = [c for c in beats.call_args_list if c.args[0] == "custom_step"][-1].kwargs[
        "metrics_last"
    ]
    # the same cap grpo uses; the oldest steps fall off.
    assert len(history) == METRIC_HISTORY_LIMIT
    assert [row["step"] for row in history] == list(range(1031 - METRIC_HISTORY_LIMIT, 1031))
    # zero_grad discarded the abandoned accumulation's metrics.
    assert all("reward" not in row for row in history)


def test_custom_metric_rows_keep_their_step_through_status_persistence(tmp_path, monkeypatch):
    """A controller may report 64 metrics per call; the persisted row must still carry its step."""
    from flash.runner.lifecycle.status import _sanitize_status_value

    worker, context, _, beats = _managed_worker(tmp_path, monkeypatch)
    many = {f"m{i:02d}": float(i) for i in range(64)}
    _commit_steps(
        worker,
        context,
        monkeypatch,
        [
            ("forward_backward", {"metrics": many}),
            ("forward_backward", {"metrics": {"other": 1.0}}),
            ("optim_step", {"metrics": {"grad_norm": 1.0, "learning_rate": 1e-5}}),
        ],
    )
    hb = next(c for c in beats.call_args_list if c.args[0] == "custom_step").kwargs
    (row,) = _sanitize_status_value({"metrics_last": hb["metrics_last"]})["metrics_last"]
    assert "truncated" not in row
    assert row["step"] == 1
    assert row["grad_norm"] == 1.0
    assert row["learning_rate"] == 1e-5
    assert len(row) == 64
    # controller metrics fill the remaining keys in the order they were reported.
    assert row["m00"] == 0.0
    assert "other" not in row


def test_custom_replayed_step_replaces_its_row(tmp_path, monkeypatch):
    worker, context, _, beats = _managed_worker(tmp_path, monkeypatch)
    # a backlog that already holds step 1 (e.g. a session restored at step 0 replaying it).
    context.heartbeat_state.metrics_last[:] = [{"step": 1, "grad_norm": 9.0}]
    _commit_steps(worker, context, monkeypatch, [("optim_step", {"metrics": {"grad_norm": 1.0}})])
    step = next(c for c in beats.call_args_list if c.args[0] == "custom_step")
    assert step.kwargs["metrics_last"] == [{"grad_norm": 1.0, "step": 1}]
