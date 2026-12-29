"""Offline launch through the SFT parent, including the real child stdout handler."""

import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import huggingface_hub as hub
import pyarrow.parquet as pq
import pytest

from flash.adapters.targets import resolve_lora_targeting
from flash.core.catalog import INKLING_ID, INKLING_REVISION
from flash.core.spec import EnvironmentSpec, JobSpec, TrainSpec
from flash.engine.plan import model_config_probe, vram
from flash.engine.profiling.sft_workload import prepare_sft_workload
from flash.engine.profiling.workload_profile import (
    WorkloadProfileMismatch,
    sft_profile_input_digest,
)
from flash.engine.worker import perf
from flash.engine.worker.io import artifacts, heartbeat
from flash.engine.worker.model import adapter
from flash.engine.worker.train.core.child.readiness import publish_ready
from flash.engine.worker.train.core.lifecycle import finalize
from flash.engine.worker.train.entry import backend_common, sft_train
from flash.engine.worker.train.sft.setup import inkling
from tests.test_inkling_tokenizer import tokenizer as tokenizer


@pytest.fixture
def warm_start(worker_context, tmp_path, monkeypatch):
    spec = JobSpec(
        model=INKLING_ID,
        model_revision=INKLING_REVISION,
        thinking=True,
        environment=EnvironmentSpec(id="team/example", resolved_sha="a" * 40),
        train=TrainSpec(
            epochs=1,
            lora_rank=8,
            lora_alpha=12,
            init_from_adapter="team/repo:sft/previous",
            init_from_adapter_revision="c" * 40,
        ),
        workload_profile_producer_version="1.0.0",
    )
    # An absolute test run directory keeps all of the worker's scratch data inside tmp_path.
    worker_context.config = replace(
        worker_context.config,
        spec=spec,
        thinking=True,
        seed=spec.seed,
        run_id=str(tmp_path / "run"),
    )
    targeting = resolve_lora_targeting(INKLING_ID, algorithm="sft", multimodal=False)
    config = {
        "base_model_name_or_path": INKLING_ID,
        "revision": INKLING_REVISION,
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": 8,
        "lora_alpha": 12,
        "exclude_modules": targeting.exclude_modules,
    }
    source = tmp_path / "source"
    source.mkdir()
    (source / "adapter_config.json").write_text(json.dumps(config))
    monkeypatch.setattr(adapter, "_download_adapter", Mock(return_value=str(source)))
    return source


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"revision": ""}, "revision"),
        ({"revision": "d" * 40}, "revision"),
        ({"base_model_name_or_path": ""}, "base model"),
        ({"exclude_modules": "different"}, "targeting"),
        ({"use_rslora": True}, "uniform"),
        ({"alpha_pattern": {"proj": 6}}, "uniform"),
        ({"lora_alpha": 16}, "alpha"),
    ],
)
def test_parent_rejects_incompatible_delta(warm_start, worker_context, changes, error):
    path = warm_start / "adapter_config.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), **changes}))
    with pytest.raises(ValueError, match=error):
        sft_train._warmstart_adapter_path(
            INKLING_ID, INKLING_REVISION, 8, 12, context=worker_context
        )


def test_worker_requires_pin_before_preparation(worker_context):
    spec = JobSpec(model=INKLING_ID, environment=EnvironmentSpec(id="team/example"))
    with pytest.raises(ValueError, match="managed revision"):
        sft_train.run_sft_train(spec, context=worker_context)


@pytest.fixture
def quote(tokenizer, warm_start, worker_context, monkeypatch):
    spec = worker_context.config.spec
    version = spec.workload_profile_producer_version
    digest = sft_profile_input_digest(
        spec, tokenizer_revision=INKLING_REVISION, producer_version=version
    )
    spec = replace(spec, workload_profile_input_digest=digest)
    rows = [
        {
            "prompt_messages": [{"role": "user", "content": "question"}],
            "output": [{"role": "assistant", "content": f"<think>reason</think>{text}"}],
        }
        for text in ("first", "second")
    ]
    env = SimpleNamespace(dataset=lambda: rows, sft_completion=lambda row: row["output"])
    quote = prepare_sft_workload(
        spec,
        env,
        tokenizer_loader=lambda *_: tokenizer,
        producer_version=version,
        require_processor=False,
    ).profile
    assert quote.architecture_mode == "inkling-loop"
    assert quote.authoritative_steps == 2
    worker_context.config = replace(
        worker_context.config, spec=replace(spec, workload_profile=quote.to_dict())
    )
    # A custom environment retains fewer rows. Repeat the realized row to the quoted horizon.
    rows.pop()
    monkeypatch.setattr(worker_context, "require_active_env", lambda: env)
    monkeypatch.setattr(sft_train, "seed_training_rngs", Mock())
    monkeypatch.setattr(sft_train, "_probe_gpu_in_subprocess", Mock(return_value={"memory_gb": 80}))
    monkeypatch.setattr(perf, "gpu_diagnostics", Mock(return_value={}))
    sampler = Mock()
    sampler.start.return_value.stop_gb.return_value = 60
    monkeypatch.setattr(sft_train, "_NvidiaSmiPeakSampler", Mock(return_value=sampler))
    monkeypatch.setattr(heartbeat, "heartbeat", Mock())
    monkeypatch.setattr(artifacts, "load_tokenizer", Mock(return_value=tokenizer))
    monkeypatch.setattr(artifacts, "prefetch_model", Mock(return_value=1.0))
    return quote


def test_parent_rejects_quote_for_another_tokenizer(quote, worker_context):
    stale = replace(quote, tokenizer_revision="d" * 40)
    spec = replace(worker_context.config.spec, workload_profile=stale.to_dict())
    worker_context.config = replace(worker_context.config, spec=spec)
    with pytest.raises(WorkloadProfileMismatch, match="tokenizer revision"):
        sft_train.run_sft_train(context=worker_context)
    artifacts.prefetch_model.assert_not_called()


def test_inkling_parent_launch(quote, warm_start, worker_context, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(hub, "snapshot_download", Mock(return_value=str(tmp_path / "snapshot")))
    monkeypatch.setattr(model_config_probe, "_CONFIG_PROBE_MEMO", {})
    monkeypatch.setattr(
        vram, "fetch_hf_model_geometry", Mock(return_value=(26.3886, 201024, 2304, 24, 24))
    )
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(LoraConfig=SimpleNamespace))
    monkeypatch.setenv("WANDB_API_KEY", "mock-test-key")
    monkeypatch.setattr(sft_train, "resolve_verl_python", Mock(return_value="/worker/bin/python"))
    monkeypatch.setattr(sft_train, "probe_verl_capabilities", Mock(side_effect=AssertionError))
    monkeypatch.setattr(
        inkling,
        "subprocess",
        Mock(check_output=Mock(side_effect=[str(tmp_path), "/worker/site", "1"])),
    )
    monkeypatch.setattr(sft_train, "_restore_verl_resume", Mock(return_value=0))
    monkeypatch.setattr(sft_train._VerlCheckpointWatcher, "start", Mock())
    monkeypatch.setattr(sft_train._VerlCheckpointWatcher, "stop", Mock())
    monkeypatch.setattr(sft_train, "_export_checkpoint_adapter", Mock())
    monkeypatch.setattr(artifacts, "upload_artifact_folder", Mock())
    monkeypatch.setattr(artifacts, "publish_deployable_checkpoint", Mock())
    monkeypatch.setattr(finalize, "write_train_meta", Mock())

    def stream(cmd, *, env, on_line, silence_watchdog):
        python, flag, module, path = cmd
        assert python.endswith("/inkling-venv/bin/python")
        assert (flag, module) == ("-m", "flash.engine.worker.train.sft.child.inkling")
        assert env["HF_HUB_OFFLINE"] == "1"
        assert env["FLASH_CHECKPOINT_MODEL_REVISION"] == INKLING_REVISION
        launch = Path(path).read_text()
        assert "mock-test-key" not in launch
        opts = SimpleNamespace(**json.loads(launch))
        assert opts.model_path == str(tmp_path / "snapshot")
        assert opts.lora_adapter_path == str(warm_start)
        assert (opts.lora_rank, opts.lora_alpha) == (8, 12)
        assert opts.train_batch_size == opts.micro_batch == opts.n_gpus_per_node == 1
        assert opts.gradient_checkpointing
        assert not opts.reentrant_checkpointing
        assert opts.resume_step == 0
        assert opts.loop_epochs == 2
        assert opts.total_steps == opts.total_training_steps == quote.authoritative_steps
        assert opts.max_length == 2048
        assert not opts.multimodal
        assert opts.wandb
        (row,) = pq.read_table(opts.train_files).to_pylist()
        assert 0 < sum(row["loss_mask"]) < len(row["input_ids"]) <= opts.max_length
        publish_ready(opts)
        on_line('FLASH_WANDB_LINK {"wandb_url":"https://example.test/run","wandb_id":"run"}\n')
        on_line("step:1 train/loss:1.5 train/grad_norm:2.0 train/lr:1e-05\n")
        on_line("step:2 train/loss:1.2 train/grad_norm:1.0 train/lr:5e-06\n")
        (Path(opts.local_dir) / "global_step_2").mkdir()
        return 0

    monkeypatch.setattr(backend_common, "_run_streaming_verl_subprocess", stream)
    sft_train.run_sft_train(context=worker_context)
    assert "no sampled SFT target" not in capsys.readouterr().out
    artifacts.load_tokenizer.assert_called_once_with(INKLING_ID, revision=INKLING_REVISION)
    artifacts.prefetch_model.assert_called_once_with(
        INKLING_ID, revision=INKLING_REVISION, context=worker_context
    )
    snapshot = hub.snapshot_download.call_args.kwargs
    assert snapshot["repo_id"] == INKLING_ID
    assert snapshot["revision"] == INKLING_REVISION
    assert snapshot["local_files_only"]
    assert (
        sft_train._export_checkpoint_adapter.call_args.kwargs["model_revision"] == INKLING_REVISION
    )
    history = [
        {"step": 1, "loss": 1.5, "grad_norm": 2.0, "learning_rate": 1e-5},
        {"step": 2, "loss": 1.2, "grad_norm": 1.0, "learning_rate": 5e-6},
    ]
    steps = [
        c.kwargs
        for c in heartbeat.heartbeat.call_args_list
        if c.args[0] == "sft_step" and c.kwargs.get("force")
    ]
    assert [step["metrics_last"] for step in steps] == [history[:1], history]
    assert worker_context.heartbeat_state.metrics_last == history
    meta = finalize.write_train_meta.call_args.kwargs
    assert meta["step"] == 2
    assert meta["heartbeat_fields"]["metrics_last"] == history
    notes = meta["notes"]
    assert notes["loss_curve"] == [1.5, 1.2]
    assert notes["wandb_id"] == "run"
    assert notes["warm_started"]
    assert not notes["resumed"]
    assert notes["packing"] == notes["realized_packing"] == "exact-unpacked"
    assert notes["trainer"] == "inkling"
    assert notes["verl_backend"] is None
    assert meta["train_tokens"] == 2 * notes["realized_max_length"]
