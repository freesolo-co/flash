"""CPU-only coverage for the single-device Inkling PEFT checkpoint boundary."""

import contextlib
import json
import shutil
import uuid
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from safetensors.numpy import save_file

from flash.adapters.lora_rank import inspect_adapter_config
from flash.adapters.targets import resolve_lora_targeting
from flash.artifacts import api
from flash.core.catalog import INKLING_ID, INKLING_REVISION
from flash.engine.support.verl_checkpoint import (
    INKLING_GRPO_STATE_FORMAT,
    expected_native_fsdp_shard_names,
    inspect_inkling_checkpoint_manifest,
)
from flash.engine.worker.io import artifacts, heartbeat
from flash.engine.worker.train.entry import rl_train_runner as runner
from flash.engine.worker.train.entry import sft_train
from flash.engine.worker.train.rl.launch import checkpoints as rl
from flash.engine.worker.train.sft.setup import checkpoints as sft
from flash.engine.worker.verl import checkpoints

_TARGET = "model.language_model.layers.0.self_attn.q_proj"
_EXCLUDE = resolve_lora_targeting(INKLING_ID, algorithm="sft", multimodal=False).exclude_modules


def _save(root, step=3, *, remote=False, module=_TARGET, value=1.0, **config):
    directory = root / (f"checkpoint-{step}" if remote else f"global_step_{step}")
    adapter = directory / "huggingface"
    adapter.mkdir(parents=True)
    (directory / "training_state.pt").write_bytes(b"opaque optimizer and RNG state")
    (directory / "inkling_state.json").write_text(
        json.dumps({"format": "inkling-peft-v1", "step": step, "world_size": 1})
    )
    cfg = {
        "base_model_name_or_path": INKLING_ID,
        "revision": INKLING_REVISION,
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": 2,
        "lora_alpha": 4,
        "target_modules": [module],
        "exclude_modules": _EXCLUDE,
        **config,
    }
    (adapter / "adapter_config.json").write_text(json.dumps(cfg))
    save_file(
        {
            f"base_model.model.{module}.lora_A.weight": np.ones((2, 3), dtype=np.float32),
            f"base_model.model.{module}.lora_B.weight": np.full((4, 2), value, dtype=np.float32),
        },
        str(adapter / "adapter_model.safetensors"),
    )
    return directory


def _fsdp(path):
    path.mkdir(parents=True, exist_ok=True)
    (path / "fsdp_config.json").write_text('{"FSDP_version":2,"world_size":1}')
    for name in expected_native_fsdp_shard_names(1):
        (path / name).write_bytes(b"shard")
    return path


def _export(directory, destination, *, exclude=_EXCLUDE):
    sft._export_checkpoint_adapter(
        str(directory),
        str(destination),
        model_id=INKLING_ID,
        model_revision=INKLING_REVISION,
        python_bin="no-merger",
        exclude_modules=exclude,
    )


@pytest.fixture
def inkling(worker_context, monkeypatch):
    spec = SimpleNamespace(
        model=INKLING_ID,
        model_revision=INKLING_REVISION,
        gpu=SimpleNamespace(spot=True),
        train=SimpleNamespace(init_from_adapter="prepared"),
    )
    monkeypatch.setattr(worker_context, "config", replace(worker_context.config, spec=spec))
    monkeypatch.setattr(artifacts, "resolve_cached_model_commit", lambda *args: INKLING_REVISION)
    return worker_context


@pytest.mark.parametrize(
    "raw",
    [
        "not json",
        "null",
        "[]",
        '{"format":"inkling-peft-v1","world_size":1}',
        '{"format":"inkling-peft-v1","step":1,"step":1,"world_size":1}',
        '{"format":"inkling-peft-v1","step":true,"world_size":1}',
        '{"format":"inkling-peft-v1","step":1.0,"world_size":1}',
        '{"format":"inkling-peft-v1","step":1,"world_size":true}',
        '{"format":"inkling-peft-v1","step":1,"world_size":1.0}',
        '{"format":"inkling-peft-v1","step":1,"world_size":2}',
        '{"format":"inkling-peft-v1","step":2,"world_size":1}',
        '{"format":"inkling-peft-v2","step":1,"world_size":1}',
        '{"format":"inkling-peft-v1","step":1,"world_size":1,"FSDP_version":2}',
    ],
)
def test_inkling_stamp_is_strict_and_bound_to_directory(tmp_path, raw):
    path = _save(tmp_path, 1)
    (path / "inkling_state.json").write_text(raw)
    assert not inspect_inkling_checkpoint_manifest(str(path), expected_world_size=1).loadable


@pytest.mark.parametrize(
    "member",
    [
        "training_state.pt",
        "inkling_state.json",
        "huggingface/adapter_config.json",
        "huggingface/adapter_model.safetensors",
    ],
)
@pytest.mark.parametrize("kind", ["missing", "empty", "symlink"])
def test_incomplete_inkling_snapshot_is_not_recoverable(tmp_path, member, kind):
    path = _save(tmp_path, remote=True)
    target = path / member
    target.rename(tmp_path / "old")
    if kind == "empty":
        target.touch()
    elif kind == "symlink":
        target.symlink_to(tmp_path / "old")
    assert not inspect_inkling_checkpoint_manifest(str(path), expected_world_size=1).loadable


def test_single_device_formats_cannot_cross_restore_or_export(tmp_path):
    inkling = _save(tmp_path)
    fsdp = _fsdp(tmp_path / "global_step_4")
    assert checkpoints.inspect_resume_checkpoint(str(fsdp), world_size=1).loadable
    assert not checkpoints.inspect_resume_checkpoint(str(inkling), world_size=1).loadable
    for path, width in ((inkling, 2), (fsdp, 1)):
        assert not checkpoints.inspect_resume_checkpoint(
            str(path), world_size=width, model_id=INKLING_ID
        ).loadable
    with pytest.raises(RuntimeError, match="Inkling"):
        _export(fsdp, tmp_path / "out")
    with pytest.raises(RuntimeError, match="Inkling"):
        checkpoints.export_peft_adapter(str(inkling), str(tmp_path / "out"), python_bin="no-merger")
    _fsdp(inkling)
    _fsdp(inkling / "actor")
    (inkling / "actor" / "huggingface").mkdir()
    for model in (INKLING_ID, "other"):
        assert not checkpoints.inspect_resume_checkpoint(
            str(inkling), world_size=1, model_id=model
        ).loadable


@pytest.mark.parametrize(
    "config",
    [
        {"base_model_name_or_path": "wrong"},
        {"revision": "wrong"},
        {"revision": None},
        {"use_rslora": True},
        {"alpha_pattern": {"q_proj": 2}},
        {"exclude_modules": None},
        {"exclude_modules": "wrong"},
        {"target_parameters": ["experts.gate_up_proj"]},
        {"target_modules": ["q_proj", "v_proj"]},
        {"r": 3},
        {"peft_type": "OTHER"},
        {"module": "model.visual.q_proj"},
        {"module": "model.unrelated.q_proj"},
        {"value": 0.0},
        {"value": float("nan")},
    ],
)
def test_native_export_preserves_provenance_and_tensor_guards(tmp_path, config):
    with pytest.raises(RuntimeError):
        _export(_save(tmp_path, **config), tmp_path / "out")


@pytest.mark.parametrize("targets", [[_TARGET], ["q_proj"], "all-linear"])
def test_native_export_is_a_warmstart_and_does_not_edit_snapshot(
    tmp_path, monkeypatch, inkling, targets
):
    path = _save(tmp_path, target_modules=targets)
    original = (path / "huggingface/adapter_config.json").read_bytes()
    with pytest.raises(RuntimeError, match="exclude_modules"):
        _export(path, tmp_path / "bad", exclude=None)
    out = tmp_path / "adapter"
    _export(path, out)
    assert {f.name for f in out.iterdir()} == {
        "adapter_model.safetensors",
        "adapter_config.json",
        "base_model_provenance.json",
    }
    assert (path / "huggingface/adapter_config.json").read_bytes() == original
    assert json.loads((out / "base_model_provenance.json").read_text()) == {
        "model_id": INKLING_ID,
        "requested_revision": INKLING_REVISION,
        "resolved_commit": INKLING_REVISION,
    }
    cfg = json.loads((out / "adapter_config.json").read_text())
    assert cfg["target_modules"] == "all-linear"
    assert cfg["exclude_modules"] == _EXCLUDE
    metadata = inspect_adapter_config(cfg, source="checkpoint", target_model=INKLING_ID)
    monkeypatch.setattr(sft_train._worker_adapter, "_download_adapter", lambda *a, **kw: str(out))
    targeting = resolve_lora_targeting(INKLING_ID, algorithm="sft", multimodal=False)
    assert sft_train._warmstart_adapter_path(
        INKLING_ID, INKLING_REVISION, metadata.rank, metadata.alpha, targeting, context=inkling
    ) == str(out)


def test_restore_selects_latest_compatible_and_discards_invalid_fallback(
    tmp_path, monkeypatch, inkling
):
    valid = _save(tmp_path, remote=True)
    wrong_base = _save(tmp_path, 5, remote=True, base_model_name_or_path="wrong")
    fsdp = _fsdp(tmp_path / "checkpoint-7")
    candidates = [fsdp, wrong_base, valid]

    def download(*, prefer, context):
        return next((str(p) for p in candidates if prefer(str(p))), str(candidates[0]))

    monkeypatch.setattr(artifacts, "resume_checkpoint", download)
    local = tmp_path / "staged"
    assert sft_train._restore_verl_resume(str(local), world_size=1, context=inkling) == 3
    assert checkpoints.completed_checkpoint_step(str(local)) == 3
    assert (local / "global_step_3/training_state.pt").is_file()
    stale = tmp_path / "stale"
    _fsdp(stale / "global_step_3")
    with pytest.raises(FileExistsError):
        sft_train._restore_verl_resume(str(stale), world_size=1, context=inkling)
    assert not (stale / "latest_checkpointed_iteration.txt").exists()
    candidates.pop()
    other = tmp_path / "restart"
    assert sft_train._restore_verl_resume(str(other), world_size=1, context=inkling) == 0
    assert not other.exists()


def _watcher(root, context):
    return sft._VerlCheckpointWatcher(
        local_dir=str(root),
        export_root=str(root / "exports"),
        python_bin="no-merger",
        model_id=INKLING_ID,
        model_revision=INKLING_REVISION,
        required_steps=(3,),
        exclude_modules=_EXCLUDE,
        context=context,
    )


@pytest.mark.parametrize("damage", ["missing", "symlink", "malformed", "orphan", "name"])
def test_spot_only_invalid_snapshot_never_replaces_last_good_upload(
    tmp_path, monkeypatch, inkling, damage
):
    watcher = _watcher(tmp_path, inkling)
    path = _save(tmp_path, 5)
    adapter = path / "huggingface"
    weights = adapter / "adapter_model.safetensors"
    if damage == "missing":
        (path / "training_state.pt").unlink()
    elif damage == "symlink":
        adapter.rename(tmp_path / "external")
        adapter.symlink_to(tmp_path / "external", target_is_directory=True)
    elif damage == "malformed":
        weights.write_bytes(b"not safetensors")
    elif damage == "orphan":
        save_file({f"base_model.model.{_TARGET}.lora_A.weight": np.ones((2, 3))}, str(weights))
    else:
        path = path.rename(tmp_path / "global_step_05")
    monkeypatch.setattr(
        artifacts, "upload_resume_checkpoint", lambda *a, **kw: pytest.fail("uploaded")
    )
    with pytest.raises(RuntimeError, match="Inkling"):
        watcher._publish(5, str(path))
    assert not (Path(watcher.staging_root) / "global_step_5").exists()


def test_watcher_publishes_then_spot_only_save_round_trips_through_storage(
    tmp_path, monkeypatch, inkling, request
):
    from tests.test_azure_artifacts import MemoryContainer

    container = MemoryContainer()
    monkeypatch.setattr(api, "open_container", lambda token=None: contextlib.nullcontext(container))
    monkeypatch.setattr(artifacts, "artifact_api", api.ArtifactStore)
    monkeypatch.setattr(heartbeat, "heartbeat", lambda *a, **kw: None)
    repo = "Freesolo-Co/flashrun-test"
    run = f"inkling-{uuid.uuid4().hex}"
    monkeypatch.setattr(
        inkling, "config", replace(inkling.config, hf_repo=repo, phase="sft", run_id=run)
    )
    request.addfinalizer(lambda: shutil.rmtree(Path("/tmp/resume/sft", run), ignore_errors=True))
    watcher = _watcher(tmp_path, inkling)
    _save(tmp_path)
    _save(tmp_path, 5)
    tracker = tmp_path / "latest_checkpointed_iteration.txt"
    tracker.write_text("3")
    assert [step for step, _ in watcher._pending()] == [3]
    tracker.write_text("5")
    watcher.start()
    watcher.stop(require_complete=True)
    assert watcher.lifecycle.deployable_published_steps == {3}
    assert watcher.lifecycle.facts(5).resume_uploaded
    assert (Path(watcher.published_dir) / "step-3").is_file()
    prefix = f"sft/{run}"
    files = api.ArtifactStore().list_repo_files(repo_id=repo, repo_type="dataset")
    assert f"{prefix}/checkpoints/step-3/adapter/base_model_provenance.json" in files
    assert not any("step-5/adapter" in f or "fsdp_config" in f for f in files)
    assert [f for f in files if f.endswith("training_state.pt")] == [
        f"{prefix}/checkpoint/checkpoint-5/training_state.pt"
    ]
    local = tmp_path / "resume"
    assert sft_train._restore_verl_resume(str(local), world_size=1, context=inkling) == 5
    assert checkpoints.completed_checkpoint_step(str(local)) == 5
    restored = local / "global_step_5"
    assert (restored / "training_state.pt").read_bytes() == b"opaque optimizer and RNG state"
    _export(restored, tmp_path / "final")


def _public_export(monkeypatch, source, destination):
    from unittest.mock import Mock

    from flash.serve.deployment import export

    def download(*, local_dir, **kwargs):
        shutil.copytree(source, Path(local_dir) / "adapter")

    hub = Mock()
    hub.return_value.upload_folder.side_effect = lambda **kw: shutil.copytree(
        kw["folder_path"], destination
    )
    monkeypatch.setattr(api, "download_snapshot", download)
    monkeypatch.setattr(export, "_hf_api", lambda: hub)
    export.export_adapter(
        source_repo="org/job",
        source_subfolder="adapter",
        dest_repo="org/dest",
        source_token="fake",
        dest_token="fake",
        base_model=INKLING_ID,
        base_model_revision=INKLING_REVISION,
    )
    assert (
        json.loads((destination / "adapter_config.json").read_text())["exclude_modules"] == _EXCLUDE
    )
    weights = "adapter_model.safetensors"
    assert (destination / weights).read_bytes() == (source / weights).read_bytes()


def test_public_export_preserves_conditional_namespace(tmp_path, inkling, monkeypatch):
    source = tmp_path / "adapter"
    _export(_save(tmp_path), source)
    _public_export(monkeypatch, source, tmp_path / "export")


def test_real_peft_cpu_round_trip(tmp_path, inkling, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers.models.inkling2_loop")
    peft = pytest.importorskip("peft")
    from flash.engine.worker.train.sft.child import inkling as runtime
    from flash.engine.worker.train.sft.child.inkling_model import attach_lora, load_delta
    from tests.test_inkling_model import tiny_model

    def fresh():
        model = attach_lora(tiny_model(), 4, 8)
        optimizer = torch.optim.AdamW(p for p in model.parameters() if p.requires_grad)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
        return model, optimizer, scheduler

    trained, optimizer, scheduler = fresh()
    for weight in trained.parameters():
        if weight.requires_grad:
            weight.grad = torch.ones_like(weight)
    optimizer.step()
    scheduler.step()
    opts = SimpleNamespace(local_dir=tmp_path, save_at_steps=(), total_steps=3, resume_step=1)
    runtime._save(opts, 1, trained, optimizer, scheduler, torch.device("cpu"))
    path = tmp_path / "global_step_1"
    assert checkpoints.completed_checkpoint_step(str(tmp_path)) == 1
    assert checkpoints.inspect_resume_checkpoint(
        str(path), model_id=INKLING_ID, model_revision=INKLING_REVISION, world_size=1
    ).loadable
    out = tmp_path / "adapter"
    _export(path, out)
    assert not (out / "README.md").exists()
    resumed, opt, sched = fresh()
    runtime._restore(opts, resumed, opt, sched, torch.device("cpu"))
    torch.testing.assert_close(opt.state_dict(), optimizer.state_dict())
    assert sched.state_dict() == scheduler.state_dict()
    child = attach_lora(tiny_model(), 4, 8)
    load_delta(child, out)
    exported = tmp_path / "export"
    _public_export(monkeypatch, out, exported)
    vanilla = peft.PeftModel.from_pretrained(tiny_model(), str(exported), is_trainable=True)
    expected = peft.get_peft_model_state_dict(trained, save_embedding_layers=False)
    assert expected
    assert all("model.language_model" in key for key in expected)
    for loaded in (resumed, child, vanilla):
        actual = peft.get_peft_model_state_dict(loaded, save_embedding_layers=False)
        torch.testing.assert_close(actual, expected)


@pytest.fixture
def grpo_store(inkling, monkeypatch):
    from tests.test_azure_artifacts import MemoryContainer

    container = MemoryContainer()
    monkeypatch.setattr(api, "open_container", lambda token=None: contextlib.nullcontext(container))
    monkeypatch.setattr(artifacts, "artifact_api", api.ArtifactStore)
    monkeypatch.setattr(heartbeat, "heartbeat", lambda *a, **kw: None)
    run = f"inkling-{uuid.uuid4().hex}"
    monkeypatch.setattr(
        inkling,
        "config",
        replace(
            inkling.config, hf_repo="Freesolo-Co/flashrun-test", phase="grpo", run_id=run, attempt=1
        ),
    )
    yield inkling
    shutil.rmtree(Path("/tmp/resume/grpo", run), ignore_errors=True)


def _rl_snapshot(root, step):
    path = _save(root, step)
    (path / "inkling_state.json").write_text(
        json.dumps({"format": INKLING_GRPO_STATE_FORMAT, "step": step, "world_size": 1})
    )
    (root / "latest_checkpointed_iteration.txt").write_text(str(step))
    return path


def _uploader(root, context, *, resume=0, required=(1,)):
    evidence = runner._StepMetricState(resume_step=resume)
    evidence.grad_norms.update({1: 0.1, 2: 0.0})
    return rl._VerlResumeUploader(
        str(root),
        resume_step=resume,
        required_steps=required,
        metric_evidence=evidence,
        export_root=str(root / "exports"),
        model_id=INKLING_ID,
        model_revision=INKLING_REVISION,
        exclude_modules=_EXCLUDE,
        preprocessor=SimpleNamespace(
            save_pretrained=lambda dest: Path(dest, "tokenizer.json").write_text("{}")
        ),
        context=context,
    )


def test_grpo_private_storage_restores_evidence_before_publication(tmp_path, grpo_store):
    context = grpo_store
    root = tmp_path / "first"
    named = _rl_snapshot(root, 1)
    original = (named / "huggingface/adapter_config.json").read_bytes()
    _rl_snapshot(root, 2)
    first = _uploader(root, context)
    first.start()
    first.stop()
    assert first._error is None
    assert first.lifecycle.facts(2).resume_uploaded
    assert (root / ".published/step-1").is_file()
    assert (named / "huggingface/adapter_config.json").read_bytes() == original

    def files():
        return api.ArtifactStore().list_repo_files(
            repo_id=context.config.hf_repo, repo_type="dataset"
        )

    assert any("required-adapters/attempt-1/step-1/adapter/" in f for f in files())
    assert not any("checkpoints/step-1/" in f for f in files())
    target = tmp_path / "replacement"
    assert (
        rl._restore_verl_resume(str(target), world_size=1, required_steps=(1,), context=context)
        == 2
    )
    restarted = _uploader(target, context, resume=2)
    restarted.restore_staged_adapters(2)
    assert restarted.metric_evidence.prior_positive_grad_step == 1
    assert Path(restarted.staged_adapters[1], "tokenizer.json").exists()
    restarted.allow_deployable_publication()
    restarted.start()
    restarted.stop()
    restarted.raise_if_incomplete()
    assert any("checkpoints/step-1/adapter/base_model_provenance.json" in f for f in files())
    final = tmp_path / "final"
    runner._export_final_adapter(
        str(target / "global_step_2"),
        str(final),
        {"model_id": INKLING_ID, "model_revision": INKLING_REVISION},
        "no-merger",
    )
    assert (final / "base_model_provenance.json").is_file()
    assert (final / "adapter_model.safetensors").read_bytes() == (
        root / "global_step_2/huggingface/adapter_model.safetensors"
    ).read_bytes()


@pytest.mark.parametrize("failure", ["staged", "skipped", "exception", "private"])
def test_grpo_no_rotation_without_both_receipts(tmp_path, grpo_store, monkeypatch, failure):
    _rl_snapshot(tmp_path, 1)
    first = _uploader(tmp_path, grpo_store, required=())
    first.start()
    first.stop()
    assert first.lifecycle.facts(1).resume_uploaded
    _rl_snapshot(tmp_path, 2)

    def fail(*args, **kwargs):
        if failure == "exception":
            raise OSError("offline")
        return artifacts.PublicationResult(
            resume_staged=failure == "staged", skipped_reason=failure
        )

    if failure == "private":
        monkeypatch.setattr(artifacts, "upload_artifact_folder", lambda *a, **kw: False)
    else:
        monkeypatch.setattr(artifacts, "upload_resume_checkpoint", fail)
    uploader = _uploader(tmp_path, grpo_store, resume=1, required=(2,))
    uploader.start()
    uploader.stop()
    assert uploader._error is None
    assert not (tmp_path / ".published/step-2").exists()
    assert not uploader.lifecycle.facts(2).resume_uploaded
    assert (
        rl._restore_verl_resume(
            str(tmp_path / "recovered"), world_size=1, required_steps=(2,), context=grpo_store
        )
        == 1
    )


def test_native_grpo_does_not_upload_sft_or_accept_missing_evidence(
    tmp_path, grpo_store, monkeypatch
):
    _save(tmp_path, 1)
    (tmp_path / "latest_checkpointed_iteration.txt").write_text("1")
    watcher = _uploader(tmp_path, grpo_store, required=())
    watcher.start()
    watcher.stop()
    with pytest.raises(RuntimeError, match="uploader failed"):
        watcher.raise_if_incomplete()
    assert not watcher.lifecycle.facts(1).resume_uploaded
    bad = _rl_snapshot(tmp_path, 2).rename(tmp_path / "checkpoint-2")
    assert not inspect_inkling_checkpoint_manifest(str(bad), expected_world_size=1).loadable
    monkeypatch.setattr(
        artifacts,
        "resume_checkpoint",
        lambda **kw: (
            str(bad) if not kw["prefer"](str(bad)) else pytest.fail("unverified checkpoint")
        ),
    )
    with pytest.raises(RuntimeError, match="missing a regular"):
        rl._restore_verl_resume(str(tmp_path / "target"), world_size=1, context=grpo_store)
    (bad / rl._RESUME_MANIFEST).write_text('{"version":2,"version":2}')
    with pytest.raises(RuntimeError, match="unreadable"):
        rl._restore_verl_resume(str(tmp_path / "target"), world_size=1, context=grpo_store)
