"""Admission, preflight and interpreter isolation, also exercised by the ordinary CPU CI job."""

import os
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from flash.core.catalog import INKLING_ID, INKLING_REVISION
from flash.custom import inkling
from flash.engine.worker.entry import worker
from flash.engine.worker.io import artifacts
from flash.engine.worker.runtime.state import WorkerConfig, WorkerContext
from flash.engine.worker.train.sft.setup import inkling as overlay

MARKER = "_FLASH_INKLING_CUSTOM_PYTHON"


def context(model=INKLING_ID):
    spec = SimpleNamespace(model=model)
    return WorkerContext(WorkerConfig(spec=spec, run_mode="custom", attempt=7))


def test_custom_runtime_reexec_uses_only_env_between_occupancy_and_cuda(monkeypatch, tmp_path):
    entered = []
    executable = str(tmp_path / "inkling-venv/bin/python")
    env = {
        "FLASH_CUSTOM_SESSION_TOKEN": "synthetic-session-token",
        "FLASH_JOB_SPEC_PATH": str(tmp_path / "spec.json"),
        "ATTEMPT": "7",
        "FLASH_RUN_DEADLINE_AT": "2000000000",
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv(MARKER, raising=False)

    def replace(binary, args, environ):
        entered.append("exec")
        assert binary == executable
        assert args == [binary, "-m", "flash.engine.worker"]
        assert environ[MARKER] == executable
        assert {k: environ[k] for k in env} == env
        raise SystemExit(0)

    def preflight(**kwargs):
        entered.append("occupancy")

    def cuda():
        entered.append("cuda")
        raise SystemExit(0)

    provision = Mock(return_value=(executable, {"wandb": False}))
    monkeypatch.setattr(overlay, "provision_inkling_runtime", provision)
    monkeypatch.setattr(inkling.tempfile, "mkdtemp", lambda **kw: str(tmp_path))
    monkeypatch.setattr(os, "execve", replace)
    monkeypatch.setattr(worker, "_preflight_gpu_occupancy_for_spec", preflight)
    monkeypatch.setattr(worker.worker_perf, "_force_fla_triton_gdn_on_sm100", cuda)
    with pytest.raises(SystemExit):
        worker._run_worker_mode(context=context())
    assert entered == ["occupancy", "exec"]
    monkeypatch.setattr(sys, "executable", executable)
    monkeypatch.setenv(MARKER, executable)
    with pytest.raises(SystemExit):
        worker._run_worker_mode(context=context())
    with pytest.raises(SystemExit):
        worker._run_worker_mode(context=context("Qwen/Qwen3.5-9B"))
    assert entered == ["occupancy", "exec", "occupancy", "cuda", "occupancy", "cuda"]
    provision.assert_called_once()
    assert provision.call_args.kwargs == {"worker": True}
    monkeypatch.setenv(MARKER, "wrong-venv")
    with pytest.raises(RuntimeError, match="interpreter mismatch"):
        inkling.ensure_runtime(context())


@pytest.mark.parametrize("worker_mode", [False, True])
def test_worker_overlay_installs_and_probes_storage_before_exec(monkeypatch, tmp_path, worker_mode):
    run = Mock()
    query = Mock(side_effect=[str(tmp_path), "/image/purelib", "1"])
    monkeypatch.setattr(overlay.subprocess, "run", run)
    monkeypatch.setattr(overlay.subprocess, "check_output", query)
    python, caps = overlay.provision_inkling_runtime("/image/python", tmp_path, worker=worker_mode)
    assert caps == {"wandb": True}
    assert (tmp_path / "worker.pth").read_text() == "/image/purelib\n"
    cmd = run.call_args.args[0]
    assert cmd[:6] == ["uv", "pip", "install", "--python", python, "--no-deps"]
    assert all("==" in pkg and not pkg.startswith("torch") for pkg in cmd[6:])
    packages = {pkg.split("==")[0] for pkg in cmd[6:]}
    probe = query.call_args.args[0]
    assert probe[:3] == [python, "-I", "-c"]
    for pkg, module in (
        ("azure-storage-blob", "azure.storage.blob"),
        ("azure-identity", "azure.identity"),
        ("cryptography", "cryptography.x509"),
        ("pydantic-settings", "pydantic_settings"),
    ):
        assert (pkg in packages) is worker_mode
        assert (module in probe[3]) is worker_mode
    compile(probe[3], "<probe>", "exec")


def test_hosted_overlay_uses_same_worker_dependencies(monkeypatch, tmp_path):
    from flash.serving.lambda_cloud import inkling_runtime as hosted

    provision = Mock(return_value=("/native/python", {}))
    execute = Mock()
    monkeypatch.setattr(hosted, "provision_inkling_runtime", provision)
    monkeypatch.setattr(hosted.tempfile, "mkdtemp", lambda **kw: str(tmp_path))
    monkeypatch.setattr(os, "execv", execute)
    hosted.main()
    provision.assert_called_once_with(sys.executable, str(tmp_path), worker=True)
    execute.assert_called_once_with(
        "/native/python", ["/native/python", "-m", "flash.serving.lambda_cloud.worker"]
    )


@pytest.mark.parametrize(
    ("revision", "staged"), [("", ""), ("a" * 40, ""), (INKLING_REVISION, "b" * 40)]
)
def test_refuse_unpinned_custom_weights(monkeypatch, tmp_path, revision, staged):
    import huggingface_hub as hub

    download = Mock(side_effect=AssertionError("must reject before loading weights"))
    monkeypatch.setattr(hub, "snapshot_download", download)
    monkeypatch.setenv("FLASH_WEIGHT_CACHE_DIR", str(tmp_path / "cache" / "hub"))
    monkeypatch.setenv("FLASH_WEIGHT_CACHE_COMMIT", staged)
    with pytest.raises(ValueError, match="pinned base revision"):
        artifacts.prefetch_model(INKLING_ID, revision, context=context())
    download.assert_not_called()


@pytest.mark.parametrize(
    "change",
    [
        {"revision": None},
        {"revision": "unstable"},
        {"gpu_count": 2},
        {"gpu_count": True},
        {"rank": 0},
        {"rank": 65},
        {"alpha": 0},
        {"max_tokens": 1},
        {"max_tokens": 2049},
        {"max_tokens": 2048.0},
    ],
)
def test_custom_rejects_invalid_native_loader_configuration(change):
    settings = {
        "revision": INKLING_REVISION,
        "gpu_count": 1,
        "rank": 64,
        "alpha": 128,
        "max_tokens": 2048,
    }
    with pytest.raises(ValueError, match="Inkling custom requires"):
        inkling.load_native(**{**settings, **change}, init_adapter=None)
