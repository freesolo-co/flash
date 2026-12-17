"""Modal CPU+GPU memory snapshots: class wiring, and what a restore must rebuild.

The snapshot is a byte copy of the snapshotted boot. These tests pin the contract that nothing
per-replica or tenant-scoped crosses it: the restore hook regenerates identity, settings, registry,
locks and LoRA entries, and wakes (re-allocates) the KV cache before the replica is admitted.
"""

from __future__ import annotations

import asyncio
import os
import sys
import types
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from flash.serving.app import gpu_snapshot


def _passthrough_decorator(*_a: Any, **_k: Any):
    def deco(obj: Any) -> Any:
        return obj

    return deco


@pytest.fixture(scope="module")
def modal_app_module(load_modal_app_under_stub):
    modal_stub = MagicMock(name="modal")
    modal_stub.concurrent.side_effect = _passthrough_decorator
    modal_stub.method.side_effect = _passthrough_decorator
    modal_stub.enter.side_effect = _passthrough_decorator
    modal_stub.exit.side_effect = _passthrough_decorator
    modal_stub.parameter.return_value = None
    app_mock = MagicMock(name="app")
    app_mock.cls.side_effect = _passthrough_decorator
    app_mock.local_entrypoint.side_effect = _passthrough_decorator
    modal_stub.App.return_value = app_mock
    return load_modal_app_under_stub(modal_stub)


def test_snapshot_class_options_only_when_enabled() -> None:
    assert gpu_snapshot.snapshot_class_options(False) == {}
    assert gpu_snapshot.snapshot_class_options(True) == {
        "enable_memory_snapshot": True,
        "experimental_options": {"enable_gpu_snapshot": True},
    }


def test_snapshot_models_are_catalog_models_on_single_gpu_tiers() -> None:
    from flash.serving.app.inference_provider import modal_gpus_for
    from flash.serving.src.engine.model_config import base_models

    for model in gpu_snapshot.GPU_SNAPSHOT_BASE_MODELS:
        assert model in base_models()
        assert gpu_snapshot.gpu_snapshot_enabled(model)
        # Modal: multi-GPU snapshots are generally incompatible; every tier here is one card.
        assert all(":" not in gpu for gpu in modal_gpus_for(model))
    assert not gpu_snapshot.gpu_snapshot_enabled("not/a-model")


def test_snapshot_engine_environment_pins_restore_sensitive_vllm_state() -> None:
    env = gpu_snapshot.SNAPSHOT_ENGINE_ENVIRONMENT
    assert env["VLLM_HOST_IP"] == "127.0.0.1"
    assert env["VLLM_RPC_BASE_PATH"].startswith("/tmp/")
    assert env["TORCHINDUCTOR_COMPILE_THREADS"] == "1"


def test_snapshot_class_splits_boot_and_restore_hooks(modal_app_module) -> None:
    modal = modal_app_module.modal
    modal.enter.reset_mock()
    cls = modal_app_module.engine_class(["H100"], "SnapProbe", snapshot=True)
    assert [call.kwargs for call in modal.enter.call_args_list] == [{"snap": True}, {"snap": False}]
    assert cls.__name__ == "SnapProbe"
    assert cls.pinned_gpu == ["H100"]

    modal.enter.reset_mock()
    plain = modal_app_module.engine_class(["H100"], "PlainProbe", snapshot=False)
    assert [call.kwargs for call in modal.enter.call_args_list] == [{}]
    assert not hasattr(plain, "restore")


def test_build_engine_forwards_snapshot_options_to_modal(modal_app_module) -> None:
    app = modal_app_module.app
    app.cls.reset_mock()
    modal_app_module._build_engine(["H100"], "SnapBuilt", 8, 8, snapshot=True)
    kwargs = app.cls.call_args.kwargs
    assert kwargs["enable_memory_snapshot"] is True
    assert kwargs["experimental_options"] == {"enable_gpu_snapshot": True}

    app.cls.reset_mock()
    modal_app_module._build_engine(["H100"], "PlainBuilt", 8, 8)
    kwargs = app.cls.call_args.kwargs
    assert "enable_memory_snapshot" not in kwargs
    assert "experimental_options" not in kwargs


class _FakeVllm:
    def __init__(self) -> None:
        self.calls: list[Any] = []

    async def collective_rpc(self, method: str) -> None:
        self.calls.append(("rpc", method))

    async def sleep(self, level: int = 1) -> None:
        self.calls.append(("sleep", level))

    async def wake_up(self, tags: list[str] | None = None) -> None:
        self.calls.append(("wake_up", tags))

    async def generate(self, prompt, sampling, request_id, **_kwargs):
        self.calls.append(("generate", sampling.max_tokens))
        yield types.SimpleNamespace(finished=True)

    async def abort(self, request_id: str) -> None:
        self.calls.append(("abort", request_id))


def _snapshot_engine(modal_app_module, monkeypatch, tmp_path):
    monkeypatch.setattr("flash.serving.src.store.settings.ADAPTER_CACHE_DIR", tmp_path / "adapters")
    engine = object.__new__(modal_app_module._LoraEngineImpl)
    engine.base_model = "Qwen/Qwen3.5-9B-Base"
    fake = _FakeVllm()
    boots: list[bool] = []

    async def boot(self, *, sleep_mode: bool = False) -> None:
        boots.append(sleep_mode)
        self.engine = fake
        self.tokenizer = types.SimpleNamespace(eos_token_id=7)

    monkeypatch.setattr(modal_app_module._LoraEngineImpl, "_boot_engine", boot)
    return engine, fake, boots


def test_snapshot_boot_sleeps_and_restore_rebuilds_replica_state(
    modal_app_module, monkeypatch, tmp_path
) -> None:
    engine, fake, boots = _snapshot_engine(modal_app_module, monkeypatch, tmp_path)
    closed: list[bool] = []
    monkeypatch.setattr(
        "flash.serving.src.engine.lora_engine._close_pooled_http_sessions",
        lambda: closed.append(True),
    )

    async def scenario() -> None:
        await engine._load_for_snapshot()
        assert boots == [True]
        assert fake.calls == [("rpc", "flash_hybrid_kv_wake"), ("sleep", 1)]
        # The liveness monitor must not run inside the snapshot: it starts after wake.
        assert getattr(engine, "_liveness_task", None) is None

        snapshotted_id = engine._replica_id
        snapshotted_registry = engine.registry
        snapshotted_guard = engine._adapter_locks_guard
        # simulate state that must never cross a restore
        engine._lora_entries[("org", "run/final")] = object()
        engine._adapter_locks[("org", "run/final")] = asyncio.Lock()
        engine._prompt_token_cache[("ns", "p")] = (1, 2)
        monkeypatch.setenv("HF_TOKEN", "token-present-only-at-restore")

        await engine._restore_from_snapshot()
        try:
            assert closed == [True]
            assert fake.calls[2:] == [("wake_up", None), ("generate", 1)]
            assert engine._replica_id != snapshotted_id
            assert engine.registry is not snapshotted_registry
            assert engine._adapter_locks_guard is not snapshotted_guard
            assert engine._lora_entries == {}
            assert engine._adapter_locks == {}
            assert len(engine._prompt_token_cache) == 0
            assert engine.settings.hf_api_key == "token-present-only-at-restore"
            assert engine._replica_first_request_pending is True
            assert engine._replica_boot_duration_seconds >= 0
            assert not engine._liveness_task.done()
            # Restored replicas are on probation until they serve (restore_guard).
            assert not engine._restore_guard_task.done()
            assert engine._replica_inputs_seen == 0
            engine._note_input()
            assert engine._replica_inputs_seen == 1
        finally:
            engine.engine = None  # the fake vLLM has no shutdown(); stop only the replica tasks
            await engine._shutdown()
            assert engine._liveness_task is None
            assert engine._restore_guard_task is None

    asyncio.run(scenario())


def test_restore_fails_closed_when_the_woken_engine_cannot_generate(
    modal_app_module, monkeypatch, tmp_path
) -> None:
    engine, fake, _ = _snapshot_engine(modal_app_module, monkeypatch, tmp_path)

    async def silent(prompt, sampling, request_id, **_kwargs):
        if False:
            yield None

    async def scenario() -> None:
        await engine._load_for_snapshot()
        fake.generate = silent
        with pytest.raises(RuntimeError, match="did not finish"):
            await engine._restore_from_snapshot()
        assert getattr(engine, "_liveness_task", None) is None
        assert fake.calls[-1][0] == "abort"

    asyncio.run(scenario())


def test_boot_engine_enables_vllm_sleep_mode_only_for_snapshots(
    modal_app_module, monkeypatch, tmp_path
) -> None:
    import transformers
    import vllm

    fake_tok = types.SimpleNamespace(pad_token="<pad>", eos_token="<eos>", eos_token_id=0)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: fake_tok)
    monkeypatch.setattr(
        transformers.AutoProcessor,
        "from_pretrained",
        lambda *a, **k: types.SimpleNamespace(tokenizer=fake_tok),
    )
    monkeypatch.setattr("flash.serving.src.store.settings.ADAPTER_CACHE_DIR", tmp_path / "adapters")
    captured: list[Any] = []

    def capture(engine_args, stat_loggers=None):
        captured.append(engine_args)
        return types.SimpleNamespace(engine_args=engine_args)

    monkeypatch.setattr(vllm.AsyncLLMEngine, "from_engine_args", staticmethod(capture))
    monkeypatch.setattr("flash.serving.src.engine.warmup.warmup", AsyncMock())
    monkeypatch.setattr("flash.serving.src.engine.warmup.warmup_images", AsyncMock())

    async def scenario(sleep_mode: bool) -> None:
        engine = object.__new__(modal_app_module._LoraEngineImpl)
        engine.base_model = "Qwen/Qwen3.5-9B-Base"
        engine._init_replica_state()
        await engine._boot_engine(sleep_mode=sleep_mode)

    asyncio.run(scenario(False))
    asyncio.run(scenario(True))
    assert [args.enable_sleep_mode for args in captured] == [False, True]
    assert [args.worker_extension_cls for args in captured] == [
        "",
        "flash.serving.src.engine.snapshot_worker.SnapshotWorkerExtension",
    ]


def test_hosted_snapshot_load_exports_engine_environment_before_boot(monkeypatch) -> None:
    from flash.serving.app.modal_engine import HostedModalEngine, _LoraEngineImpl

    for name in gpu_snapshot.SNAPSHOT_ENGINE_ENVIRONMENT:
        monkeypatch.delenv(name, raising=False)
    seen: dict[str, str | None] = {}

    async def load_for_snapshot(self) -> None:
        seen.update(
            {name: os.environ.get(name) for name in gpu_snapshot.SNAPSHOT_ENGINE_ENVIRONMENT}
        )

    monkeypatch.setattr(_LoraEngineImpl, "_load_for_snapshot", load_for_snapshot)
    prepared: list[bool] = []
    made: list[str] = []
    monkeypatch.setattr(HostedModalEngine, "_prepare_hardware", lambda self: prepared.append(True))
    monkeypatch.setattr(
        "flash.serving.app.modal_engine.os.makedirs", lambda path, exist_ok: made.append(path)
    )
    asyncio.run(HostedModalEngine()._load_for_snapshot())
    assert prepared == [True]
    assert seen == gpu_snapshot.SNAPSHOT_ENGINE_ENVIRONMENT
    # vLLM binds IPC sockets in the RPC directory without creating it.
    assert made == [gpu_snapshot.SNAPSHOT_ENGINE_ENVIRONMENT["VLLM_RPC_BASE_PATH"]]


def test_h100_is_a_selectable_modal_card() -> None:
    from flash.serving.app.modal_engine import selected_gpu

    assert selected_gpu(["H100"], "NVIDIA H100 80GB HBM3", 80 * 2**30, 1) == "H100"
    with pytest.raises(RuntimeError):
        selected_gpu(["H100"], "NVIDIA H200", 141 * 2**30, 1)


def test_restore_closes_the_huggingface_session(monkeypatch) -> None:
    from flash.serving.src.engine import lora_engine

    closed: list[bool] = []
    hub_utils = types.ModuleType("huggingface_hub.utils")
    hub_utils.close_session = lambda: closed.append(True)
    monkeypatch.setitem(sys.modules, "huggingface_hub.utils", hub_utils)
    lora_engine._close_pooled_http_sessions()
    assert closed == [True]


class _Tensor:
    def __init__(self) -> None:
        self.zeroed = False

    def zero_(self) -> None:
        self.zeroed = True


def test_hybrid_kv_wake_zeroes_nested_gdn_state_and_keeps_the_runner_layout() -> None:
    from flash.serving.src.engine import snapshot_worker

    attention, conv, ssm = _Tensor(), _Tensor(), _Tensor()
    nested = [attention, [conv, ssm], None]
    seen: list[list[Any]] = []

    class Runner:
        kv_caches = nested

        def init_fp8_kv_scales(self) -> None:  # vLLM 0.23: one tensor per entry
            seen.append(list(self.kv_caches))
            for tensor in self.kv_caches:
                tensor.zero_()

    runner = Runner()
    worker = types.SimpleNamespace(model_runner=runner)
    snapshot_worker.SnapshotWorkerExtension.flash_hybrid_kv_wake(worker)
    runner.init_fp8_kv_scales()
    assert seen == [[attention, conv, ssm]]
    assert attention.zeroed
    assert conv.zeroed
    assert ssm.zeroed
    assert runner.kv_caches is nested


def test_worker_extension_methods_do_not_shadow_vllm_worker_methods() -> None:
    from flash.serving.src.engine import snapshot_worker

    names = [n for n in vars(snapshot_worker.SnapshotWorkerExtension) if not n.startswith("__")]
    assert names == [snapshot_worker.HYBRID_KV_WAKE_RPC]
    assert all(name.startswith("flash_") for name in names)


def test_catalog_engines_follow_the_snapshot_allowlist(modal_app_module) -> None:
    from flash.serving.src.engine.model_config import base_models

    for model in base_models():
        engine = modal_app_module.MODAL_FALLBACK_BY_MODEL[model]
        assert hasattr(engine, "restore") is gpu_snapshot.gpu_snapshot_enabled(model)
