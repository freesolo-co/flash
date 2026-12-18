"""Modal GPU memory snapshots: class wiring, restore state reset, the vLLM wake fix, probation."""

from __future__ import annotations

import asyncio
import os
import sys
import types
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from flash.serving.app.modal_engine import GPU_SNAPSHOT_BASE_MODELS, SNAPSHOT_ENGINE_ENVIRONMENT
from flash.serving.src.engine import snapshot
from flash.serving.src.engine.snapshot import (
    INPUT_DEADLINE_SECONDS,
    PROBATION_SECONDS,
    PROGRESS_DEADLINE_SECONDS,
    watch_restored_replica,
)


def _passthrough_decorator(*_a: Any, **_k: Any):
    return lambda obj: obj


@pytest.fixture(scope="module")
def modal_app_module(load_modal_app_under_stub):
    modal_stub = MagicMock(name="modal")
    for name in ("concurrent", "method", "enter", "exit"):
        getattr(modal_stub, name).side_effect = _passthrough_decorator
    modal_stub.parameter.return_value = None
    app_mock = MagicMock(name="app")
    app_mock.cls.side_effect = _passthrough_decorator
    app_mock.local_entrypoint.side_effect = _passthrough_decorator
    modal_stub.App.return_value = app_mock
    return load_modal_app_under_stub(modal_stub)


def test_only_allowlisted_engines_snapshot(modal_app_module) -> None:
    from flash.serving.app.inference_provider import modal_gpus_for
    from flash.serving.src.engine.model_config import base_models

    modal, app = modal_app_module.modal, modal_app_module.app
    modal.enter.reset_mock()
    app.cls.reset_mock()
    modal_app_module._build_engine(["L40S"], "SnapBuilt", 8, 8, snapshot=True)
    assert [c.kwargs for c in modal.enter.call_args_list] == [{"snap": True}, {"snap": False}]
    assert app.cls.call_args.kwargs["enable_memory_snapshot"] is True
    assert app.cls.call_args.kwargs["experimental_options"] == {"enable_gpu_snapshot": True}

    modal.enter.reset_mock()
    modal_app_module._build_engine(["L40S"], "PlainBuilt", 8, 8)
    assert [c.kwargs for c in modal.enter.call_args_list] == [{}]
    assert "enable_memory_snapshot" not in app.cls.call_args.kwargs

    assert set(base_models()) - GPU_SNAPSHOT_BASE_MODELS == {"Qwen/Qwen3.8-27B"}
    for model in base_models():
        engine = modal_app_module.MODAL_FALLBACK_BY_MODEL[model]
        assert hasattr(engine, "restore") is (model in GPU_SNAPSHOT_BASE_MODELS)
    for model in GPU_SNAPSHOT_BASE_MODELS:
        assert all(":" not in gpu for gpu in modal_gpus_for(model))  # single-GPU tiers only


class _FakeVllm:
    def __init__(self, engine_args: Any) -> None:
        self.engine_args = engine_args
        self.calls: list[Any] = []
        self.finishes = True

    async def collective_rpc(self, method: str) -> None:
        self.calls.append(("rpc", method))

    async def sleep(self, level: int = 1) -> None:
        self.calls.append(("sleep", level))

    async def wake_up(self, tags: list[str] | None = None) -> None:
        self.calls.append(("wake_up", tags))

    async def generate(self, prompt, sampling, request_id, **_kwargs):
        self.calls.append(("generate", sampling.max_tokens))
        if self.finishes:
            yield types.SimpleNamespace(finished=True)

    async def abort(self, request_id: str) -> None:
        self.calls.append(("abort", request_id))


@pytest.fixture
def booted(monkeypatch, tmp_path):
    import huggingface_hub.utils
    import transformers
    import vllm

    from flash.serving.src.engine.lora_engine import _LoraEngineImpl

    tok = types.SimpleNamespace(pad_token="<pad>", eos_token="<eos>", eos_token_id=7)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: tok)
    monkeypatch.setattr(
        transformers.AutoProcessor,
        "from_pretrained",
        lambda *a, **k: types.SimpleNamespace(tokenizer=tok),
    )
    monkeypatch.setattr("flash.serving.src.store.settings.ADAPTER_CACHE_DIR", tmp_path / "a")
    fakes: list[_FakeVllm] = []

    def from_engine_args(engine_args, stat_loggers=None):
        fakes.append(_FakeVllm(engine_args))
        return fakes[-1]

    monkeypatch.setattr(vllm.AsyncLLMEngine, "from_engine_args", staticmethod(from_engine_args))
    monkeypatch.setattr("flash.serving.src.engine.warmup.warmup", AsyncMock())
    monkeypatch.setattr("flash.serving.src.engine.warmup.warmup_images", AsyncMock())
    closed: list[bool] = []
    monkeypatch.setattr(huggingface_hub.utils, "close_session", lambda: closed.append(True))

    def make() -> Any:
        engine = object.__new__(_LoraEngineImpl)
        engine.base_model = "Qwen/Qwen3.5-9B-Base"
        return engine

    return make, fakes, closed


def test_snapshot_boot_sleeps_and_restore_rebuilds_replica_state(booted, monkeypatch) -> None:
    make, fakes, closed = booted

    async def scenario() -> None:
        plain = make()
        await plain._load()
        assert not fakes[0].engine_args.enable_sleep_mode
        assert fakes[0].calls == []
        plain.engine = None
        await plain._shutdown()

        engine = make()
        await engine._load(snapshot=True)
        fake = fakes[1]
        assert fake.engine_args.enable_sleep_mode
        assert fake.engine_args.worker_extension_cls == snapshot.WORKER_EXTENSION
        assert fake.calls == [("rpc", "flash_hybrid_kv_wake"), ("sleep", 1)]
        assert getattr(engine, "_liveness_task", None) is None  # never inside the snapshot

        snapshotted = (engine._replica_id, engine.registry, engine._adapter_locks_guard)
        engine._lora_entries[("org", "run/final")] = object()
        engine._adapter_locks[("org", "run/final")] = asyncio.Lock()
        engine._prompt_token_cache[("ns", "p")] = (1, 2)
        monkeypatch.setenv("HF_TOKEN", "token-present-only-at-restore")

        await engine._restore_from_snapshot()
        try:
            assert closed == [True]
            assert fake.calls[2:] == [("wake_up", None), ("generate", 1)]
            assert engine._replica_id != snapshotted[0]
            assert engine.registry is not snapshotted[1]
            assert engine._adapter_locks_guard is not snapshotted[2]
            assert engine._lora_entries == {}
            assert engine._adapter_locks == {}
            assert len(engine._prompt_token_cache) == 0
            assert engine.settings.hf_api_key == "token-present-only-at-restore"
            assert engine._replica_first_request_pending is True
            assert engine._replica_boot_duration_seconds >= 0
            assert not engine._liveness_task.done()
            assert not engine._restore_guard_task.done()
            engine._note_input()
            assert engine._replica_inputs_seen == 1
        finally:
            engine.engine = None  # the fake has no shutdown(); stop only the replica tasks
            await engine._shutdown()
            assert engine._liveness_task is None
            assert engine._restore_guard_task is None

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("snapshot_task", "environ", "expected"),
    [
        # Modal rewrites MODAL_TASK_ID from the restore state: only a restore changes it.
        (
            "ta-builder",
            {"MODAL_TASK_ID": "ta-restored", "MODAL_ENABLE_SNAP_RESTORE": "1"},
            "restored",
        ),
        ("ta-builder", {"MODAL_TASK_ID": "ta-builder", "MODAL_ENABLE_SNAP_RESTORE": "1"}, "built"),
        # The worker took no snapshot, so Modal ran both hooks back to back.
        ("ta-builder", {"MODAL_TASK_ID": "ta-builder"}, "unsnapshotted"),
        # Without a task identity a restore cannot be proven; never claim one.
        (None, {"MODAL_TASK_ID": "ta-restored", "MODAL_ENABLE_SNAP_RESTORE": "1"}, "built"),
        ("ta-builder", {"MODAL_ENABLE_SNAP_RESTORE": "1"}, "built"),
    ],
)
def test_snapshot_boot_kind_tells_a_restore_from_a_build(snapshot_task, environ, expected) -> None:
    assert snapshot.snapshot_boot_kind(snapshot_task, environ) == expected


@pytest.mark.parametrize(
    ("restore_task", "enabled", "kind", "line"),
    [
        ("ta-restored", "1", "restored", "restored from memory snapshot in "),
        ("ta-builder", "1", "built", "built a memory snapshot in "),
        ("ta-builder", None, "unsnapshotted", "booted without a memory snapshot in "),
    ],
)
def test_snapshot_wake_logs_built_or_restored(
    booted, monkeypatch, capsys, restore_task, enabled, kind, line
) -> None:
    make, _fakes, _ = booted
    monkeypatch.setattr("flash.serving.src.engine.lora_engine.boot_elapsed_seconds", lambda: 97.0)

    async def scenario() -> None:
        engine = make()
        monkeypatch.setenv("MODAL_TASK_ID", "ta-builder")
        if enabled is None:
            monkeypatch.delenv("MODAL_ENABLE_SNAP_RESTORE", raising=False)
        else:
            monkeypatch.setenv("MODAL_ENABLE_SNAP_RESTORE", enabled)
        await engine._load(snapshot=True)
        monkeypatch.setenv("MODAL_TASK_ID", restore_task)
        await engine._restore_from_snapshot()
        try:
            assert engine._replica_boot_kind == kind
            if kind == "restored":
                assert engine._replica_boot_duration_seconds < 97.0
            else:
                # A build paid the full boot, so its telemetry reports that, not the wake.
                assert engine._replica_boot_duration_seconds == 97.0
        finally:
            engine.engine = None
            await engine._shutdown()

    asyncio.run(scenario())
    lines = [text for text in capsys.readouterr().out.splitlines() if "memory snapshot" in text]
    assert len(lines) == 1
    assert lines[0].startswith(f"serving: Qwen/Qwen3.5-9B-Base {line}")
    assert ("restored" in lines[0]) is (kind == "restored")
    assert "woke from" not in lines[0]
    if kind != "restored":
        assert "in 97.0s (woke in " in lines[0]


def test_restore_fails_closed_when_the_woken_engine_cannot_generate(booted) -> None:
    make, fakes, _ = booted

    async def scenario() -> None:
        engine = make()
        await engine._load(snapshot=True)
        fakes[0].finishes = False
        with pytest.raises(RuntimeError, match="did not finish"):
            await engine._restore_from_snapshot()
        assert getattr(engine, "_liveness_task", None) is None
        assert fakes[0].calls[-1][0] == "abort"

    asyncio.run(scenario())


def test_hosted_snapshot_load_exports_engine_environment(monkeypatch) -> None:
    from flash.serving.app.modal_engine import HostedModalEngine, _LoraEngineImpl

    for name in SNAPSHOT_ENGINE_ENVIRONMENT:
        monkeypatch.delenv(name, raising=False)
    cuda = types.SimpleNamespace(
        get_device_name=lambda _: "NVIDIA L40S",
        get_device_properties=lambda _: types.SimpleNamespace(total_memory=48 << 30),
        device_count=lambda: 1,
    )
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))
    made: list[str] = []
    monkeypatch.setattr(
        "flash.serving.app.modal_engine.os.makedirs", lambda path, exist_ok: made.append(path)
    )
    seen: list[Any] = []

    async def load(self, *, snapshot=False) -> None:
        seen.append(
            (snapshot, {name: os.environ.get(name) for name in SNAPSHOT_ENGINE_ENVIRONMENT})
        )

    monkeypatch.setattr(_LoraEngineImpl, "_load", load)
    engine = HostedModalEngine()
    engine.base_model, engine.pinned_gpu = "Qwen/Qwen3.5-9B-Base", ["L40S"]
    asyncio.run(engine._load(snapshot=True))
    assert seen == [(True, SNAPSHOT_ENGINE_ENVIRONMENT)]
    assert made == [SNAPSHOT_ENGINE_ENVIRONMENT["VLLM_RPC_BASE_PATH"]]
    # fastsafetensors ran out of memory under sleep mode's allocator; a snapshot boot loads
    # with vLLM's default loader instead.
    assert engine.engine_overrides["load_format"] == "auto"


class _Tensor:
    zeroed = False

    def zero_(self) -> None:
        self.zeroed = True


def test_hybrid_kv_wake_zeroes_nested_gdn_state_and_keeps_the_runner_layout() -> None:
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
    snapshot.SnapshotWorkerExtension.flash_hybrid_kv_wake(
        types.SimpleNamespace(model_runner=runner)
    )
    runner.init_fp8_kv_scales()
    assert seen == [[attention, conv, ssm]]
    assert attention.zeroed
    assert conv.zeroed
    assert ssm.zeroed
    assert runner.kv_caches is nested
    # Mixed into vLLM's worker: no name may shadow a worker method.
    assert [n for n in vars(snapshot.SnapshotWorkerExtension) if not n.startswith("__")] == [
        "flash_hybrid_kv_wake"
    ]


def _watch(monkeypatch, on_tick=None, probe_ok=True, **state):
    replica = types.SimpleNamespace(
        base_model="Qwen/Qwen3.5-9B-Base",
        _replica_inputs_seen=0,
        _replica_generations_finished=0,
        _replica_in_flight_requests=0,
        engine_stats=types.SimpleNamespace(steps=0),
        probes=0,
        now=0.0,
    )
    replica.__dict__.update(state)

    async def prove() -> None:
        replica.probes += 1
        if not probe_ok:
            await asyncio.sleep(3600)
        replica.engine_stats.steps += 1

    async def sleep(seconds: float) -> None:
        replica.now += seconds
        if on_tick is not None:
            on_tick(replica)

    removed: list[str] = []
    replica._prove_generation = prove
    monkeypatch.setattr(snapshot, "PROBE_TIMEOUT_SECONDS", 0.01)
    monkeypatch.setattr(snapshot, "_remove_container", lambda _e, reason: removed.append(reason))
    result = asyncio.run(watch_restored_replica(replica, clock=lambda: replica.now, sleep=sleep))
    return result, replica, removed


def _finish_after(seconds: float, step: bool = False):
    def tick(replica) -> None:
        if step:
            replica.engine_stats.steps += 1
        if replica.now >= seconds:
            replica._replica_inputs_seen = 1
            replica._replica_generations_finished = 1

    return tick


def test_probation_passes_or_expires_without_removal(monkeypatch) -> None:
    result, replica, removed = _watch(monkeypatch, _finish_after(30))
    assert (result, removed) == ("passed", [])
    assert replica.now < INPUT_DEADLINE_SECONDS
    # Non-generation inputs (health, register) keep the replica until probation ends.
    result, replica, removed = _watch(monkeypatch, _replica_inputs_seen=1)
    assert (result, removed) == ("expired", [])
    assert replica.now >= PROBATION_SECONDS
    # A stall with a responsive engine (adapter download) keeps waiting.
    busy = {"_replica_inputs_seen": 1, "_replica_in_flight_requests": 1}
    result, replica, removed = _watch(
        monkeypatch, _finish_after(3 * PROGRESS_DEADLINE_SECONDS), **busy
    )
    assert (result, removed) == ("passed", [])
    assert replica.probes >= 1
    # A stepping engine is never probed.
    tick = _finish_after(4 * PROGRESS_DEADLINE_SECONDS, step=True)
    result, replica, removed = _watch(monkeypatch, tick, **busy)
    assert (result, removed, replica.probes) == ("passed", [], 0)


def test_probation_removes_idle_or_wedged_replicas(monkeypatch) -> None:
    result, replica, removed = _watch(monkeypatch)
    assert (result, removed) == ("removed", ["no input arrived within 120s"])
    assert replica.now == INPUT_DEADLINE_SECONDS
    busy = {"_replica_inputs_seen": 1, "_replica_in_flight_requests": 1}
    result, replica, removed = _watch(monkeypatch, probe_ok=False, **busy)
    assert (result, removed, replica.probes) == ("removed", ["no engine progress for 90s"], 1)


def test_remove_container_stops_inputs_then_exits(monkeypatch) -> None:
    calls: list[Any] = []
    experimental = types.SimpleNamespace(stop_fetching_inputs=lambda: calls.append("stop"))
    monkeypatch.setitem(sys.modules, "modal.experimental", experimental)
    monkeypatch.setattr(snapshot.os, "_exit", lambda code: calls.append(("exit", code)))
    snapshot._remove_container(types.SimpleNamespace(base_model="m"), "why")
    assert calls == ["stop", ("exit", 1)]


def test_only_completed_generations_pass_probation(monkeypatch) -> None:
    """A failed or cancelled request releases capacity but never ends restore probation."""
    from flash.serving.src.engine import generation
    from flash.serving.src.engine.lora_engine import _LoraEngineImpl

    engine = _LoraEngineImpl.__new__(_LoraEngineImpl)
    engine._replica_in_flight_requests = 0
    engine._replica_generations_finished = 0
    monkeypatch.setattr(_LoraEngineImpl, "_admit_generation", lambda self: {})

    async def failing(*_a: Any, **_k: Any) -> dict[str, Any]:
        raise ValueError("bad request")

    async def failing_stream(*_a: Any, **_k: Any):
        yield {"type": "ready"}
        raise RuntimeError("adapter load failed")

    async def done(*_a: Any, **_k: Any) -> dict[str, Any]:
        return {"ok": True}

    async def done_stream(*_a: Any, **_k: Any):
        yield {"type": "final"}

    async def drain() -> None:
        # Like stream_channel: stop at the final event and close the generator.
        stream = engine._stream_generate({})
        async for event in stream:
            if event["type"] == "final":
                break
        await stream.aclose()

    monkeypatch.setattr(generation, "generate", failing)
    monkeypatch.setattr(generation, "stream_generate", failing_stream)
    with pytest.raises(ValueError, match="bad request"):
        asyncio.run(engine._generate({}))
    with pytest.raises(RuntimeError, match="adapter load failed"):
        asyncio.run(drain())
    assert engine._replica_generations_finished == 0
    monkeypatch.setattr(generation, "generate", done)
    monkeypatch.setattr(generation, "stream_generate", done_stream)
    assert asyncio.run(engine._generate({})) == {"ok": True}
    asyncio.run(drain())
    assert engine._replica_generations_finished == 2
    assert engine._replica_in_flight_requests == 0
