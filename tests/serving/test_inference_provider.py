"""Every Qwen model prefers Lambda without a provider mode setting."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from flash.serving.app import inference_provider as policy
from flash.serving.app.provider_selection import ProviderSelection
from flash.serving.src.engine.model_config import base_models


@pytest.fixture
def anyio_backend():
    return "asyncio"


def passthrough(*args, **kwargs):
    return lambda cls: cls


def test_registered_pools_and_combined_limit(monkeypatch, load_modal_app_under_stub):
    for model in base_models():
        monkeypatch.setitem(policy.MODEL_POLICIES, model, policy.ModelPolicy())
    modal = MagicMock()
    for name in ("concurrent", "method", "enter", "exit", "asgi_app"):
        getattr(modal, name).side_effect = passthrough
    modal.parameter.return_value = None
    app = modal.App.return_value
    for name in ("cls", "function", "local_entrypoint"):
        getattr(app, name).side_effect = passthrough
    mod = load_modal_app_under_stub(modal)
    # Modal hosts only GPU engines (no CPU proxies or router functions).
    assert all("gpu" in call.kwargs for call in app.cls.call_args_list)
    assert len(app.cls.call_args_list) == len(base_models())
    assert app.function.call_count == 0
    # Modal rejects non-preemptible GPU workloads.
    assert all(not call.kwargs.get("nonpreemptible", False) for call in app.cls.call_args_list)
    assert sum(call.kwargs["max_containers"] for call in app.cls.call_args_list) == 2 * len(
        base_models()
    )
    assert set(mod.MODAL_FALLBACK_BY_MODEL) == set(base_models())


@pytest.mark.anyio
async def test_selects_by_capacity_and_caches_concurrent_lookups():
    now = 100
    capacity = AsyncMock(return_value="lambda")
    selection = ProviderSelection(capacity, clock=lambda: now)
    assert await asyncio.gather(*(selection.choose("model") for _ in range(10))) == ["lambda"] * 10
    capacity.assert_awaited_once_with("model")
    capacity.return_value = "modal"
    assert await selection.choose("model") == "lambda"
    now += 2
    # A stale choice is served at once while the refresh runs in the background.
    assert await selection.choose("model") == "lambda"
    await asyncio.sleep(0)
    assert await selection.choose("model") == "modal"
    assert capacity.await_count == 2


@pytest.mark.anyio
async def test_stale_choice_never_waits_and_invalidate_triggers_refresh():
    now = 100
    release = asyncio.Event()
    capacity = AsyncMock(return_value="lambda")
    selection = ProviderSelection(capacity, clock=lambda: now)
    assert await selection.choose("model") == "lambda"

    async def slow(model):
        await release.wait()
        return "modal"

    capacity.side_effect = slow
    selection.invalidate("model")  # e.g. the chosen provider just failed
    loop = asyncio.get_running_loop()
    started = loop.time()
    assert await asyncio.gather(*(selection.choose("model") for _ in range(20))) == ["lambda"] * 20
    assert loop.time() - started < 0.05
    assert capacity.await_count == 2
    release.set()
    await asyncio.sleep(0.01)
    assert await selection.choose("model") == "modal"
    selection.invalidate("unknown")  # no choice yet: nothing to expire


@pytest.mark.anyio
@pytest.mark.parametrize("failure", [RuntimeError("provider unavailable"), "gpu"])
async def test_failed_first_decision_routes_to_modal_fallback(failure, caplog):
    capacity = AsyncMock(side_effect=failure) if isinstance(failure, Exception) else None
    capacity = capacity or AsyncMock(return_value=failure)  # An invalid choice is a failure too.
    now = 100
    selection = ProviderSelection(capacity, clock=lambda: now)
    assert await asyncio.gather(*(selection.choose("model") for _ in range(5))) == ["modal"] * 5
    capacity.assert_awaited_once_with("model")
    # A failure retries after the freshness window, not on every request.
    assert await selection.choose("model") == "modal"
    capacity.assert_awaited_once()
    assert len(caplog.records) == 1


@pytest.mark.anyio
async def test_slow_decision_keeps_last_choice_without_queueing_requests(caplog):
    now = 100
    release = asyncio.Event()
    capacity = AsyncMock(return_value="lambda")
    selection = ProviderSelection(capacity, clock=lambda: now, timeout=0.5, revalidate=0.05)
    assert await selection.choose("model") == "lambda"

    async def slow(model):
        await release.wait()  # The serialized controller is busy booting a VM.
        return "modal"

    capacity.side_effect = slow
    now += 2
    loop = asyncio.get_running_loop()
    started = loop.time()
    # Requests during the slow refresh wait at most the revalidation window, together.
    choices = await asyncio.gather(*(selection.choose("model") for _ in range(50)))
    assert choices == ["lambda"] * 50
    assert loop.time() - started < 0.2
    assert capacity.await_count == 2  # One single-flight refresh, not one per request.
    started = loop.time()
    assert await asyncio.gather(*(selection.choose("model") for _ in range(50))) == ["lambda"] * 50
    assert loop.time() - started < 0.01  # Past the window: the stale choice at once.
    await asyncio.sleep(0.6)  # The refresh times out: no exception, last choice kept.
    assert await selection.choose("model") == "lambda"
    assert "TimeoutError" in caplog.text
    now += 2
    capacity.side_effect = None
    capacity.return_value = "modal"
    assert await selection.choose("model") == "modal"  # A fast refresh is used at once.
    assert capacity.await_count == 3


@pytest.mark.anyio
async def test_slow_first_decision_times_out_to_default(caplog):
    async def hung(model):
        await asyncio.sleep(10)

    now = 100
    selection = ProviderSelection(hung, clock=lambda: now, timeout=0.05)
    assert await asyncio.gather(*(selection.choose(m) for m in ("a", "a", "b"))) == ["modal"] * 3
    now += 30  # Still within a minute: repeated failures are not logged again.
    for model in ("a", "b"):
        assert await selection.choose(model) == "modal"
    await asyncio.sleep(0.1)
    assert len(caplog.records) == 2
    now += 31
    assert await selection.choose("a") == "modal"
    await asyncio.sleep(0.1)
    assert len(caplog.records) == 3


@pytest.mark.parametrize("removed_mode", ["modal", "lambda", "all"])
def test_provider_setting_is_removed(removed_mode):
    with pytest.raises(TypeError):
        policy.ModelPolicy(provider=removed_mode)
    with pytest.raises(TypeError):
        policy.ModelPolicy(removed_mode)
    assert not hasattr(policy.ModelPolicy(), "provider")


def test_deepseek_is_not_reinterpreted_as_a_qwen_worker():
    with pytest.raises(ValueError, match="only defined for hosted Qwen"):
        policy.modal_gpus_for("deepseek-ai/DeepSeek-V4.1-Flash-1017")


@pytest.mark.anyio
async def test_unregister_clears_both_active_pools_without_waking_idle_gpu():
    from flash.serving.app.provider_selection import unregister_active

    engines = [
        SimpleNamespace(
            health=SimpleNamespace(
                get_current_stats=SimpleNamespace(
                    aio=AsyncMock(
                        return_value=SimpleNamespace(
                            num_total_runners=runners, num_running_inputs=0, backlog=0
                        )
                    )
                )
            ),
            unregister=SimpleNamespace(remote=SimpleNamespace(aio=AsyncMock())),
        )
        for runners in (1, 1, 0)
    ]
    await unregister_active(engines, "org", "adapter", "generation")
    for engine in engines[:2]:
        engine.unregister.remote.aio.assert_awaited_once_with("org", "adapter", "generation")
    engines[2].unregister.remote.aio.assert_not_awaited()


@pytest.mark.parametrize(
    ("model", "options"),
    [
        ("Qwen/Qwen3.5-0.8B", ["A10G", "A100-80GB"]),
        ("Qwen/Qwen3.5-4B", ["A10G", "L40S", "A100-80GB"]),
        ("Qwen/Qwen3.5-9B", ["L40S", "A100-80GB"]),
        ("Qwen/Qwen3.5-9B-Base", ["L40S", "A100-80GB"]),
        ("Qwen/Qwen3.8-27B", ["A100-80GB"]),
        ("Qwen/Qwen3.6-35B-A3B", ["H200"]),
    ],
)
def test_modal_fallbacks_and_hardware_profiles(model, options):
    from flash.serving.lambda_cloud.profiles import engine_profile

    assert policy.modal_gpus_for(model) == options
    for gpu in options:
        profile = engine_profile(model, "A10" if gpu == "A10G" else gpu)
        assert profile["max_model_len"] == 262144
    if "9B" in model:
        assert engine_profile(model, "A100-80GB")["quantization"] == "fp8_per_tensor"
        assert engine_profile(model, "L40S")["serve_model_id"] != model


def test_modal_gpu_selection_uses_actual_device_and_rejects_wrong_shapes():
    from flash.serving.app.modal_engine import selected_gpu

    options = ["A10G", "L40S", "A100-80GB"]
    assert selected_gpu(options, "NVIDIA L40S", 48 * 2**30, 1) == "L40S"
    assert selected_gpu(options, "NVIDIA A100-SXM4-80GB", 80 * 2**30, 1) == "A100-80GB"
    assert selected_gpu(options, "NVIDIA A10", 24 * 2**30, 1) == "A10G"
    # Modal's A10G pool also hands out cards named "NVIDIA A10G" (22.1 GiB usable); rejecting them
    # crash-looped 0.8B/4B container starts on 2026-12-07..12 (9 failed starts before one request).
    assert selected_gpu(options, "NVIDIA A10G", 23_028 * 2**20, 1) == "A10G"
    for name, gib, count in [
        ("NVIDIA L40", 48, 1),
        ("NVIDIA A100", 40, 1),
        ("NVIDIA L40S", 48, 2),
        ("NVIDIA A100-SXM4-40GB", 40, 1),
        ("NVIDIA A10G", 16, 1),
        ("NVIDIA A10GX", 24, 1),
    ]:
        with pytest.raises(RuntimeError, match="unapproved GPU"):
            selected_gpu(options, name, gib * 2**30, count)


@pytest.mark.anyio
async def test_modal_load_selects_actual_profile_and_isolates_compiled_cache(monkeypatch):
    import os
    import sys

    from flash.serving.app.modal_engine import HostedModalEngine, _LoraEngineImpl

    monkeypatch.setenv("VLLM_CACHE_ROOT", "/cache/vllm")
    monkeypatch.setenv("TRITON_CACHE_DIR", "/cache/triton")
    torch = SimpleNamespace(
        cuda=SimpleNamespace(
            get_device_name=lambda _: "NVIDIA L40S",
            get_device_properties=lambda _: SimpleNamespace(total_memory=48 * 2**30),
            device_count=lambda: 1,
        )
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    load = AsyncMock()
    monkeypatch.setattr(_LoraEngineImpl, "_load", load)
    engine = HostedModalEngine()
    engine.base_model = "Qwen/Qwen3.5-9B"
    engine.pinned_gpu = policy.modal_gpus_for(engine.base_model)
    await engine._load()
    assert engine.pinned_gpu == "L40S"
    assert engine.engine_overrides["serve_model_id"] == "Freesolo-Co/Qwen3.5-9B-FP8"
    assert os.environ["VLLM_CACHE_ROOT"] == "/cache/vllm/L40S"
    # Triton JIT binaries + autotune winners persist on the volume, split per card like vLLM's.
    assert os.environ["TRITON_CACHE_DIR"] == "/cache/triton/L40S"
    load.assert_awaited_once()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_capacity": -1},
        {"min_capacity": 3, "max_capacity": 2},
        {"min_capacity": True},
        {"max_capacity": 0},
        {"max_capacity": None},
        {"max_capacity": 1.5},
        {"dev_max_capacity": 0},
        {"lambda_gpus": ("T4",)},
        {"modal_idle_seconds": 1},
        {"modal_idle_seconds": 60.0},
        {"modal_warm_floor": -1},
        {"modal_warm_floor": 3, "max_capacity": 2},
        {"deploy_warm_seconds": -5},
        {"deploy_warm_seconds": True},
    ],
)
def test_invalid_capacity_fails_before_deployment(kwargs):
    with pytest.raises(ValueError, match=r"capacity|lambda_gpus"):
        policy.ModelPolicy(**kwargs)


def test_modal_cold_start_knobs_default_to_the_shipped_scale_to_zero_behaviour():
    for model, config in policy.MODEL_POLICIES.items():
        assert (config.modal_idle_seconds, config.modal_warm_floor) == (60, 0), model
        assert config.deploy_warm_seconds == 0, model
        assert policy.modal_floor(model, "main", deploy_warm_until=None, now=0) == 0


def test_modal_floor_combines_warm_floor_and_deploy_window_in_main_only(monkeypatch):
    model = "Qwen/Qwen3.5-0.8B"
    monkeypatch.setitem(
        policy.MODEL_POLICIES, model, policy.ModelPolicy(max_capacity=4, deploy_warm_seconds=600)
    )
    assert policy.modal_floor(model, "main", deploy_warm_until=1600, now=1000) == 1
    assert policy.modal_floor(model, "main", deploy_warm_until=1600, now=1600) == 0
    assert policy.modal_floor(model, "dev", deploy_warm_until=1600, now=1000) == 0
    monkeypatch.setitem(
        policy.MODEL_POLICIES, model, policy.ModelPolicy(max_capacity=4, modal_warm_floor=2)
    )
    assert policy.modal_floor(model, "main", deploy_warm_until=1600, now=1000) == 2
    assert policy.modal_floor(model, "main") == 2
    assert policy.modal_floor(model, "dev") == 0
    with pytest.raises(ValueError, match="main or dev"):
        policy.modal_floor(model, "staging")


def test_shipping_policy_covers_catalog_and_requested_placement():
    from flash.serving.deepinfer.contract.config import MODEL_ID
    from flash.serving.lambda_cloud.config import placements

    assert set(policy.MODEL_POLICIES) == set(base_models()) | {MODEL_ID}
    assert set(policy.lambda_models()) == set(base_models())
    selected = {
        "Qwen/Qwen3.5-0.8B": ("H100",),
        "Qwen/Qwen3.5-9B-Base": ("H100",),
    }
    for model, config in policy.MODEL_POLICIES.items():
        # every model scales to zero when idle: no GPU floor in main or dev
        assert config.min_capacity == 0
        assert policy.minimum_for(model, "main") == 0
        if model in selected:
            assert policy.capacity_for(model, "lambda") == (0, 4)
            assert placements(model) == selected[model]
    with pytest.raises(ValueError, match="No serving"):
        policy.policy_for("typo")


def test_mixed_model_decorators_use_independent_capacity(monkeypatch, load_modal_app_under_stub):
    monkeypatch.setitem(
        policy.MODEL_POLICIES, "Qwen/Qwen3.5-4B", policy.ModelPolicy(min_capacity=2, max_capacity=5)
    )
    monkeypatch.setitem(
        policy.MODEL_POLICIES, "Qwen/Qwen3.5-9B", policy.ModelPolicy(min_capacity=4, max_capacity=7)
    )
    modal = MagicMock()
    for name in ("concurrent", "method", "enter", "exit", "asgi_app"):
        getattr(modal, name).side_effect = passthrough
    modal.parameter.return_value = None
    app = modal.App.return_value
    for name in ("cls", "function", "local_entrypoint"):
        getattr(app, name).side_effect = passthrough
    mod = load_modal_app_under_stub(modal)
    # 0.8B, 0.8B Base, 4B, 9B, 9B Base, 27B, 35B (the stub environment is not main).
    expected = [(0, 4), (0, 4), (0, 5), (0, 7), (0, 4), (0, 4), (0, 4)]
    assert [
        (c.kwargs["min_containers"], c.kwargs["max_containers"]) for c in app.cls.call_args_list
    ] == expected
    assert set(mod.MODAL_FALLBACK_BY_MODEL) == set(base_models())
