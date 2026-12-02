"""Import-time deployment identity checks for the hosted Modal serving app."""

from __future__ import annotations

import asyncio
import importlib
import sys
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

pytestmark = pytest.mark.usefixtures("reserved_serving_on")

_DEPLOYMENT_ENV_VARS = (
    "SERVING_DEPLOYMENT_MODE",
    "SERVING_CUSTOM_DOMAIN",
    "MODAL_IS_REMOTE",
    "LAMBDA_API_KEY",
    "FREESOLO_INTERNAL_KEY",
    "HF_TOKEN",
    "FLASH_ARTIFACT_BLOB_SAS_URL",
    "FLASH_ARTIFACT_BLOB_ACCOUNT_URL",
    "FLASH_ARTIFACT_BLOB_CONTAINER",
    "AZURE_TENANT_ID",
    "AZURE_CLIENT_ID",
    "AZURE_CLIENT_SECRET",
    "PLATFORM_BACKEND_URL",
    "SUPABASE_PROJECT_REF",
    "SUPABASE_PROJECT_REF_DEV",
    "SUPABASE_SERVICE_ROLE_KEY",
    "SUPABASE_URL",
)
_DEVELOPMENT_WIRING = {
    "FREESOLO_INTERNAL_KEY": "dev-internal-key",
    "HF_TOKEN": "dev-hf-key",
    "FLASH_ARTIFACT_BLOB_SAS_URL": "https://test.blob.core.windows.net/artifacts-dev?sig=test",
    "PLATFORM_BACKEND_URL": "https://api-dev.freesolo.co",
    "SERVING_CUSTOM_DOMAIN": "serve-dev.freesolo.co",
    "SERVING_DEPLOYMENT_MODE": "development",
    "SUPABASE_PROJECT_REF": "production-project-ref",
    "SUPABASE_PROJECT_REF_DEV": "dev-project-ref",
    "SUPABASE_SERVICE_ROLE_KEY": "dev-service-key",
    "SUPABASE_URL": "https://dev-project-ref.supabase.co",
}


def _passthrough_decorator(*_args: Any, **_kwargs: Any):
    def decorator(obj: Any) -> Any:
        return obj

    return decorator


@pytest.fixture(autouse=True)
def _restore_modal_app_module():
    missing = object()
    previous = sys.modules.get("flash.serving.app.modal_app", missing)
    sys.modules.pop("flash.serving.app.modal_app", None)
    try:
        yield
    finally:
        sys.modules.pop("flash.serving.app.modal_app", None)
        if previous is not missing:
            sys.modules["flash.serving.app.modal_app"] = previous


def _import_modal_app(monkeypatch: pytest.MonkeyPatch, *, is_local: bool, environment: str):
    modal_stub = MagicMock(name="modal")
    modal_stub.is_local.return_value = is_local
    modal_stub.config.config.get.return_value = environment
    modal_stub.concurrent.side_effect = _passthrough_decorator
    modal_stub.method.side_effect = _passthrough_decorator
    modal_stub.enter.side_effect = _passthrough_decorator
    modal_stub.exit.side_effect = _passthrough_decorator
    modal_stub.asgi_app.side_effect = _passthrough_decorator
    modal_stub.parameter.return_value = None
    app_mock = MagicMock(name="app")
    app_mock.cls.side_effect = _passthrough_decorator
    app_mock.function.side_effect = _passthrough_decorator
    app_mock.local_entrypoint.side_effect = _passthrough_decorator
    modal_stub.App.return_value = app_mock
    modal_stub.Period.return_value = MagicMock()

    monkeypatch.setitem(sys.modules, "modal", modal_stub)
    monkeypatch.delitem(sys.modules, "flash.serving.app.modal_app", raising=False)
    return importlib.import_module("flash.serving.app.modal_app")


def _clear_deployment_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _DEPLOYMENT_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize(
    ("is_local", "modal_is_remote"),
    [(False, "1"), (True, "1")],
    ids=["remote-main", "remote-child"],
)
def test_remote_process_imports_with_only_hf_token_in_dev(
    monkeypatch, is_local: bool, modal_is_remote: str
) -> None:
    _clear_deployment_environment(monkeypatch)
    monkeypatch.setenv("HF_TOKEN", "fake")
    monkeypatch.setenv("MODAL_IS_REMOTE", modal_is_remote)

    modal_app = _import_modal_app(monkeypatch, is_local=is_local, environment="dev")

    assert modal_app.SERVING_DEPLOYMENT_MODE == "production"
    assert modal_app.MODAL_ENVIRONMENT == "dev"
    assert modal_app.SERVING_CUSTOM_DOMAIN == ""


def test_deploy_time_development_requires_wiring(monkeypatch) -> None:
    _clear_deployment_environment(monkeypatch)
    for name, value in _DEVELOPMENT_WIRING.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("SUPABASE_SERVICE_ROLE_KEY")

    with pytest.raises(
        ValueError,
        match="development serving requires explicit environment wiring: SUPABASE_SERVICE_ROLE_KEY",
    ):
        _import_modal_app(monkeypatch, is_local=True, environment="dev")


@pytest.mark.parametrize("missing", [None, "AZURE_CLIENT_SECRET", "FLASH_ARTIFACT_BLOB_CONTAINER"])
def test_development_identity_requires_complete_container_credentials(monkeypatch, missing):
    _clear_deployment_environment(monkeypatch)
    values = {
        key: value
        for key, value in _DEVELOPMENT_WIRING.items()
        if key != "FLASH_ARTIFACT_BLOB_SAS_URL"
    }
    values.update(
        {
            "FLASH_ARTIFACT_BLOB_ACCOUNT_URL": "https://test.blob.core.windows.net",
            "FLASH_ARTIFACT_BLOB_CONTAINER": "artifacts-dev",
            "AZURE_TENANT_ID": "tenant",
            "AZURE_CLIENT_ID": "reader",
            "AZURE_CLIENT_SECRET": "reader-secret",
        }
    )
    for name, value in values.items():
        if name != missing:
            monkeypatch.setenv(name, value)
    if missing:
        with pytest.raises(ValueError, match=missing):
            _import_modal_app(monkeypatch, is_local=True, environment="dev")
    else:
        app = _import_modal_app(monkeypatch, is_local=True, environment="dev")
        app.modal.Secret.from_dict.reset_mock()
        app._engine_secret()
        engine = app.modal.Secret.from_dict.call_args.args[0]
        assert engine["AZURE_CLIENT_SECRET"] == "reader-secret"
        assert engine["FLASH_ARTIFACT_BLOB_CONTAINER"] == "artifacts-dev"
        assert "FREESOLO_INTERNAL_KEY" not in engine
        assert "SUPABASE_SERVICE_ROLE_KEY" not in engine


def test_engine_exit_hook_awaits_shutdown(monkeypatch) -> None:
    import asyncio
    from unittest.mock import AsyncMock

    _clear_deployment_environment(monkeypatch)
    app = _import_modal_app(monkeypatch, is_local=False, environment="main")
    engine_cls = app._build_engine("L4", "TestShutdownEngine", 64, 48)
    engine = engine_cls()
    engine._shutdown = AsyncMock()
    asyncio.run(engine.shutdown())
    engine._shutdown.assert_awaited_once_with()
    assert app.modal.exit.called


@pytest.mark.parametrize("environment", ["main", "dev", ""])
def test_27b_and_08b_base_use_the_lease_pool_with_modal_fallback(monkeypatch, environment):
    _clear_deployment_environment(monkeypatch)
    module = _import_modal_app(monkeypatch, is_local=False, environment=environment)
    for model in ("Qwen/Qwen3.8-27B", "Qwen/Qwen3.5-0.8B-Base"):
        assert issubclass(module.ENGINE_BY_MODEL[model], module.LambdaEngineProxy)
        assert model in module.MODAL_FALLBACK_BY_MODEL
        assert model not in module.reserved.MODELS  # never exclusive: the pool stays deployed
    # Only main declares the reserved fleet: its secret and its watchdog.
    main = environment != "dev"
    secret_names = {c.args[0] for c in module.modal.Secret.from_name.call_args_list if c.args}
    assert {n for n in secret_names if "h100" in n} == (
        {module.reserved.SECRET_NAME} if main else set()
    )
    scheduled = [
        call
        for call in module.app.function.call_args_list
        if call.kwargs.get("schedule") is not None and call.kwargs.get("cpu") == 0.25
    ]
    assert len(scheduled) == int(main)
    assert all(c.kwargs["max_containers"] == 1 for c in scheduled)


def _reserved_secret_refs(module):
    return {
        c.args[0]
        for c in module.modal.Secret.from_name.call_args_list
        if c.args and "h100" in c.args[0]
    }


def _watchdog_schedules(module):
    return [
        call
        for call in module.app.function.call_args_list
        if call.kwargs.get("schedule") is not None and call.kwargs.get("cpu") == 0.25
    ]


def _assert_on_demand(module):
    assert module.RESERVED_ENGINES == ()
    assert _reserved_secret_refs(module) == set()
    assert _watchdog_schedules(module) == []
    for model in ("Qwen/Qwen3.8-27B", "Qwen/Qwen3.5-0.8B-Base", "Qwen/Qwen3.5-9B-Base"):
        assert issubclass(module.ENGINE_BY_MODEL[model], module.LambdaEngineProxy)
        assert model in module.MODAL_FALLBACK_BY_MODEL
    assert module._reserved_env == {"FLASH_RESERVED_H100_ACTIVE": "0"}


@pytest.mark.parametrize("environment", ["main", ""])
def test_main_without_the_reserved_secret_deploys_without_referencing_it(monkeypatch, environment):
    """Deploy run 45330840461 failed: the new reserved secret did not exist in main yet."""
    _clear_deployment_environment(monkeypatch)
    monkeypatch.setenv("FLASH_RESERVED_H100_ACTIVE", "0")
    _assert_on_demand(_import_modal_app(monkeypatch, is_local=False, environment=environment))


@pytest.mark.parametrize("exists", [True, False])
def test_deploy_decides_from_the_secret_lookup_and_bakes_the_decision(monkeypatch, exists):
    from flash.serving.lambda_cloud import reserved

    _clear_deployment_environment(monkeypatch)
    monkeypatch.delenv("FLASH_RESERVED_H100_ACTIVE")
    looked_up = []
    monkeypatch.setattr(reserved, "secret_exists", lambda env: looked_up.append(env) or exists)
    module = _import_modal_app(monkeypatch, is_local=False, environment="main")
    assert looked_up == ["main"]
    if not exists:
        _assert_on_demand(module)
        return
    assert module._reserved_env == {"FLASH_RESERVED_H100_ACTIVE": "1"}
    assert len(module.RESERVED_ENGINES) == 5  # 5 x 9B Base, no 27B slot
    assert _reserved_secret_refs(module) == {reserved.SECRET_NAME}
    assert len(_watchdog_schedules(module)) == 1


def test_control_app_bakes_the_same_reserved_decision(monkeypatch):
    from flash.serving.lambda_cloud import reserved

    monkeypatch.setenv("FLASH_RESERVED_H100_ACTIVE", "0")
    modal_stub = MagicMock(name="modal")
    modal_stub.config.config.get.return_value = "main"
    monkeypatch.setitem(sys.modules, "modal", modal_stub)
    monkeypatch.delitem(sys.modules, "flash.serving.lambda_cloud.control_app", raising=False)
    monkeypatch.setattr(
        "flash.serving.lambda_cloud.modal_control.register_control", lambda *a: (None, None)
    )
    importlib.import_module("flash.serving.lambda_cloud.control_app")
    secret = modal_stub.Secret.from_dict.call_args.args[0]
    assert secret[reserved.ACTIVE_ENV] == "0"
    # The shared image carries it too, so the secret-less reaper never looks the secret up.
    image_env = modal_stub.Image.debian_slim.return_value.pip_install.return_value.env
    image_env.assert_called_once_with({reserved.ACTIVE_ENV: "0"})


@pytest.mark.parametrize("environment", ["main", "", "dev"])
def test_main_serves_9b_base_only_from_five_reserved_slots(monkeypatch, environment):
    _clear_deployment_environment(monkeypatch)
    module = _import_modal_app(monkeypatch, is_local=False, environment=environment)
    base = "Qwen/Qwen3.5-9B-Base"
    if environment == "dev":
        assert module.RESERVED_ENGINES == ()
        assert base in module.ENGINE_BY_MODEL
        assert base in module.MODAL_FALLBACK_BY_MODEL
        return
    large = "Qwen/Qwen3.8-27B"
    engines = module.RESERVED_ENGINES
    assert [cls.reserved_slot for cls in engines] == list(range(1, 6))
    # No 27B reserved engine class is built.
    assert [cls.__name__ for cls in engines] == [
        module.model_engine_name(base) + f"_ReservedH100{slot}" for slot in range(1, 6)
    ]
    assert all(issubclass(cls, module.reserved.ReservedLambdaEngineProxy) for cls in engines)
    assert all(cls.pinned_gpu is None for cls in engines)
    assert base not in module.ENGINE_BY_MODEL
    assert base not in module.MODAL_FALLBACK_BY_MODEL
    # 27B is served by its on-demand pool and Modal fallback.
    assert large in module.ENGINE_BY_MODEL
    assert large in module.MODAL_FALLBACK_BY_MODEL


def test_a_27b_slot_builds_its_reserved_engine_after_the_9b_slots(monkeypatch, reserved_27b_slot):
    _clear_deployment_environment(monkeypatch)
    module = _import_modal_app(monkeypatch, is_local=False, environment="main")
    large = "Qwen/Qwen3.8-27B"
    engines = module.RESERVED_ENGINES
    assert [cls.reserved_slot for cls in engines] == list(range(1, reserved_27b_slot + 1))
    assert engines[-1].__name__ == (
        module.model_engine_name(large) + f"_ReservedH100{reserved_27b_slot}"
    )
    # 27B keeps its on-demand pool and Modal fallback behind its slot.
    assert large in module.ENGINE_BY_MODEL
    assert large in module.MODAL_FALLBACK_BY_MODEL


@pytest.mark.parametrize(("environment", "scheduled"), [("main", True), ("", True), ("dev", False)])
def test_acquisition_is_scheduled_only_in_main(monkeypatch, environment, scheduled):
    _clear_deployment_environment(monkeypatch)
    monkeypatch.setenv("FLASH_RESERVED_H100_ACTIVE", "0")
    module = _import_modal_app(monkeypatch, is_local=False, environment=environment)
    assert hasattr(module, "reserved_h100_acquire") is scheduled
    # Reserved serving stays off: 9B Base keeps its on-demand pool while GPUs are acquired.
    assert "Qwen/Qwen3.5-9B-Base" in module.ENGINE_BY_MODEL
    assert _reserved_secret_refs(module) == set()


def test_reserved_requests_rotate_over_the_9b_base_slots(monkeypatch):
    from types import SimpleNamespace

    _clear_deployment_environment(monkeypatch)
    module = _import_modal_app(monkeypatch, is_local=False, environment="main")
    pool = module._ModalEnginePool.__new__(module._ModalEnginePool)
    pool._provider_selection = SimpleNamespace(choose=AsyncMock())
    monkeypatch.setattr(
        module,
        "RESERVED_ENGINES",
        tuple(lambda *, base_model, slot=i + 1: (slot, base_model) for i in range(10)),
    )
    pool._reserved_health = module.reserved_watchdog.HealthView(
        SimpleNamespace(get=AsyncMock(return_value=None)), module.reserved.SLOT_MODELS
    )

    async def picks(model, n):
        return [(await pool._engine_for(model))[0] for _ in range(n)]

    assert asyncio.run(picks("Qwen/Qwen3.5-9B-Base", 10)) == [1, 2, 3, 4, 5, 1, 2, 3, 4, 5]
    pool._provider_selection.choose.assert_not_awaited()


def test_checkpoints_route_and_register_only_on_their_home_slots(monkeypatch):
    """Idle, a checkpoint's requests stay on its first home slot and its registration goes to
    its 3 home slots; base-model requests spread over every slot; unregister clears every slot."""
    from types import SimpleNamespace

    _clear_deployment_environment(monkeypatch)
    module = _import_modal_app(monkeypatch, is_local=False, environment="main")
    calls = []
    slots = set(module.reserved.slots_for("Qwen/Qwen3.5-9B-Base"))

    class Engine:
        def __init__(self, slot, base_model):
            self.slot = slot
            for name in ("register", "unregister"):
                aio = AsyncMock(
                    side_effect=lambda *a, name=name, slot=slot: calls.append((name, slot))
                )
                setattr(self, name, SimpleNamespace(remote=SimpleNamespace(aio=aio)))

    monkeypatch.setattr(
        module,
        "RESERVED_ENGINES",
        tuple(
            lambda *, base_model, slot=s: Engine(slot, base_model)
            for s in module.reserved.SLOT_MODELS
        ),
    )
    pool = module._ModalEnginePool.__new__(module._ModalEnginePool)
    pool._provider_selection = SimpleNamespace(choose=AsyncMock())
    pool._record_payload = lambda record: {}
    pool._reserved_health = module.reserved_watchdog.HealthView(
        SimpleNamespace(get=AsyncMock(return_value=None)), module.reserved.SLOT_MODELS
    )
    base = "Qwen/Qwen3.5-9B-Base"
    a = SimpleNamespace(org_id="org", model_id="flash-1/step-10", serve_base_model=False)
    b = SimpleNamespace(org_id="org", model_id="flash-2/step-10", serve_base_model=False)
    served = SimpleNamespace(org_id="org", model_id=base, serve_base_model=True)

    async def picks(record, n):
        return [(await pool._engine_for(base, record)).slot for _ in range(n)]

    wd = module.reserved_watchdog
    home_a = set(wd.home_slots("org/flash-1/step-10", tuple(sorted(slots)), sorted(slots)))
    first_a = set(asyncio.run(picks(a, 30)))
    first_b = set(asyncio.run(picks(b, 30)))
    assert len(first_a) == len(first_b) == 1  # nothing in flight: never spills
    assert first_a < home_a
    assert len(home_a) == wd.HOME_SLOTS == 3
    assert first_a != first_b
    assert set(asyncio.run(picks(served, 2 * len(slots)))) == slots
    assert set(asyncio.run(picks(None, 2 * len(slots)))) == slots

    asyncio.run(pool.register(base, a))
    assert {slot for name, slot in calls if name == "register"} == home_a
    asyncio.run(pool.unregister(base, "org", "flash-1/step-10"))
    assert {slot for name, slot in calls if name == "unregister"} == slots


def _preferred_pool(module, monkeypatch, store):
    from types import SimpleNamespace

    calls = []

    class Engine:
        def __init__(self, tag):
            self.tag = tag
            for name in ("register", "unregister"):

                async def aio(*a, name=name):
                    calls.append((name, tag))
                    if tag in fail:
                        raise RuntimeError("down")

                setattr(self, name, SimpleNamespace(remote=SimpleNamespace(aio=aio)))
            self.health = SimpleNamespace(
                get_current_stats=SimpleNamespace(
                    aio=AsyncMock(
                        return_value=SimpleNamespace(
                            num_total_runners=1, num_running_inputs=0, backlog=0
                        )
                    )
                )
            )

    fail = set()
    large = module.reserved.LARGE_MODEL
    monkeypatch.setattr(
        module,
        "RESERVED_ENGINES",
        tuple(lambda *, base_model, slot=s: Engine(slot) for s in module.reserved.SLOT_MODELS),
    )
    monkeypatch.setitem(module.ENGINE_BY_MODEL, large, lambda *, base_model: Engine("lambda"))
    monkeypatch.setitem(
        module.MODAL_FALLBACK_BY_MODEL, large, lambda *, base_model: Engine("modal")
    )
    pool = module._ModalEnginePool.__new__(module._ModalEnginePool)
    pool._provider_selection = SimpleNamespace(choose=AsyncMock(return_value="lambda"))
    pool._record_payload = lambda record: {}

    async def get(key):
        return store.get(key)

    pool._reserved_health = module.reserved_watchdog.HealthView(
        SimpleNamespace(get=get), module.reserved.SLOT_MODELS
    )
    return pool, calls, fail


def test_27b_uses_its_healthy_slot_and_falls_back_to_the_on_demand_pool(
    monkeypatch, reserved_27b_slot
):
    from types import SimpleNamespace

    _clear_deployment_environment(monkeypatch)
    module = _import_modal_app(monkeypatch, is_local=False, environment="main")
    large, big = module.reserved.LARGE_MODEL, reserved_27b_slot
    ok, down = (module.reserved_watchdog.SlotState(healthy=h).dump() for h in (True, False))
    store = {module.reserved_watchdog.CONFIGURED_KEY: [1, big], big: ok}
    pool, calls, fail = _preferred_pool(module, monkeypatch, store)
    ckpt = SimpleNamespace(org_id="org", model_id="flash-27b/step-5", serve_base_model=False)

    async def tags(n=4):
        return {(await pool._engine_for(large, ckpt)).tag for _ in range(n)}

    assert asyncio.run(tags()) == {big}
    pool._provider_selection.choose.assert_not_awaited()
    asyncio.run(pool.register(large, ckpt))
    assert calls == [("register", big)]
    fail.add(big)  # the slot fails the registration: the on-demand pool still gets it
    asyncio.run(pool.register(large, ckpt))
    assert calls[1:] == [("register", big), ("register", "lambda")]
    calls.clear()
    # unregister clears every configured 27B slot, healthy or not, then both on-demand pools
    asyncio.run(pool.unregister(large, "org", "flash-27b/step-5"))
    assert sorted(map(str, calls)) == sorted(
        map(str, [("unregister", t) for t in (big, "lambda", "modal")])
    )

    store[big] = down  # quarantined: routing returns to the on-demand pool
    pool._reserved_health._expires = 0
    assert asyncio.run(tags()) == {"lambda"}
    calls.clear()
    asyncio.run(pool.register(large, ckpt))
    assert calls == [("register", "lambda")]


@pytest.mark.parametrize("with_27b_slot", [True, False])
def test_27b_without_its_slots_in_the_secret_never_touches_a_reserved_engine(
    monkeypatch, request, with_27b_slot
):
    """With a declared 27B slot the secret may not hold it yet; in the real layout there is
    none, and a store still listing the retired slot 11 must not matter either."""
    if with_27b_slot:
        request.getfixturevalue("reserved_27b_slot")
    _clear_deployment_environment(monkeypatch)
    module = _import_modal_app(monkeypatch, is_local=False, environment="main")
    large = module.reserved.LARGE_MODEL
    ok = module.reserved_watchdog.SlotState().dump()
    nine_b = list(range(1, 6))
    # The secret holds only 9B Base workers (plus the retired slot 11 without a 27B slot).
    listed = nine_b if with_27b_slot else [*nine_b, 11]
    store = {
        module.reserved_watchdog.CONFIGURED_KEY: listed,
        **dict.fromkeys(listed, ok),
    }
    pool, calls, _ = _preferred_pool(module, monkeypatch, store)
    assert asyncio.run(pool._engine_for(large)).tag == "lambda"
    asyncio.run(pool.register(large, None))
    asyncio.run(pool.unregister(large, "org", "m"))
    assert all(tag in {"lambda", "modal"} for _, tag in calls)
    # 9B Base keeps its own five slots.
    assert {asyncio.run(pool._engine_for(module.reserved.MODEL)).tag for _ in range(16)} == set(
        nine_b
    )


def test_reserved_generations_count_in_flight_and_always_release(monkeypatch):
    """The router's per-slot in-flight count covers each generation and stream, and drops back
    on a worker error and on a stream the client abandons."""
    from types import SimpleNamespace

    from flash.serving.src.io import cache_namespace
    from flash.serving.src.stream_channel import client as stream_client

    _clear_deployment_environment(monkeypatch)
    module = _import_modal_app(monkeypatch, is_local=False, environment="main")
    monkeypatch.setattr(cache_namespace, "internal_generation_payload", lambda payload: {})
    seen = []

    class Engine:
        def __init__(self, slot):
            async def generate(*args):
                seen.append(pool._reserved_health.loads.snapshot())
                raise RuntimeError("worker failed")

            self.generate = SimpleNamespace(remote=SimpleNamespace(aio=generate))
            self.stream_generate_call = object()

    class Channel:
        def __init__(self, **kwargs):
            self.closed = False

        def __aiter__(self):
            return self

        async def __anext__(self):
            seen.append(pool._reserved_health.loads.snapshot())
            return {"type": "delta"}

        async def aclose(self):
            self.closed = True

    monkeypatch.setattr(stream_client, "CancellableStreamChannel", Channel)
    monkeypatch.setattr(
        module,
        "RESERVED_ENGINES",
        tuple(lambda *, base_model, slot=s: Engine(slot) for s in module.reserved.SLOT_MODELS),
    )
    pool = module._ModalEnginePool.__new__(module._ModalEnginePool)
    pool._provider_selection = SimpleNamespace(choose=AsyncMock())
    pool._record_payload = lambda record: {}
    pool._reserved_health = module.reserved_watchdog.HealthView(
        SimpleNamespace(get=AsyncMock(return_value=None)), module.reserved.SLOT_MODELS
    )
    base = "Qwen/Qwen3.5-9B-Base"
    payload = SimpleNamespace(generation_id="g1")
    with pytest.raises(RuntimeError, match="worker failed"):
        asyncio.run(pool.generate(base, payload, None))
    assert seen == [{1: 1}]
    assert pool._reserved_health.loads.snapshot() == {}

    async def abandon():
        stream = pool.stream_generate(base, payload, None)
        await stream.__anext__()
        await stream.aclose()  # client disconnect

    asyncio.run(abandon())
    assert seen[-1] == {2: 1}  # least-loaded, tie rotated to slot 2, counted while streaming
    assert pool._reserved_health.loads.snapshot() == {}
