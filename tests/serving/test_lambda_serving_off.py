"""Lambda serving switched off (lambda_cloud.config.SERVING_ENABLED = False, 2026-12-02).

No Lambda GPU may serve or be launched: reserved serving is off even with its workers secret,
the acquire loop is not scheduled, and every request goes to the Modal GPU engine without
consulting the Lambda provider choice (a Lambda proxy that starts launches a VM).
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

from test_modal_deploy_identity import (
    _clear_deployment_environment,
    _import_modal_app,
    _reserved_secret_refs,
)

from flash.serving.lambda_cloud import config as lambda_config
from flash.serving.lambda_cloud import reserved, reserved_acquire

BASE = "Qwen/Qwen3.5-9B-Base"


def test_lambda_serving_is_off():
    assert lambda_config.SERVING_ENABLED is False


def test_reserved_is_off_even_with_the_secret_and_a_baked_on_decision(monkeypatch):
    monkeypatch.setenv(reserved.ACTIVE_ENV, "1")
    monkeypatch.setattr(reserved, "secret_exists", lambda environment: True)
    monkeypatch.setattr(reserved, "_decisions", {})
    for environment in ("main", "", None):
        assert not reserved.active(environment)
        assert not reserved.enabled(BASE, environment)


def test_acquisition_is_not_scheduled():
    assert reserved_acquire.register_acquire(None, None, [], "main", __name__) is None


def test_main_deploy_has_no_reserved_engines_and_keeps_a_modal_engine(monkeypatch):
    _clear_deployment_environment(monkeypatch)
    monkeypatch.setenv(reserved.ACTIVE_ENV, "1")
    module = _import_modal_app(monkeypatch, is_local=False, environment="main")
    assert module.RESERVED_ENGINES == ()
    assert not hasattr(module, "reserved_h100_acquire")
    assert _reserved_secret_refs(module) == set()
    assert BASE in module.MODAL_FALLBACK_BY_MODEL


def test_requests_and_registration_never_reach_a_lambda_proxy(monkeypatch):
    _clear_deployment_environment(monkeypatch)
    module = _import_modal_app(monkeypatch, is_local=False, environment="main")
    modal_engine = object()
    monkeypatch.setitem(module.MODAL_FALLBACK_BY_MODEL, BASE, lambda *, base_model: modal_engine)
    monkeypatch.setitem(
        module.ENGINE_BY_MODEL,
        BASE,
        lambda *, base_model: (_ for _ in ()).throw(AssertionError("Lambda proxy used")),
    )
    pool = module._ModalEnginePool.__new__(module._ModalEnginePool)
    choose = AsyncMock(return_value="lambda")
    pool._provider_selection = SimpleNamespace(choose=choose)
    pool._reserved_health = None

    assert asyncio.run(pool._routed(BASE)) == (modal_engine, None)
    assert asyncio.run(pool._engine_for(BASE, slots=False)) is modal_engine
    choose.assert_not_awaited()
