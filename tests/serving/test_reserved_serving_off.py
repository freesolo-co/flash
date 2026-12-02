"""Reserved H100 serving switched off (reserved.ENABLED = False, 2026-12-02).

Reserved serving stays off even with its workers secret or a baked on-decision, nothing is
acquired, and 9B Base keeps its on-demand Lambda pool with Modal fallback.
"""

from test_modal_deploy_identity import (
    _clear_deployment_environment,
    _import_modal_app,
    _reserved_secret_refs,
)

from flash.serving.lambda_cloud import reserved, reserved_acquire

BASE = "Qwen/Qwen3.5-9B-Base"


def test_reserved_serving_is_off():
    assert reserved.ENABLED is False


def test_reserved_is_off_even_with_the_secret_and_a_baked_on_decision(monkeypatch):
    monkeypatch.setenv(reserved.ACTIVE_ENV, "1")
    monkeypatch.setattr(reserved, "secret_exists", lambda environment: True)
    monkeypatch.setattr(reserved, "_decisions", {})
    for environment in ("main", "", None):
        assert not reserved.active(environment)
        assert not reserved.enabled(BASE, environment)


def test_acquisition_is_not_scheduled():
    assert reserved_acquire.register_acquire(None, None, [], "main", __name__) is None


def test_main_deploy_serves_9b_base_from_the_on_demand_pool(monkeypatch):
    _clear_deployment_environment(monkeypatch)
    monkeypatch.setenv(reserved.ACTIVE_ENV, "1")
    module = _import_modal_app(monkeypatch, is_local=False, environment="main")
    assert module.RESERVED_ENGINES == ()
    assert not hasattr(module, "reserved_h100_acquire")
    assert _reserved_secret_refs(module) == set()
    assert issubclass(module.ENGINE_BY_MODEL[BASE], module.LambdaEngineProxy)
    assert BASE in module.MODAL_FALLBACK_BY_MODEL
