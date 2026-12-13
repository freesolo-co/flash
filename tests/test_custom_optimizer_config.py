"""[custom] optimizer: validation, digest-stable serialization and resume compatibility."""

from types import SimpleNamespace

import pytest

from flash.schema import ConfigError, spec_from_dict

# _preparation_digest of custom_raw() on origin/dev before the optimizer key existed.
DEFAULT_CUSTOM_DIGEST = "bf02af990d0abc0e026a050e088e6e8c632f827719c0a98ea0bb68ad350ce012"


def custom_raw(**custom):
    return {
        "model": "Qwen/Qwen3.5-9B",
        "algorithm": "custom",
        "project": "11111111-1111-4111-8111-111111111111",
        "environment": {"id": "acme/support/answers"},
        "custom": {"file": "algorithm.py", **custom},
        "train": {"max_steps": 6},
    }


def _digest(spec):
    from flash.runner.lifecycle.preparation import _preparation_digest

    return _preparation_digest(spec, spec, None)


def test_default_optimizer_is_omitted_and_keeps_existing_digests():
    for raw in (custom_raw(), custom_raw(optimizer="adamw")):
        spec = spec_from_dict(raw)
        assert "optimizer" not in spec.custom
        assert "optimizer" not in spec.to_dict()["custom"]
        assert "optimizer" not in spec.to_internal_dict()["custom"]
        assert _digest(spec) == DEFAULT_CUSTOM_DIGEST


def test_muon_is_kept_round_trips_and_is_bound_by_the_digest():
    from flash.client.specs import spec_payload
    from flash.core.spec import JobSpec

    spec = spec_from_dict(custom_raw(optimizer="muon"))
    assert spec.custom["optimizer"] == "muon"
    assert spec.to_dict()["custom"]["optimizer"] == "muon"
    assert spec_from_dict(spec_payload(spec)).to_dict() == spec.to_dict()
    assert JobSpec.from_dict(spec.to_internal_dict()) == spec
    assert _digest(spec) != DEFAULT_CUSTOM_DIGEST


@pytest.mark.parametrize("value", ["sgd", "Muon", "", 1, None, ["muon"]])
def test_unknown_optimizer_names_the_allowed_values(value):
    with pytest.raises(ConfigError, match=r"custom\.optimizer must be one of: adamw, muon"):
        spec_from_dict(custom_raw(optimizer=value))


def test_optimizer_only_applies_to_custom_runs():
    raw = custom_raw(optimizer="muon")
    raw["algorithm"] = "sft"
    with pytest.raises(ConfigError, match=r"\[custom\] only applies to algorithm = custom"):
        spec_from_dict(raw)


def test_worker_passes_the_session_optimizer_to_the_backend(monkeypatch):
    from contextlib import nullcontext
    from unittest.mock import Mock

    from flash.custom import worker
    from flash.engine.worker.io.heartbeat import HeartbeatState

    monkeypatch.setattr(worker, "heartbeat", Mock())
    monkeypatch.setattr(worker, "liveness_heartbeat", lambda *a, **k: nullcontext())
    monkeypatch.setattr(worker, "RunCheckpoints", Mock())
    for raw, expected in ((custom_raw(), "adamw"), (custom_raw(optimizer="muon"), "muon")):
        context = SimpleNamespace(
            config=SimpleNamespace(spec=spec_from_dict(raw), attempt=0),
            heartbeat_state=HeartbeatState(),
            remaining_wall_seconds=lambda: 3600,
        )
        load = Mock(side_effect=RuntimeError("stop after model load"))
        monkeypatch.setattr(worker, "load_backend", load)
        with pytest.raises(RuntimeError, match="stop after model load"):
            worker.run(context=context)
        assert load.call_args.kwargs["optimizer"] == expected


@pytest.mark.parametrize(("source", "target"), [("muon", "adamw"), ("adamw", "muon")])
def test_resume_refuses_a_source_run_with_another_optimizer(monkeypatch, source, target):
    from flash.custom.managed import resolve_resume
    from flash.runner.lifecycle import preparation, status

    source_spec = spec_from_dict(custom_raw(**({"optimizer": source} if source != "adamw" else {})))
    spec = spec_from_dict(
        custom_raw(
            resume_from="source-run/step-2", **({"optimizer": target} if target != "adamw" else {})
        )
    )
    monkeypatch.setattr(status, "get_status", lambda _: SimpleNamespace())
    monkeypatch.setattr(preparation, "_warmstart_source_is_authorized", lambda *a, **k: True)
    monkeypatch.setattr(status, "effective_spec_from_status", lambda _: source_spec)
    with pytest.raises(ValueError, match=f'optimizer = "{source}"'):
        resolve_resume(spec, owner_org_id="org", owner_key_id=1)
