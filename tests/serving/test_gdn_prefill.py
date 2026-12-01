"""Every hosted engine pins vLLM's Gated DeltaNet prefill kernel to Triton unless overridden.

FlashInfer's Hopper GDN prefill kernel (vLLM's ``auto`` choice on SM90) deadlocked the reserved
9B Base engines on 2026-12-01. These assert the kwargs ``engine_args_for`` hands vLLM, so the
default, the per-model override, validation, and vLLM-build feature detection are all pinned
without a GPU.
"""

from __future__ import annotations

import pytest

MODEL = "Qwen/Qwen3.5-9B-Base"


@pytest.fixture
def engine_args():
    from flash.serving.src.engine.boot import engine_args_for
    from flash.serving.src.engine.model_config import engine_overrides_for
    from flash.serving.src.store import settings as cfg

    def _for(model: str, **overrides):
        return engine_args_for(model, {**engine_overrides_for(model), **overrides}, cfg)

    return _for


def _arg_names(*extra: str) -> set[str]:
    import dataclasses

    from vllm import AsyncEngineArgs

    names = {field.name for field in dataclasses.fields(AsyncEngineArgs)}
    return (names - {"gdn_prefill_backend", "additional_config"}) | set(extra)


def test_every_catalog_model_defaults_to_triton(engine_args) -> None:
    from flash.serving.deepinfer.contract.config import MODEL_ID as DEEPINFER_MODEL
    from flash.serving.src.engine.model_config import SERVING_MODELS

    models = [entry["base_model"] for entry in SERVING_MODELS]
    assert models
    for model in models:
        if model == DEEPINFER_MODEL:  # never boots a vLLM LoRA engine
            continue
        kwargs = engine_args(model)
        assert kwargs["gdn_prefill_backend"] == "triton", model
        assert "additional_config" not in kwargs, model


@pytest.mark.parametrize("backend", ["flashinfer", "cutedsl", "triton"])
def test_per_model_override_is_respected(engine_args, backend) -> None:
    assert engine_args(MODEL, gdn_prefill_backend=backend)["gdn_prefill_backend"] == backend


def test_override_is_normalized(engine_args) -> None:
    assert engine_args(MODEL, gdn_prefill_backend=" FlashInfer ")["gdn_prefill_backend"] == (
        "flashinfer"
    )


def test_auto_override_leaves_vllm_default(engine_args) -> None:
    kwargs = engine_args(MODEL, gdn_prefill_backend="auto")
    assert "gdn_prefill_backend" not in kwargs
    assert "additional_config" not in kwargs


@pytest.mark.parametrize("bad", ["flash", "", 1, True])
def test_invalid_override_is_rejected(engine_args, bad) -> None:
    with pytest.raises(ValueError, match=f"{MODEL}.*gdn_prefill_backend must be one of"):
        engine_args(MODEL, gdn_prefill_backend=bad)


def test_build_with_only_additional_config_gets_merged_key(engine_args, monkeypatch) -> None:
    monkeypatch.setattr(
        "flash.serving.src.engine.boot._async_engine_arg_names",
        lambda _t: _arg_names("additional_config"),
    )
    kwargs = engine_args(MODEL)
    assert "gdn_prefill_backend" not in kwargs
    assert kwargs["additional_config"] == {"gdn_prefill_backend": "triton"}


def test_build_without_either_arg_is_not_passed_it(engine_args, monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        "flash.serving.src.engine.boot._async_engine_arg_names", lambda _t: _arg_names()
    )
    kwargs = engine_args(MODEL)
    assert "gdn_prefill_backend" not in kwargs
    assert "additional_config" not in kwargs
    assert "no gdn_prefill_backend/additional_config arg" in capsys.readouterr().out
    # Validation still runs, so a typo cannot hide behind an old build.
    with pytest.raises(ValueError, match="gdn_prefill_backend must be one of"):
        engine_args(MODEL, gdn_prefill_backend="flash")


def test_existing_additional_config_is_preserved() -> None:
    from flash.serve.runtime.gdn_prefill import with_gdn_prefill_backend

    base = {"model": "m", "additional_config": {"other": 1, "gdn_prefill_backend": "auto"}}
    merged = with_gdn_prefill_backend(base, {"additional_config"}, "triton")
    assert merged["additional_config"] == {"other": 1, "gdn_prefill_backend": "triton"}
    # the caller's dict is never mutated
    assert base["additional_config"] == {"other": 1, "gdn_prefill_backend": "auto"}

    dedicated = with_gdn_prefill_backend(
        base, {"additional_config", "gdn_prefill_backend"}, "triton"
    )
    # the dedicated arg wins inside vLLM; the stale key is dropped so the two cannot disagree.
    assert dedicated["gdn_prefill_backend"] == "triton"
    assert dedicated["additional_config"] == {"other": 1}

    # with no explicit backend, one already present in additional_config is honored.
    kept = with_gdn_prefill_backend(
        {"additional_config": {"gdn_prefill_backend": "flashinfer"}}, {"gdn_prefill_backend"}
    )
    assert kept == {"additional_config": {}, "gdn_prefill_backend": "flashinfer"}


def test_health_reports_gdn_prefill_backend() -> None:
    from flash.serving.src.engine.lora_engine import _LoraEngineImpl

    class _Engine:
        base_model = MODEL
        registry = type("R", (), {"list_ready": lambda self: []})()

    assert _LoraEngineImpl._health(_Engine())["gdn_prefill_backend"] == "triton"

    overridden = _Engine()
    overridden._loaded_engine_overrides = {"serve_model_id": MODEL, "gdn_prefill_backend": "auto"}

    assert _LoraEngineImpl._health(overridden)["gdn_prefill_backend"] == "auto"
