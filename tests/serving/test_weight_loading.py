"""Weight-loader selection for hosted engines and its fallback to vLLM's default loader.

A fast loader is an optimisation only: these pin that the catalog/platform choice reaches vLLM,
that a failing loader retries with the default, and that a default-loader failure still raises.
"""

from __future__ import annotations

import types
from typing import Any

import pytest

from flash.serving.src.engine import weight_loading
from flash.serving.src.engine.weight_loading import (
    KNOWN_LOAD_FORMATS,
    PLATFORM_LOAD_FORMATS,
    default_loader_kwargs,
    start_engine,
    uses_fast_loader,
    with_platform_load_format,
)

MODEL = "Qwen/Qwen3.5-9B-Base"


@pytest.fixture
def engine_args():
    from flash.serving.src.engine.boot import engine_args_for
    from flash.serving.src.engine.model_config import engine_overrides_for
    from flash.serving.src.store import settings as cfg

    def _for(model: str, **overrides: Any) -> dict[str, Any]:
        return engine_args_for(model, {**engine_overrides_for(model), **overrides}, cfg)

    return _for


class _Args:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


class _Engines:
    """Fake AsyncLLMEngine whose from_engine_args fails while ``failures`` says so."""

    def __init__(self, failures: list[bool]) -> None:
        self.failures = failures
        self.calls: list[dict[str, Any]] = []

    def from_engine_args(self, args: _Args, **engine_kwargs: Any) -> Any:
        self.calls.append(args.kwargs)
        if self.failures.pop(0):
            raise RuntimeError("Engine core initialization failed. See root cause above.")
        return types.SimpleNamespace(args=args, engine_kwargs=engine_kwargs)


def test_catalog_and_platform_loaders_are_known() -> None:
    from flash.serving.src.engine.model_config import SERVING_MODELS

    for value in PLATFORM_LOAD_FORMATS.values():
        assert value in KNOWN_LOAD_FORMATS
    for entry in SERVING_MODELS:
        load_format = entry["engine"].get("load_format")
        assert load_format is None or load_format in KNOWN_LOAD_FORMATS


def test_platform_default_applies_unless_the_model_chooses(monkeypatch) -> None:
    monkeypatch.setattr(weight_loading, "PLATFORM_LOAD_FORMATS", {"modal": "fastsafetensors"})
    assert with_platform_load_format({}, "modal") == {"load_format": "fastsafetensors"}
    assert with_platform_load_format({"load_format": "auto"}, "modal") == {"load_format": "auto"}
    assert with_platform_load_format({}, "lambda") == {}
    original = {"max_loras": 16}
    with_platform_load_format(original, "modal")
    assert original == {"max_loras": 16}


def test_engine_args_forward_the_configured_loader(engine_args) -> None:
    assert "load_format" not in engine_args(MODEL)
    kwargs = engine_args(
        MODEL,
        load_format="runai_streamer",
        model_loader_extra_config={"concurrency": 16},
    )
    assert kwargs["load_format"] == "runai_streamer"
    assert kwargs["model_loader_extra_config"] == {"concurrency": 16}
    assert engine_args(MODEL, safetensors_load_strategy="prefetch")[
        "safetensors_load_strategy"
    ] == ("prefetch")


def test_loader_args_skip_names_this_vllm_build_lacks(capsys) -> None:
    args = weight_loading.loader_args(
        MODEL, {"load_format": "fastsafetensors"}, engine_arg_names={"model"}
    )
    assert args == {}
    assert "no load_format arg" in capsys.readouterr().out


def test_unknown_loader_is_forwarded_with_a_warning(capsys) -> None:
    args = weight_loading.loader_args(
        MODEL, {"load_format": "instanttensor"}, engine_arg_names={"load_format"}
    )
    assert args == {"load_format": "instanttensor"}
    assert "not one Flash has measured" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("kwargs", "fast"),
    [
        ({}, False),
        ({"load_format": "auto"}, False),
        ({"load_format": "fastsafetensors"}, True),
        ({"safetensors_load_strategy": "prefetch"}, True),
        ({"model_loader_extra_config": {"concurrency": 8}}, True),
    ],
)
def test_uses_fast_loader(kwargs: dict[str, Any], fast: bool) -> None:
    assert uses_fast_loader(kwargs) is fast


def test_fast_loader_success_keeps_its_kwargs() -> None:
    engines = _Engines([False])
    kwargs = {"model": "m", "load_format": "fastsafetensors"}
    engine, effective = start_engine(_Args, engines, kwargs, stat_loggers=["s"])
    assert effective is kwargs
    assert engine.engine_kwargs == {"stat_loggers": ["s"]}
    assert len(engines.calls) == 1


def test_failed_fast_loader_falls_back_to_default_loading(capsys) -> None:
    engines = _Engines([True, False])
    kwargs = {
        "model": "m",
        "load_format": "runai_streamer",
        "model_loader_extra_config": {"concurrency": 16},
        "max_loras": 16,
    }
    engine, effective = start_engine(_Args, engines, kwargs, stat_loggers=["s"])
    assert effective == {"model": "m", "max_loras": 16}
    assert engines.calls[1] == effective
    assert engine.engine_kwargs == {"stat_loggers": ["s"]}
    out = capsys.readouterr().out
    assert "runai_streamer" in out
    assert "retrying engine start with vLLM's default" in out


def test_default_loader_failure_is_not_retried() -> None:
    engines = _Engines([True])
    with pytest.raises(RuntimeError, match="Engine core initialization failed"):
        start_engine(_Args, engines, {"model": "m"})
    assert len(engines.calls) == 1


def test_fallback_failure_propagates() -> None:
    engines = _Engines([True, True])
    with pytest.raises(RuntimeError, match="Engine core initialization failed"):
        start_engine(_Args, engines, {"model": "m", "load_format": "fastsafetensors"})
    assert len(engines.calls) == 2


def test_invalid_engine_args_also_fall_back() -> None:
    def strict_args(**kwargs: Any) -> _Args:
        if kwargs.get("load_format") == "bogus":
            raise ValueError("unknown load_format")
        return _Args(**kwargs)

    engines = _Engines([False])
    _, effective = start_engine(strict_args, engines, {"model": "m", "load_format": "bogus"})
    assert effective == {"model": "m"}


def test_default_loader_kwargs_strips_every_loader_arg() -> None:
    kwargs = {
        "model": "m",
        "load_format": "fastsafetensors",
        "model_loader_extra_config": {},
        "safetensors_load_strategy": "prefetch",
    }
    assert default_loader_kwargs(kwargs) == {"model": "m"}


def test_modal_boots_with_fastsafetensors_and_lambda_keeps_the_default() -> None:
    from flash.serving.lambda_cloud.profiles import engine_profile

    modal = with_platform_load_format(engine_profile(MODEL, "H100"), "modal")
    lambda_ = with_platform_load_format(engine_profile(MODEL, "H100"), "lambda")
    assert modal["load_format"] == "fastsafetensors"
    assert "load_format" not in lambda_


def test_serving_image_lock_installs_fastsafetensors_unconditionally() -> None:
    """The Modal default needs fastsafetensors in both serving images without a new extra.

    vllm 0.23.0 depends on it with no marker, so Dockerfile.serve (``uv sync --extra
    serve-runtime``) and the Modal image (pip from the same bounds) both install it. Declaring it
    again in pyproject would change uv.lock's dependency graph and fail the Lambda workers' boot
    lock check until the runtime image is re-pinned, so this pins the transitive guarantee instead.
    """
    import tomllib
    from pathlib import Path

    from packaging.version import Version

    lock = tomllib.loads((Path(__file__).resolve().parents[2] / "uv.lock").read_text())
    packages = lock["package"]
    vllm = next(p for p in packages if p["name"] == "vllm" and p["version"] == "0.23.0")
    edge = next(d for d in vllm["dependencies"] if d["name"] == "fastsafetensors")
    assert "marker" not in edge
    fastsafetensors = next(p for p in packages if p["name"] == "fastsafetensors")
    assert Version(fastsafetensors["version"]) >= Version("0.3.2")
