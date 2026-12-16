"""chalk's fused training kernels inside the verl engine (CPU-only; chalk is faked).

the engine applies chalk once, right after verl builds the module, with a fixed kernel selection:
the eager memory-bound pieces verl's qwen3.5 decoder layer still calls as modules are on, every
kernel verl already owns or that changes training numerics is off. a missing chalk must degrade to
eager kernels, never fail the run.
"""

from __future__ import annotations

import inspect
import sys
import types
from types import SimpleNamespace

import pytest

from flash.engine.worker.train.core.child import kernels
from flash.engine.worker.train.core.child.options import RuntimeOptions
from flash.engine.worker.train.entry.backend_common import (
    CHALK_REQUIREMENT,
    VERL_VENV_STAMP,
    chalk_kernels_for,
)

ON = {"rope", "rmsnorm", "swiglu", "trainable_attn_epilogue"}


def _fake_chalk(monkeypatch, calls, report=None, fallbacks=None):
    transformers = types.ModuleType("chalk.transformers")

    def apply_chalk_kernel_to_qwen35(model, **kwargs):
        calls.append((model, kwargs))
        return report if report is not None else {k: v for k, v in kwargs.items() if v}

    transformers.apply_chalk_kernel_to_qwen35 = apply_chalk_kernel_to_qwen35
    stats = types.ModuleType("chalk.stats")
    stats.fallbacks = lambda: dict(fallbacks or {})
    package = types.ModuleType("chalk")
    package.transformers, package.stats = transformers, stats
    monkeypatch.setitem(sys.modules, "chalk", package)
    monkeypatch.setitem(sys.modules, "chalk.transformers", transformers)
    monkeypatch.setitem(sys.modules, "chalk.stats", stats)


def test_fixed_selection_enables_only_the_eager_ops_verl_leaves(monkeypatch, capsys):
    calls = []
    _fake_chalk(monkeypatch, calls)
    module = object()
    report = kernels.install_chalk(module)
    assert calls == [(module, kernels.KERNELS)]
    assert {name for name, on in kernels.KERNELS.items() if on} == ON
    # verl owns these, or they change what training reads relative to the bf16 rollout
    for off in ("fused_linear_cross_entropy", "gdn", "fp8_frozen_base", "fused_lora_delta"):
        assert kernels.KERNELS[off] is False
    assert sorted(kernels.engaged(report)) == sorted(ON)
    assert (
        "engaged=['rmsnorm', 'rope', 'swiglu', 'trainable_attn_epilogue']"
        in capsys.readouterr().out
    )


def test_declined_kernels_are_reported(monkeypatch, capsys):
    _fake_chalk(monkeypatch, [], report={"rope": True, "rmsnorm": False, "swiglu": {"error": "x"}})
    kernels.install_chalk(object())
    out = capsys.readouterr().out
    assert "engaged=['rope']" in out
    assert "declined=['rmsnorm', 'swiglu', 'trainable_attn_epilogue']" in out


def test_missing_chalk_keeps_eager(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "chalk", None)
    monkeypatch.setitem(sys.modules, "chalk.transformers", None)
    assert kernels.install_chalk(object()) == {}
    assert "chalk kernels unavailable" in capsys.readouterr().out


def test_runtime_fallbacks_are_printed_only_when_present(monkeypatch, capsys):
    _fake_chalk(monkeypatch, [], fallbacks={})
    kernels.report_fallbacks()
    assert capsys.readouterr().out == ""
    _fake_chalk(monkeypatch, [], fallbacks={"trainable_attn_epilogue": {"count": 3}})
    kernels.report_fallbacks()
    assert "trainable_attn_epilogue" in capsys.readouterr().out
    monkeypatch.setitem(sys.modules, "chalk.stats", None)  # chalk 0.5.7 has no counters
    kernels.report_fallbacks()


def test_selection_matches_the_real_chalk_signature():
    """a stale key raised TypeError inside chalk's apply and silently trained eager (flash #421)."""
    chalk_transformers = pytest.importorskip("chalk.transformers")
    params = inspect.signature(chalk_transformers.apply_chalk_kernel_to_qwen35).parameters
    assert set(kernels.KERNELS) <= set(params)


def test_only_dense_qwen35_turns_chalk_on():
    assert chalk_kernels_for("qwen3_5") is True
    for other in ("qwen3_5_moe", "llama", None, ""):
        assert chalk_kernels_for(other) is False


def test_chalk_is_part_of_the_venv_identity_and_pinned_exactly():
    assert CHALK_REQUIREMENT.startswith("freesolo-chalk==")
    assert CHALK_REQUIREMENT in VERL_VENV_STAMP


def test_chalk_is_installed_in_the_training_interpreter_in_lockstep():
    from pathlib import Path

    import flash.engine.worker.verl.capabilities as capabilities

    root = Path(__file__).resolve().parent.parent
    assert f'"{CHALK_REQUIREMENT}"' in (root / "Dockerfile.worker").read_text()
    assert "CHALK_REQUIREMENT," in inspect.getsource(capabilities)


def test_options_default_off_and_round_trip():
    assert RuntimeOptions("sft", 1, "ready").chalk_kernels is False
    options = RuntimeOptions("grpo", 1, "ready", chalk_kernels=True)
    assert RuntimeOptions.decode(options.encode()).chalk_kernels is True


@pytest.mark.parametrize("enabled", [True, False])
def test_engine_applies_chalk_after_upstream_build(monkeypatch, enabled):
    from tests.test_verl_child_plugins import _import_recipe, _modules

    calls = []
    built = object()

    class BaseEngine:
        def _build_module(self):
            calls.append("upstream")
            return built

        def save_checkpoint(self, *args, **kwargs):
            calls.append("save")

    _modules(
        monkeypatch,
        {"verl.workers.engine.fsdp.transformer_impl": {"FSDPEngineWithLMHead": BaseEngine}},
    )
    recipe = _import_recipe(monkeypatch, "flash.engine.worker.train.core.child.engine")
    monkeypatch.setattr(kernels, "install_chalk", lambda module: calls.append(("chalk", module)))
    monkeypatch.setattr(kernels, "report_fallbacks", lambda: calls.append("fallbacks"))
    engine = recipe.FlashFSDPEngine.__new__(recipe.FlashFSDPEngine)
    engine.model_config = SimpleNamespace()
    engine.runtime = RuntimeOptions("sft", 1, "ready", chalk_kernels=enabled)
    assert engine._build_module() is built
    assert calls == (["upstream", ("chalk", built)] if enabled else ["upstream"])
