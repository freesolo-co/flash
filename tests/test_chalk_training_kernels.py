"""chalk's fused training kernels inside the verl engine (CPU-only; chalk is faked).

the engine applies chalk once, right after verl builds the module, with chalk 0.6.0's validated
selection: the eager ops verl's qwen3.5 decoder layer still calls as modules, the LoRA fold/group,
the LoRA-aware MLP, MoE expert LoRA, the verl logprob head, the GDN glue, the recompute split and
FA3 varlen attention are on; every kernel verl already owns or that changes training numerics
(fp8) is off. a missing chalk must degrade to eager kernels, never fail the run.
"""

from __future__ import annotations

import inspect
import re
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

ON = {
    "rope",
    "rmsnorm",
    "swiglu",
    "trainable_attn_epilogue",
    "lora_fold",
    "lora_group",
    "mlp_lora",
    "moe_expert_lora",
    "moe_routing",
    "fused_logprob_head",
    "gdn_glue_triton",
    "recompute_split",
    "attn_varlen",
    "attn_prestep",
}
REPORTED = ON - {"moe_routing", "attn_prestep"}


def _fake_chalk(monkeypatch, calls, report=None, fallbacks=None, apply=None):
    transformers = types.ModuleType("chalk.transformers")

    def apply_chalk_kernel_to_qwen35(model, **kwargs):
        calls.append((model, kwargs))
        if report is not None:
            return report
        return {
            k: True for k, v in kwargs.items() if v and k not in ("moe_routing", "attn_prestep")
        }

    transformers.apply_chalk_kernel_to_qwen35 = apply or apply_chalk_kernel_to_qwen35
    stats = types.ModuleType("chalk.stats")
    stats.fallbacks = lambda: dict(fallbacks or {})
    package = types.ModuleType("chalk")
    package.transformers, package.stats = transformers, stats
    monkeypatch.setitem(sys.modules, "chalk", package)
    monkeypatch.setitem(sys.modules, "chalk.transformers", transformers)
    monkeypatch.setitem(sys.modules, "chalk.stats", stats)


def test_fixed_selection_is_the_validated_chalk_060_configuration(monkeypatch, capsys):
    calls = []
    _fake_chalk(monkeypatch, calls)
    module = object()
    report = kernels.install_chalk(module)
    assert calls == [(module, kernels.KERNELS)]
    assert {name for name, on in kernels.KERNELS.items() if on} == ON
    assert kernels.KERNELS["gdn_glue_triton"] == "auto"
    assert kernels.KERNELS["recompute_split"] == "auto"
    assert kernels.KERNELS["attn_varlen"] == "if_fa3"
    # verl owns these, or they change what training reads relative to the bf16 rollout
    for off in (
        "fused_linear_cross_entropy",
        "gdn",
        "moe",
        "fused_lora_delta",
        "fused_embedding",
        "regional_compile",
        "fused_logprob_head_triton",
        "fp8_frozen_base",
        "fp8_lora_base",
        "fp8_dx",
    ):
        assert kernels.KERNELS[off] is False
    assert sorted(kernels.engaged(report)) == sorted(REPORTED)
    assert "declined=none" in capsys.readouterr().out


def test_declined_kernels_are_reported_with_reasons(monkeypatch, capsys):
    _fake_chalk(
        monkeypatch,
        [],
        report={
            "rope": True,
            "rmsnorm": False,
            "swiglu": {"error": "boom"},
            "lora_group": "needs_lora_fold",
            "recompute_split": {"installed": False, "reason": "not reentrant checkpointing"},
            "gdn_glue_triton": {"installed": True, "layers": 24},
            "attn_varlen": {"backend": "fa3", "prestep": True},
        },
    )
    kernels.install_chalk(object())
    out = capsys.readouterr().out
    assert "engaged=['attn_varlen', 'gdn_glue_triton', 'rope']" in out
    assert "'swiglu': 'boom'" in out
    assert "'lora_group': 'needs_lora_fold'" in out
    assert "'recompute_split': 'not reentrant checkpointing'" in out
    assert "'rmsnorm': 'declined'" in out
    assert "moe_routing" not in out
    assert "attn_prestep" not in out


def test_engaged_ignores_skips_errors_and_uninstalled_reports():
    report = {
        "liger": False,
        "lora_fold": True,
        "fused_lora_delta": "superseded_by_lora_fold",
        "mlp_lora": 12,
        "recompute_split": {"installed": False},
        "attn_varlen": {"backend": "fa3"},
        "gdn": {"error": "x"},
        "moe": None,
    }
    assert kernels.engaged(report) == ["attn_varlen", "lora_fold", "mlp_lora"]


def test_an_older_chalk_gets_only_the_switches_it_understands(monkeypatch, capsys):
    """chalk 0.5.x has no lora_fold & co: passing them would raise TypeError for the whole call."""
    calls = []

    def apply_chalk_kernel_to_qwen35(
        model, rope=True, rmsnorm=True, swiglu=True, trainable_attn_epilogue=True, gdn=True
    ):
        calls.append({"rope": rope, "rmsnorm": rmsnorm, "swiglu": swiglu, "gdn": gdn})
        return {"rope": True, "rmsnorm": True, "swiglu": True, "trainable_attn_epilogue": True}

    _fake_chalk(monkeypatch, [], apply=apply_chalk_kernel_to_qwen35)
    kernels.install_chalk(object())
    assert calls == [{"rope": True, "rmsnorm": True, "swiglu": True, "gdn": False}]
    out = capsys.readouterr().out
    assert "'lora_fold': 'unsupported by chalk'" in out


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


def test_qwen35_dense_and_moe_turn_chalk_on():
    assert chalk_kernels_for("qwen3_5") is True
    assert chalk_kernels_for("qwen3_5_moe") is True
    for other in ("llama", "qwen3", None, ""):
        assert chalk_kernels_for(other) is False


def test_chalk_is_part_of_the_venv_identity_and_pinned_exactly():
    # an exact release, or (until 0.6.0 is on PyPI) an exact 40-hex commit of freesolo-co/chalk
    pinned = CHALK_REQUIREMENT.startswith("freesolo-chalk==") or re.fullmatch(
        r"freesolo-chalk @ git\+https://github\.com/freesolo-co/chalk@[0-9a-f]{40}",
        CHALK_REQUIREMENT,
    )
    assert pinned
    assert CHALK_REQUIREMENT in VERL_VENV_STAMP


def test_fa3_is_installed_in_the_training_interpreter_digest_pinned():
    from pathlib import Path

    dockerfile = (Path(__file__).resolve().parent.parent / "Dockerfile.worker").read_text()
    spec = re.search(r'ARG FLASH_ATTN3_SPEC="([^"]+)"', dockerfile)
    assert spec
    assert re.search(r"#sha256=[0-9a-f]{64}$", spec.group(1))
    assert "cu128" in spec.group(1)
    assert "flash_attn_3" in spec.group(1)
    assert (
        'uv pip install --python /opt/verl-venv/bin/python --no-deps "${FLASH_ATTN3_SPEC}"'
        in dockerfile
    )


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
