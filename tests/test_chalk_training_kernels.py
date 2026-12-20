"""CPU tests of optional training activation and the dense-only kernel selection."""

from __future__ import annotations

import inspect
import sys
import types
from types import SimpleNamespace

import pytest

from flash.engine.worker.train.core.child import chalk_stack, kernels
from flash.engine.worker.train.core.child.options import RuntimeOptions

ON = {
    "rope",
    "rmsnorm",
    "swiglu",
    "trainable_attn_epilogue",
    "lora_fold",
    "lora_group",
    "mlp_lora",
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
    assert kernels.complete(report)
    assert not kernels.complete({**report, "rope": False})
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


def test_do_not_retry_partial_install(monkeypatch):
    calls = []

    def broken(*args, **kwargs):
        calls.append(1)
        raise TypeError("partial install")

    _fake_chalk(monkeypatch, calls, apply=broken)
    with pytest.raises(TypeError, match="partial install"):
        kernels.install_chalk(object())
    assert calls == [1]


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


def test_worker_image_provisions_chalk_only_in_verl():
    from pathlib import Path

    from flash.engine.worker.train.entry.backend_common import VERL_VENV_STAMP
    from flash.engine.worker.verl.capabilities import resolve_verl_python

    dockerfile = (Path(__file__).resolve().parents[1] / "Dockerfile.worker").read_text()
    assert '"peft==0.21.2"' in dockerfile
    assert "source=flash/engine/worker/train/core/child/chalk_stack.py" in dockerfile
    assert "/opt/verl-venv/bin/python -IB /tmp/chalk_stack.py" in dockerfile
    for source in (VERL_VENV_STAMP, inspect.getsource(resolve_verl_python)):
        assert "freesolo-chalk" not in source
        assert "FLASH_ATTN3_SPEC" not in source


def test_chalk_wheel_and_install_require_identical_package_contents(monkeypatch, tmp_path):
    from zipfile import ZipFile

    name = "chalk/__init__.py"
    payload = b"verified"
    expected = chalk_stack._chalk_digest([name], lambda _: payload)
    monkeypatch.setitem(chalk_stack.WHEELS, "freesolo-chalk", expected)
    path = tmp_path / "candidate.whl"
    with ZipFile(path, "w") as z:
        z.writestr(name, payload)
    chalk_stack._verify_chalk(path)
    with ZipFile(path, "a") as z:
        z.writestr("other.pth", b"unexpected")
    with pytest.raises(ValueError, match="unexpected"):
        chalk_stack._verify_chalk(path)
    with ZipFile(path, "w") as z:
        z.writestr(name, b"different")
    with pytest.raises(ValueError, match="digest mismatch"):
        chalk_stack._verify_chalk(path)
    origin = tmp_path / name
    origin.parent.mkdir()
    origin.write_bytes(payload)
    dist = SimpleNamespace(
        version="0.6.0",
        files=[name],
        locate_file=lambda key: tmp_path / key,
        read_text=lambda _: '{"url":"file:///build/candidate.whl"}',
    )
    monkeypatch.setattr(chalk_stack.metadata, "distribution", lambda _: dist)
    monkeypatch.setattr(
        chalk_stack.util, "find_spec", lambda _: SimpleNamespace(origin=str(origin))
    )
    assert chalk_stack._local_wheel("freesolo-chalk", "0.6.0", "chalk")
    origin.write_bytes(b"different")
    assert not chalk_stack._local_wheel("freesolo-chalk", "0.6.0", "chalk")


def test_require_local_wheel_digest_and_import_location(monkeypatch, tmp_path):
    import json

    name = "flash-attn-3"

    url = "file:///opt/operator/package.whl"
    source = {"url": url, "archive_info": {"hashes": {"sha256": chalk_stack.WHEELS[name]}}}
    dist = SimpleNamespace(
        version="1",
        read_text=lambda _: json.dumps(source),
        files=["x.py"],
        locate_file=lambda path: tmp_path / path,
    )
    monkeypatch.setattr(chalk_stack.metadata, "distribution", lambda _: dist)
    spec = SimpleNamespace(origin=str(tmp_path / "x.py"))
    monkeypatch.setattr(chalk_stack.util, "find_spec", lambda _: spec)
    assert chalk_stack._local_wheel(name, "1", "x")
    assert not chalk_stack._local_wheel(name, "2", "x")
    spec.origin = "elsewhere/x.py"
    assert not chalk_stack._local_wheel(name, "1", "x")
    spec.origin = str(tmp_path / "x.py")
    source["url"] = "https://example.com/package.whl"
    assert not chalk_stack._local_wheel(name, "1", "x")
    source["url"] = url
    source["archive_info"]["hashes"]["sha256"] = "0" * 64
    assert not chalk_stack._local_wheel(name, "1", "x")


def test_missing_or_broken_wheels_retain_stock(monkeypatch):
    versions = {
        "torch": "2.10.0+cu128",
        "triton": "3.6.0",
        "transformers": "5.12.1",
        "peft": "0.21.2",
    }
    monkeypatch.setattr(chalk_stack.metadata, "version", versions.__getitem__)
    for error in (chalk_stack.metadata.PackageNotFoundError(), OSError(), ValueError(), KeyError()):

        def missing(*args, exc=error):
            raise exc

        monkeypatch.setattr(chalk_stack, "_local_wheel", missing)
        assert not chalk_stack.available()


@pytest.mark.parametrize(
    ("target", "attr", "bad"),
    [
        ("config", "model_type", "qwen3_5_moe"),
        ("config", "quantization_config", {"fp8": True}),
        ("model", "lora_rank", 16),
        ("model", "lora_alpha", 16),
        ("model", "lora_adapter_path", "adapter"),
        ("runtime", "multimodal", True),
        ("runtime", "kl_ref_adapter", True),
        ("runtime", "multi_turn", True),
        ("runtime", "dp_cards", 2),
        ("runtime", "reentrant_checkpointing", False),
        ("cuda", "get_device_name", lambda: "NVIDIA H200"),
        ("cuda", "get_device_capability", lambda: (8, 0)),
        ("cuda", "is_available", lambda: False),
        ("cuda", "device_count", lambda: 2),
        ("runtime", "rollout_mode", "april"),
    ],
)
def test_only_dense_h100_training(target, attr, bad):
    runtime = SimpleNamespace(
        **RuntimeOptions(
            "sft",
            1,
            "ready",
            chalk_kernels=True,
            fsdp_world1_unwrapped=True,
            gdn_model_type="qwen3_5",
            reentrant_checkpointing=True,
        ).encode()
    )
    config = SimpleNamespace(model_type="qwen3_5")
    module = SimpleNamespace(config=config, dtype="bf16")
    model = SimpleNamespace(
        lora_rank=32, lora_alpha=64, lora_adapter_path=None, use_remove_padding=True
    )
    cuda = SimpleNamespace(
        device_count=lambda: 1,
        is_available=lambda: True,
        get_device_capability=lambda: (9, 0),
        get_device_name=lambda: "NVIDIA H100 80GB HBM3",
    )
    torch = SimpleNamespace(bfloat16="bf16", cuda=cuda)
    assert kernels.supported(runtime, model, module, torch)
    setattr({"runtime": runtime, "config": config, "model": model, "cuda": cuda}[target], attr, bad)
    assert not kernels.supported(runtime, model, module, torch)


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
    monkeypatch.setattr(
        recipe.FlashFSDPEngine,
        "_activate_chalk",
        lambda self, module: calls.append(("chalk", module)) or True,
    )
    engine = recipe.FlashFSDPEngine.__new__(recipe.FlashFSDPEngine)
    engine.model_config = SimpleNamespace()
    engine.runtime = RuntimeOptions("sft", 1, "ready", chalk_kernels=enabled)
    assert engine._build_module() is built
    assert calls == (["upstream", ("chalk", built)] if enabled else ["upstream"])


@pytest.mark.parametrize(
    "scenario", ["ready", "unavailable", "forward", "precision", "partial", "layers", "declined"]
)
def test_activation_precedes_unwrapping(monkeypatch, scenario):
    torch = pytest.importorskip("torch")
    from tests.test_verl_child_plugins import _import_recipe, _modules

    calls = []

    class BaseEngine:
        def _build_module(self):
            return self.base

        def _build_fsdp_module(self, module):
            calls.append("wrapped")
            return module

    precision = SimpleNamespace(
        to_dtype={"bf16": torch.bfloat16, "fp32": torch.float32}.__getitem__
    )
    _modules(
        monkeypatch,
        {
            "verl.workers.engine.fsdp.transformer_impl": {"FSDPEngineWithLMHead": BaseEngine},
            "verl.utils.torch_dtypes": {"PrecisionType": precision},
        },
    )
    recipe = _import_recipe(monkeypatch, "flash.engine.worker.train.core.child.engine")
    engine = recipe.FlashFSDPEngine.__new__(recipe.FlashFSDPEngine)
    engine.base = object()
    engine.model_config = SimpleNamespace(enable_activation_offload=False, lora={})
    engine.engine_config = SimpleNamespace(
        strategy="fsdp2",
        forward_only=scenario == "forward",
        offload_policy=False,
        mixed_precision={"reduce_dtype": "bf16"} if scenario == "precision" else None,
    )
    layers = scenario in {"layers", "declined"}
    engine.runtime = RuntimeOptions(
        "sft",
        1,
        "ready",
        chalk_kernels=True,
        fsdp_world1_unwrapped=not layers,
        chalk_layer_model="Qwen/Qwen3.5-4B" if layers else "",
    )
    engine._is_lora = True
    engine._is_offload_param = engine._is_offload_optimizer = engine._qat_enabled = False
    engine.checkpoint_config = None
    engine.ulysses_sequence_parallel_size = 1
    from flash.engine.worker.train.core.child import world1

    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    monkeypatch.setattr(world1, "dtype_blocker", lambda *_: None)
    monkeypatch.setattr(kernels, "supported", lambda *_: True)
    monkeypatch.setattr(chalk_stack, "available", lambda: scenario != "unavailable")

    def install(module):
        calls.append("apply")
        return {} if scenario == "partial" else dict.fromkeys(REPORTED, True)

    monkeypatch.setattr(kernels, "install_chalk", install)
    if layers:
        from flash.engine.worker.train.core.child import chalk_layers

        monkeypatch.setattr(chalk_layers, "supported", lambda *_: True)
        monkeypatch.setattr(
            chalk_layers, "install", lambda module: calls.append("layers") or scenario == "layers"
        )
        assert engine._build_module() is engine.base
        assert engine._chalk_active == (scenario == "layers")
        assert engine._build_fsdp_module(engine.base) is engine.base
        assert engine.world1_grads is None
        assert calls == ["layers", "wrapped"]
    elif scenario == "partial":
        with pytest.raises(RuntimeError, match="incomplete Chalk"):
            engine._build_module()
        assert calls == ["apply"]
    else:
        assert engine._build_module() is engine.base
        assert engine._chalk_active == (scenario == "ready")
        if scenario == "ready":
            assert calls == ["apply"]
        else:
            assert engine._build_fsdp_module(engine.base) is engine.base
            assert engine.world1_grads is None
            assert calls == ["wrapped"]
