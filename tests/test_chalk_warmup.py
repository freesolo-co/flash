"""Offline contracts for the standalone Chalk cache, independent of the ordinary bake."""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from flash.engine.worker.runtime import chalk_warmup as warm


@pytest.mark.parametrize("name", ["missing.cubin", "../other.cubin", "foreign.cubin"])
def test_relocation_rejects_unknown_members(tmp_path, name):
    old = tmp_path / "builder"
    cache = tmp_path / "verify"
    d = cache / "triton/key"
    d.mkdir(parents=True)
    (d / "foreign.cubin").touch()
    (d.parent / "other.cubin").touch()
    origin = tmp_path if name == "foreign.cubin" else old
    (d / "__grp__example.json").write_text(
        json.dumps({"child_paths": {name: str(origin / "triton/key" / name)}})
    )
    with pytest.raises(RuntimeError, match="group member"):
        warm._relocate_groups(cache, old, cache)


def test_only_exact_offline_9b_config():
    source = Mock()
    config = source.from_pretrained.return_value
    config.model_type = "qwen3_5"
    config._commit_hash = warm.REVISION
    assert warm._config(source) is config
    source.from_pretrained.assert_called_once_with(
        "Qwen/Qwen3.5-9B-Base",
        revision="68c46c4b3498877f3ef123c856ecfde50c39f404",
        local_files_only=True,
        trust_remote_code=False,
        token=False,
    )
    for key, wrong in (("model_type", "qwen3_5_moe"), ("_commit_hash", "main")):
        original = getattr(config, key)
        setattr(config, key, wrong)
        with pytest.raises(RuntimeError, match="snapshot"):
            warm._config(source)
        setattr(config, key, original)


def test_identity_requires_one_h100_pinned_wheels_and_selector(monkeypatch, tmp_path):
    monkeypatch.setattr(warm, "version", lambda name: "1.0")
    torch = Mock(__version__="2.10.0+cu128")
    torch.version.cuda = "12.8"
    cuda = torch.cuda
    cuda.device_count.return_value = 1
    cuda.get_device_capability.return_value = (9, 0)
    cuda.get_device_name.return_value = "NVIDIA H100 80GB HBM3"
    stack = Mock(WHEELS={"freesolo-chalk": "a" * 64, "flash-attn-3": "b" * 64})
    stack.available.return_value = True
    selector = tmp_path / "kernels.py"
    selector.write_text("first")
    kernels = SimpleNamespace(__file__=selector)
    before = warm._identity(torch, stack, kernels)
    assert before["model"] == warm.MODEL
    assert before["revision"] == warm.REVISION
    selector.write_text("second")
    after = warm._identity(torch, stack, kernels)
    assert before["selection_sha256"] != after["selection_sha256"]
    stack.WHEELS["flash-attn-3"] = "c" * 64
    assert warm._identity(torch, stack, kernels) != after
    for method, wrong in (
        (cuda.device_count, 2),
        (cuda.get_device_capability, (8, 9)),
        (cuda.get_device_name, "NVIDIA H200"),
        (stack.available, False),
    ):
        original = method.return_value
        method.return_value = wrong
        with pytest.raises(RuntimeError, match=r"H100|wheels"):
            warm._identity(torch, stack, kernels)
        method.return_value = original


def test_packed_shapes_and_finite_training_and_eval(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.Tensor, "cuda", lambda t: t)
    batches = list(warm._batches(torch, 100))
    assert [tuple(b["position_ids"].shape) for b in batches] == [
        (1, 4096),
        (1, 4001),
        (4, 1, 4096),
        (4, 1, 4001),
    ]
    for batch in batches:
        assert batch["cu_seqlens_cpu"][-1] == batch["input_ids"].shape[1]
    weight = torch.nn.Parameter(torch.tensor(1.0))
    model = Mock()
    model.parameters.return_value = [weight]
    model.return_value.log_probs = weight
    warm._exercise(torch, model, {})
    model.zero_grad.assert_called_once_with(set_to_none=True)
    model.eval.assert_called_once_with()
    model.return_value.log_probs = weight * float("nan")
    with pytest.raises(RuntimeError, match="training logprobs"):
        warm._exercise(torch, model, {})
    model.side_effect = [
        SimpleNamespace(log_probs=weight),
        SimpleNamespace(log_probs=weight * float("inf")),
    ]
    with pytest.raises(RuntimeError, match="evaluation logprobs"):
        warm._exercise(torch, model, {})
    model.side_effect = None
    model.return_value.log_probs = weight
    weight.register_hook(lambda grad: grad * float("nan"))
    with pytest.raises(RuntimeError, match="gradients"):
        warm._exercise(torch, model, {})


@pytest.mark.parametrize(
    "fault", [None, "empty", "no-cold", "recompile", "boolean", "drift", "partial"]
)
def test_isolated_cold_and_fresh_reload_only_publish_verified_cache(monkeypatch, tmp_path, fault):
    out = tmp_path / "dest"
    monkeypatch.setenv("TRITON_CACHE_DIR", "unrelated")
    monkeypatch.setenv("HF_TOKEN", "must-not-inherit")
    calls = []

    def run(cmd, *, env, check, timeout):
        assert check
        assert cmd[0] == sys.executable
        assert "_worker()" in cmd[-2]
        assert env["HF_HUB_OFFLINE"] == env["TRANSFORMERS_OFFLINE"] == "1"
        assert "HF_TOKEN" not in env
        triton = Path(env["TRITON_CACHE_DIR"])
        artifact = triton / "example.cubin"
        group = triton / "__grp__example.json"
        record = {"child_paths": {artifact.name: str(artifact)}}
        reload = bool(calls)
        if reload:
            assert timeout == 120
            assert not Path(calls[0]["TRITON_CACHE_DIR"]).exists()
            for key in (*warm.KERNEL_CACHE_ENV_SUBDIRS, "CUDA_CACHE_PATH", "XDG_CACHE_HOME"):
                assert env[key] != calls[0][key]
            assert json.loads(group.read_text()) == record
            assert artifact.read_bytes() == b"cold"
            artifact.write_bytes(b"reload")
        else:
            assert timeout == 360
            assert not artifact.exists()
            if fault != "empty":
                artifact.write_bytes(b"cold")
                group.write_text(json.dumps(record))
        calls.append(env)
        report = {
            "identity": {"sm": "sm90"},
            "engaged": warm.EXPECTED,
            "compiles": 0 if reload else 218,
        }
        if not reload and fault == "no-cold":
            report["compiles"] = 0
        if reload:
            if fault == "drift":
                report["identity"] = {"sm": "sm89"}
            if fault == "partial":
                report["engaged"] = warm.EXPECTED[:-1]
            if fault in {"recompile", "boolean"}:
                report["compiles"] = 1 if fault == "recompile" else False
        Path(cmd[-1]).write_text(json.dumps(report))

    monkeypatch.setattr(warm.subprocess, "run", run)
    if fault is not None:
        with pytest.raises(RuntimeError, match=r"cubins|compile count|identity|incomplete"):
            warm.bake(out)
        assert not out.exists()
        return
    warm.bake(out)
    proof = json.loads((out / "chalk.json").read_text())
    assert len(calls) == 2
    assert len(proof["engaged"]) == 11
    assert proof["compiles"] == 218
    assert proof["reload_compiles"] == 0
    group = json.loads((out / "triton/__grp__example.json").read_text())
    assert group["child_paths"] == {"example.cubin": str(out / "triton/example.cubin")}
    assert (out / "triton/example.cubin").read_bytes() == b"cold"
    assert os.environ["TRITON_CACHE_DIR"] == "unrelated"
    with pytest.raises(FileExistsError):
        warm.bake(out)
