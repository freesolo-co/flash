"""The H100 cache must survive the ordinary builder's export and fresh replay."""

import importlib.util
import json
import shutil
import sys
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock

import pytest

from flash.engine.worker.runtime import chalk_image, chalk_warmup, kernel_warmup


@pytest.mark.parametrize(("arch", "rc"), [("9.0", 0), ("9.0", 1), ("8.9", 0), ("10.0", 0)])
@pytest.mark.parametrize("replay", [False, True])
def test_image_build_invokes_chalk_only_after_successful_hopper_bake(
    monkeypatch, tmp_path, arch, rc, replay
):
    argv = ["warmup", "--arch", arch, "--out", str(tmp_path)]
    if replay:
        argv.append("--verify-cache")
    monkeypatch.setattr(sys, "argv", argv)
    ordinary = Mock(return_value=rc)
    chalk = Mock()
    monkeypatch.setattr(kernel_warmup, "warmup", ordinary)
    monkeypatch.setattr(chalk_image, "warm_image", chalk)
    assert kernel_warmup.main() == rc
    ordinary.assert_called_once_with(out_dir=str(tmp_path), arch=arch, verify_cache=replay)
    if arch == "9.0" and not rc:
        chalk.assert_called_once_with(tmp_path, verify_cache=replay)
    else:
        chalk.assert_not_called()


def _verify(out, source_root=None):
    spec = importlib.util.spec_from_file_location(
        "bake", Path(__file__).parents[1] / "docker/bake_kernel_cache.py"
    )
    bake = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bake)
    return bake._verify(str(out), "sm90", source_root)


@pytest.mark.parametrize("drift", [False, True])
def test_image_requires_same_stack_after_export(monkeypatch, tmp_path, drift):
    hf = Mock()
    monkeypatch.setitem(sys.modules, "huggingface_hub", hf)
    out = tmp_path / "kernelcache"
    stock = out / "triton" / "stock.cubin"
    stock.parent.mkdir(parents=True)
    stock.write_bytes(b"stock")
    (out / "mega_cache.json").write_text('{"sm":"sm90"}')
    (out / "cache_validation.json").write_text(
        json.dumps({"first_exit_code": 0, "reload_exit_code": 0, "exported_cache_replayed": True})
    )
    (out / "cache_reload.json").write_text(
        json.dumps(
            {
                "cached_groups_compilation_forbidden": True,
                "cached_groups": ["flash_attn", "fla_gdn"],
                "startup_jit_groups": ["flashinfer_gdn"],
                "compile_attempts": 0,
                "passed": True,
            }
        )
    )
    assert _verify(out) == 1

    legacy = tmp_path / "legacy/flash/engine/worker/runtime"
    legacy.mkdir(parents=True)
    (legacy / "kernel_warmup.py").touch()
    assert _verify(out, tmp_path / "legacy") == 0
    worker_dir = Path(chalk_warmup.__file__).parents[1]

    def worker(root, scratch, *, reload):
        assert root == out
        assert stock.read_bytes() == b"stock"
        kernel = root / "triton" / "chalk.cubin"
        if not reload:
            kernel.write_bytes(b"chalk")
        assert kernel.read_bytes() == b"chalk"
        return {
            "identity": {
                "model": chalk_warmup.MODEL,
                "revision": chalk_warmup.REVISION,
                "sm": "sm90",
                "warmup_sha256": sha256(Path(chalk_warmup.__file__).read_bytes()).hexdigest(),
                "selection_sha256": sha256(
                    (worker_dir / "train/core/child/kernels.py").read_bytes()
                ).hexdigest(),
                "stack": int(reload and drift),
            },
            "compiles": 0 if reload else 123,
            "engaged": chalk_warmup.EXPECTED,
        }

    monkeypatch.setattr(chalk_warmup, "_run", worker)
    chalk_image.warm_image(out, verify_cache=False)
    assert _verify(out) == 1
    shutil.copytree(out, tmp_path / "exported")
    shutil.rmtree(out)
    (tmp_path / "exported").rename(out)
    if drift:
        with pytest.raises(RuntimeError, match="identity changed"):
            chalk_image.warm_image(out, verify_cache=True)
        assert _verify(out) == 1
    else:
        chalk_image.warm_image(out, verify_cache=True)
        assert _verify(out) == 0
        receipt = out / "chalk.json"
        proof = json.loads(receipt.read_text())
        for key, bad in [
            ("identity", {**proof["identity"], "warmup_sha256": "stale"}),
            ("engaged", []),
            ("compiles", 0),
            ("reload_compiles", 1),
            ("reload_compiles", False),
        ]:
            receipt.write_text(json.dumps({**proof, key: bad}))
            assert _verify(out) == 1
    hf.hf_hub_download.assert_called_once_with(
        chalk_warmup.MODEL, "config.json", revision=chalk_warmup.REVISION, token=False
    )
