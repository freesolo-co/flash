"""Optional offline H100 bake; never part of the ordinary worker image or cache.

Run with the pinned training interpreter: ``python -m flash.engine.worker.runtime.chalk_warmup
--out NEW_DIRECTORY``. Requires the cached 9B Base config, not weights. Only the raw backend
subdirectories are for reuse. Keep the output at its final absolute path: Triton 3.6 stores
absolute paths in group manifests. chalk.json records the stack and fresh-process replay proof.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

from flash.engine.worker.runtime.kernel_warmup import KERNEL_CACHE_ENV_SUBDIRS

MODEL = "Qwen/Qwen3.5-9B-Base"
REVISION = "68c46c4b3498877f3ef123c856ecfde50c39f404"
EXPECTED = [
    "attn_varlen",
    "fused_logprob_head",
    "gdn_glue_triton",
    "lora_fold",
    "lora_group",
    "mlp_lora",
    "recompute_split",
    "rmsnorm",
    "rope",
    "swiglu",
    "trainable_attn_epilogue",
]


def _identity(torch, stack, kernels) -> dict:
    cuda = torch.cuda
    if (
        cuda.device_count() != 1
        or cuda.get_device_capability(0) != (9, 0)
        or "H100" not in cuda.get_device_name(0)
    ):
        raise RuntimeError("Chalk warmup requires exactly one H100")
    if not stack.available():
        raise RuntimeError("pinned Chalk training wheels unavailable")
    packages = ("triton", "verl", "flash-linear-attention", "flash-attn", "transformers", "peft")
    return {
        "model": MODEL,
        "revision": REVISION,
        "gpu": cuda.get_device_name(0),
        "sm": "sm90",
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "packages": {name: version(name) for name in packages},
        "wheels": dict(stack.WHEELS),
        "selection_sha256": hashlib.sha256(Path(kernels.__file__).read_bytes()).hexdigest(),
        "warmup_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def _batches(torch, vocab: int):
    # Triton specializes on divisibility by 16. Exercise both totals and both position layouts.
    for mrope in (False, True):
        for lengths in ((1000, 1500, 1596), (997, 1203, 1801)):
            total = sum(lengths)
            generator = torch.Generator().manual_seed(total)
            ids = torch.randint(16, vocab - 16, (1, total), generator=generator).cuda()
            positions = torch.cat([torch.arange(n) for n in lengths]).cuda()
            cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.long)
            yield {
                "input_ids": ids,
                "position_ids": positions.expand(4, 1, total).contiguous()
                if mrope
                else positions[None],
                "attention_mask": None,
                "cu_seqlens": cu.cuda(),
                "cu_seqlens_cpu": cu,
                "temperature": 1.0,
                "return_dict": True,
                "shift_labels": torch.roll(ids, shifts=-1, dims=1),
                "use_cache": False,
            }


def _exercise(torch, model, inputs) -> None:
    model.train()
    log_probs = model(**inputs).log_probs.float()
    loss = -log_probs.mean()
    if not torch.isfinite(loss) or not torch.isfinite(log_probs).all():
        raise RuntimeError("nonfinite training logprobs or loss")
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    if not grads or not torch.stack([torch.isfinite(g).all() for g in grads]).all():
        raise RuntimeError("missing or nonfinite training gradients")
    model.zero_grad(set_to_none=True)
    model.eval()
    with torch.no_grad():
        if not torch.isfinite(model(**inputs).log_probs).all():
            raise RuntimeError("nonfinite evaluation logprobs")


def _config(auto_config):
    from flash.core.catalog import MODELS

    if MODELS[MODEL].managed_revision != REVISION:
        raise RuntimeError("9B Base catalog revision changed")
    config = auto_config.from_pretrained(
        MODEL, revision=REVISION, local_files_only=True, trust_remote_code=False, token=False
    )
    if config.model_type != "qwen3_5" or getattr(config, "_commit_hash", None) != REVISION:
        raise RuntimeError("expected the pinned Qwen3.5-9B-Base snapshot")
    return config


def _warm(torch, kernels) -> list[str]:
    import transformers
    from peft import LoraConfig, get_peft_model
    from verl.models.transformers.monkey_patch import apply_monkey_patch

    from flash.adapters.fused_experts import lora_target_parameters
    from flash.core.catalog import MODELS
    from flash.engine.worker.train.core.child.model import resolve_text_lora_target_modules

    config = _config(transformers.AutoConfig)
    text = config.get_text_config()
    text.layer_types = text.layer_types[:4]
    text.num_hidden_layers = 4
    config.vision_config.depth = 1
    with torch.device("cuda"):
        model = transformers.AutoModelForImageTextToText.from_config(
            config, dtype=torch.bfloat16, attn_implementation="flash_attention_2"
        )
    model.config.use_cache = False
    apply_monkey_patch(
        model=model, use_remove_padding=True, use_fused_kernels=True, fused_kernels_backend="triton"
    )
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    active = kernels.engaged(kernels.install_chalk(model))
    if active != EXPECTED:
        raise RuntimeError(f"unexpected Chalk engagement: {active}")
    model = get_peft_model(
        model,
        LoraConfig(
            r=32,
            lora_alpha=64,
            target_modules=resolve_text_lora_target_modules(
                model, MODELS[MODEL].lora_language_prefix
            ),
            target_parameters=lora_target_parameters(MODEL),
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    for inputs in _batches(torch, int(text.vocab_size)):
        _exercise(torch, model, inputs)
    torch.cuda.synchronize()
    return active


def _worker() -> None:
    import torch
    from triton.compiler.compiler import ASTSource

    from flash.engine.worker.train.core.child import chalk_stack, kernels

    # Count actual Triton AST lowering, not cache lookups. Cover installation and both passes.
    make_ir = ASTSource.make_ir
    compiles = 0

    def counted(self, *args, **kwargs):
        nonlocal compiles
        compiles += 1
        return make_ir(self, *args, **kwargs)

    ASTSource.make_ir = counted
    try:
        identity = _identity(torch, chalk_stack, kernels)
        active = _warm(torch, kernels)
    finally:
        ASTSource.make_ir = make_ir
    result = {"identity": identity, "engaged": active, "compiles": compiles}
    Path(sys.argv[1]).write_text(json.dumps(result))


def _run(cache: Path, scratch: Path, *, reload: bool) -> dict:
    scratch.mkdir()
    env = os.environ.copy()
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        env.pop(key, None)
    env.setdefault(
        "HF_HOME", str(Path(env.get("XDG_CACHE_HOME", "~/.cache")).expanduser() / "huggingface")
    )
    env.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        CUDA_CACHE_PATH=str(scratch / "cuda"),
        XDG_CACHE_HOME=str(scratch / "xdg"),
    )
    for name, subdir in KERNEL_CACHE_ENV_SUBDIRS.items():
        (cache / subdir).mkdir(exist_ok=True)
        env[name] = str(cache / subdir)
    record = scratch / "result.json"
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "from flash.engine.worker.runtime.chalk_warmup import _worker; _worker()",
            str(record),
        ],
        env=env,
        check=True,
        timeout=120 if reload else 360,
    )
    result = json.loads(record.read_text())
    if result["engaged"] != EXPECTED:
        raise RuntimeError("incomplete Chalk warmup record")
    count = result["compiles"]
    if type(count) is not int or (count != 0 if reload else count <= 0):
        raise RuntimeError(f"unexpected Triton compile count: {count} (reload={reload})")
    return result


def _relocate_groups(tree: Path, builder: Path, destination: Path) -> None:
    # Triton 3.6 FileCacheManager.get_group drops children whose absolute paths
    # no longer exist. Rewrite just this bake's local, same-directory artifacts.
    for group in (tree / "triton").rglob("__grp__*.json"):
        directory = group.parent.relative_to(tree)
        record = json.loads(group.read_text())
        children = record["child_paths"]
        for name, original in children.items():
            if (
                Path(name).name != name
                or original != str(builder / directory / name)
                or not (group.parent / name).is_file()
            ):
                raise RuntimeError("invalid Triton cache group member")
            children[name] = str(destination / directory / name)
        group.write_text(json.dumps(record))


def bake(out: Path) -> None:
    out = out.absolute()
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp)
        build = root / "build"
        build.mkdir()
        cold = _run(build, root / "cold", reload=False)
        if not any(p.is_file() and p.stat().st_size for p in (build / "triton").rglob("*.cubin")):
            raise RuntimeError("no Triton cubins produced")
        # Invalidate any absolute paths back into the builder before replaying a disposable copy.
        cache = build.rename(root / "cache")
        verify = shutil.copytree(cache, root / "verify")
        _relocate_groups(verify, build, verify)
        replay = _run(verify, root / "reload", reload=True)
        if cold["identity"] != replay["identity"]:
            raise RuntimeError("cache identity changed on reload")
        _relocate_groups(cache, build, out)
        proof = {**cold, "reload_compiles": replay["compiles"]}
        (cache / "chalk.json").write_text(json.dumps(proof, sort_keys=True) + "\n")
        cache.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    bake(parser.parse_args().out)
