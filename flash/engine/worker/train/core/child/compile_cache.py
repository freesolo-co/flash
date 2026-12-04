"""Opt-in persistent vLLM compile cache for the GRPO rollout engine.

vLLM writes its torch.compile artifacts under ``VLLM_CACHE_ROOT/torch_compile_cache/<hash>``; left
unset that is ``~/.cache/vllm`` in an ephemeral container, so every run recompiles. This points it
at ``$FLASH_COMPILE_CACHE_ROOT/vllm/<key>`` when, and only when, that root is set and mounted.

The root must be private to one tenant. Compiled artifacts are executable code, and tenant reward
and environment code runs in the worker container, so a mount every tenant can write -- the shared
``flash-weights`` volume -- would let one tenant plant code another tenant's run executes. That is
why ``providers/_lifecycle/net/worker.weight_cache_env`` keeps JIT caches off it, and why nothing
here falls back to it. Triton and inductor stay on the image-baked kernel cache
(``runtime/kernel_warmup``); redirecting them would discard the baked FA2/GDN kernels.

The key carries model, revision, GPU name and compute capability, and the vllm/torch/triton
versions, so incompatible artifacts never share a directory even though vLLM also hashes its own
config. Every failure leaves vLLM's default (local, ephemeral) cache in place.
"""

from __future__ import annotations

import hashlib
import os
import re

COMPILE_CACHE_ROOT_ENV = "FLASH_COMPILE_CACHE_ROOT"
_VERSIONED_PACKAGES = ("vllm", "torch", "triton")


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-")[:64] or "unknown"


def compile_cache_key(
    *, model: str, revision: str, gpu: str, versions: dict[str, str | None]
) -> str:
    """Readable prefix plus a digest of every field, so truncation can never merge two keys."""
    fields = [model, revision, gpu] + [f"{k}={versions.get(k)}" for k in sorted(versions)]
    digest = hashlib.sha256("\0".join(fields).encode()).hexdigest()[:16]
    return f"{_slug(model)}--{_slug(gpu)}--{digest}"


def _package_versions() -> dict[str, str | None]:
    from importlib import metadata

    versions = {}
    for name in _VERSIONED_PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _gpu_identity() -> str | None:
    """GPU name and compute capability through NVML, which creates no CUDA context."""
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode()
            major, minor = pynvml.nvmlDeviceGetCudaComputeCapability(handle)
            return f"{name}-sm{major}{minor}"
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        return None


def configure_compile_cache(environ=None, *, gpu=None, versions=None) -> str | None:
    """Set ``VLLM_CACHE_ROOT`` to the keyed persistent directory; return it, or None if unused."""
    environ = os.environ if environ is None else environ
    try:
        root = environ.get(COMPILE_CACHE_ROOT_ENV, "").strip()
        model = environ.get("FLASH_CHECKPOINT_MODEL_ID", "").strip()
        if not root or not model or not os.path.isdir(root):
            return None
        gpu = gpu or _gpu_identity()
        if not gpu:
            return None
        key = compile_cache_key(
            model=model,
            revision=environ.get("FLASH_CHECKPOINT_MODEL_REVISION", "").strip(),
            gpu=gpu,
            versions=_package_versions() if versions is None else versions,
        )
        path = os.path.join(root, "vllm", key)
        os.makedirs(path, exist_ok=True)
        environ["VLLM_CACHE_ROOT"] = path
        print(f"[compile-cache] vLLM compile cache at {path}", flush=True)
        return path
    except Exception as error:
        print(f"[compile-cache] disabled ({type(error).__name__}); using local cache", flush=True)
        return None
