"""Retained Modal GPU implementation, registered only in modal/all provider modes."""

import os
import re

from flash.serving.app.gpu_snapshot import SNAPSHOT_ENGINE_ENVIRONMENT
from flash.serving.lambda_cloud.profiles import engine_profile
from flash.serving.src.engine.lora_engine import _LoraEngineImpl

# Modal's "A10G" pool hands out cards that report either "NVIDIA A10" or "NVIDIA A10G" (same
# sm86 die, 24 GB). Matching only "A10" crash-looped every container that landed on an "A10G"
# card ("unapproved GPU"), and Modal retried with backoff: 9 failed starts (~2.5 min) before one
# 0.8B request on 2026-12-12.
_DEVICE_NAME_PATTERNS = {"A10G": r"\bA10G?\b"}


def selected_gpu(options, name, memory_bytes, count):
    """Verify the scheduler's actual card before choosing hardware-specific FP8 settings."""
    minimum_gib = {"A10G": 22, "L40S": 44, "A100-80GB": 75, "H100": 75, "H200": 130}
    for gpu in options:
        pattern = _DEVICE_NAME_PATTERNS.get(gpu, rf"\b{gpu.split('-')[0]}\b")
        if (
            count == 1
            and re.search(pattern, name, re.IGNORECASE)
            and memory_bytes >= minimum_gib[gpu] * 2**30
        ):
            return gpu
    raise RuntimeError(f"Modal allocated an unapproved GPU for {options}: {name}")


def _per_gpu_cache(variable, default, gpu):
    root = os.environ.get(variable, default)
    os.environ[variable] = f"{root}/{gpu}"


class HostedModalEngine(_LoraEngineImpl):
    def _prepare_hardware(self):
        import torch

        self.pinned_gpu = selected_gpu(
            self.pinned_gpu,
            torch.cuda.get_device_name(0),
            torch.cuda.get_device_properties(0).total_memory,
            torch.cuda.device_count(),
        )
        # AOT artifacts can encode hardware-specific quantization kernels.
        _per_gpu_cache("VLLM_CACHE_ROOT", "/vol/hosting-cache/vllm", self.pinned_gpu)
        # Triton JIT binaries and autotune timings (see modal_app's image env). Triton's own keys
        # include the target arch; the per-card split just keeps each tier's directory small.
        # EngineCore is spawned after this point, so it inherits the per-card path.
        _per_gpu_cache("TRITON_CACHE_DIR", "/vol/hosting-cache/triton", self.pinned_gpu)
        gpu = "A10" if self.pinned_gpu == "A10G" else self.pinned_gpu
        self.engine_overrides = engine_profile(self.base_model, gpu)

    async def _load(self):
        self._prepare_hardware()
        await super()._load()

    async def _load_for_snapshot(self):
        self._prepare_hardware()
        # EngineCore is spawned by the boot below and inherits these (see gpu_snapshot).
        os.environ.update(SNAPSHOT_ENGINE_ENVIRONMENT)
        # vLLM binds its ZMQ IPC sockets inside this directory but never creates it.
        os.makedirs(SNAPSHOT_ENGINE_ENVIRONMENT["VLLM_RPC_BASE_PATH"], exist_ok=True)
        await super()._load_for_snapshot()
