"""Retained Modal GPU implementation, registered only in modal/all provider modes."""

import os
import re

from flash.serving.lambda_cloud.profiles import engine_profile
from flash.serving.src.engine.lora_engine import _LoraEngineImpl

# Modal's "A10G" pool hands out cards that report either "NVIDIA A10" or "NVIDIA A10G" (same
# sm86 die, 24 GB). Matching only "A10" crash-looped every container that landed on an "A10G"
# card ("unapproved GPU"), and Modal retried with backoff: 9 failed starts (~2.5 min) before one
# 0.8B request on 2026-12-12.
_DEVICE_NAME_PATTERNS = {"A10G": r"\bA10G?\b"}

# Engines booted from a Modal CPU+GPU memory snapshot (alpha; single-GPU tiers only). Add a model
# only after a live restore canary on its tiers. Dev canary, 2026-12-16 (restores, failed requests,
# median first completion after a restore vs a cold boot without a snapshot):
#   0.8B       18 restores, 0 failed, 5.5 s (A10G; adapter traffic included)
#   0.8B Base  16 restores, 0 failed, 4.9 s (A10G)
#   4B         19 restores, 0 failed, 6.4 s (A10G)
#   9B         15 restores, 0 failed, 8.6 s (L40S; adapter traffic included)
#   9B Base    52 restores, 0 failed, 9.7-11 s (L40S, A100-80GB; adapter traffic included)
#   35B-A3B    17 restores, 0 failed, 32 s (H200), vs 340-390 s
# Qwen3.8-27B is never canaried and stays off.
GPU_SNAPSHOT_BASE_MODELS = frozenset(
    {
        "Qwen/Qwen3.5-0.8B",
        "Qwen/Qwen3.5-0.8B-Base",
        "Qwen/Qwen3.5-4B",
        "Qwen/Qwen3.5-9B",
        "Qwen/Qwen3.5-9B-Base",
        "Qwen/Qwen3.6-35B-A3B",
    }
)
# Inherited by EngineCore. A restore may change the routable IP but not loopback, the ZMQ IPC path
# stays fixed, and inductor's compile subprocesses are a documented snapshot failure source.
SNAPSHOT_ENGINE_ENVIRONMENT = {
    "VLLM_HOST_IP": "127.0.0.1",
    "VLLM_RPC_BASE_PATH": "/tmp/flash-vllm-rpc",
    "TORCHINDUCTOR_COMPILE_THREADS": "1",
}


def selected_gpu(options, name, memory_bytes, count):
    """Verify the scheduler's actual card before choosing hardware-specific FP8 settings."""
    minimum_gib = {"A10G": 22, "L40S": 44, "A100-80GB": 75, "H200": 130}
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
    async def _load(self, *, snapshot=False):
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
        # fastsafetensors loaded weights fastest from the Volume (PR #2106); a catalog
        # "load_format" (e.g. "auto") opts a model out. Not for a snapshot boot: under sleep mode's
        # cumem allocator it ran out of memory on every card in the dev canary (2026-12-16), and a
        # restore loads no weights at all.
        self.engine_overrides = {
            "load_format": "auto" if snapshot else "fastsafetensors",
            **engine_profile(self.base_model, gpu),
        }
        if snapshot:
            os.environ.update(SNAPSHOT_ENGINE_ENVIRONMENT)
            # vLLM binds its IPC sockets in this directory but never creates it.
            os.makedirs(SNAPSHOT_ENGINE_ENVIRONMENT["VLLM_RPC_BASE_PATH"], exist_ok=True)
        await super()._load(snapshot=snapshot)
