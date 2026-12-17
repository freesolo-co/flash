"""vLLM worker extension for engines that sleep before a Modal memory snapshot.

vLLM 0.23's ``wake_up`` re-zeroes the KV cache through ``GPUModelRunner.init_fp8_kv_scales``, which
assumes every ``kv_caches`` entry is one tensor. Qwen3.5's Gated DeltaNet layers keep a list of
state tensors per layer, so with the FP8 KV cache every wake failed with
``'list' object has no attribute 'zero_'`` (9B Base, H100, 2026-12-16). The extension runs inside
EngineCore (``worker_extension_cls``) and wraps that one method on the live runner instance so it
sees a flat tensor list; vLLM's own zeroing and FP8 scale reset then run unchanged.
"""

from collections.abc import Iterator
from typing import Any

WORKER_EXTENSION = "flash.serving.src.engine.snapshot_worker.SnapshotWorkerExtension"
HYBRID_KV_WAKE_RPC = "flash_hybrid_kv_wake"


def flat_cache_tensors(caches: Any) -> Iterator[Any]:
    """Every tensor in a (possibly nested) ``kv_caches`` structure, skipping freed entries."""
    for entry in caches:
        if entry is None:
            continue
        if isinstance(entry, (list, tuple)):
            yield from flat_cache_tensors(entry)
        else:
            yield entry


def wrap_hybrid_kv_wake(runner: Any) -> None:
    """Make ``runner.init_fp8_kv_scales`` iterate a flat view of the hybrid KV cache."""
    original = runner.init_fp8_kv_scales

    def init_fp8_kv_scales() -> None:
        nested = runner.kv_caches
        runner.kv_caches = list(flat_cache_tensors(nested))
        try:
            original()
        finally:
            runner.kv_caches = nested

    runner.init_fp8_kv_scales = init_fp8_kv_scales


class SnapshotWorkerExtension:
    """Mixed into vLLM's GPU worker; method names must not collide with the worker's own."""

    def flash_hybrid_kv_wake(self) -> None:
        wrap_hybrid_kv_wake(self.model_runner)
