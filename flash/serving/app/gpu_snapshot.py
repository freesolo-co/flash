"""Modal CPU+GPU memory snapshots for serving engines (re-exported by modal_app).

Modal can checkpoint a container after its ``@modal.enter(snap=True)`` hooks, including GPU memory
(https://modal.com/blog/gpu-mem-snapshots, alpha), and restore later cold starts from it instead of
re-running interpreter import, weight load, torch.compile, CUDA-graph capture and warmup.

Lifecycle when a model is listed in ``GPU_SNAPSHOT_BASE_MODELS``:

- ``snap=True``: pick the card, boot vLLM with ``enable_sleep_mode`` (plus the
  ``snapshot_worker`` extension that lets vLLM 0.23 wake a hybrid GDN KV cache), run the normal
  startup warmup (compile + CUDA graphs + kernel autotune land in the snapshot), then
  ``sleep(level=1)``: weights move to host memory and the KV cache is released, so neither stale KV
  nor a full card is captured.
- ``snap=False`` (runs after every restore, and right after the snapshot is first taken): close
  pooled HTTP sessions, rebuild every per-replica object (replica id, settings from the restored
  environment, adapter registry, locks, LoRA entries, prompt cache), ``wake_up()`` (re-allocates and
  zeroes the KV cache, resets FP8 KV scales), prove one greedy token, then start the liveness monitor
  and the restore probation (``restore_guard``: until its first generation finishes, a replica that
  gets no input or whose engine stalls exits so Modal starts a fresh container).

No adapter is ever loaded before the snapshot: warmup uses the base model only, so a restore holds no
tenant state. A redeploy (new code or config) re-snapshots on the next cold starts; if a GPU restore
fails, Modal's runtime retries the container without the snapshot.
"""

from typing import Any

# Base models whose Modal engines snapshot. Only single-GPU engines qualify (Modal: multi-GPU
# snapshots are "generally incompatible"). Each entry needs a live restore canary on its tiers.
# 9B Base, 2026-12-16. Isolated bench (scripts/benchmark_gpu_snapshot.py): a restore cut cold start
# to first completion from 121-136 s to 11-14 s on H100 and from 120-147 s to 12-16 s on L40S, with
# base greedy tokens and logprobs bit-identical to the same engine booted without a snapshot; 2 of
# ~20 restores misbehaved (an L40S restore died in Modal's runtime with "futex facility returned an
# unexpected error code" and fell back to a 585 s boot; an H100 replica woke but held its request,
# which restore_guard now bounds). Dev-deployment canary through the dev router (8 concurrent base +
# real-adapter requests per cold start): 42 restores on L40S and A100-80GB, 0 failed requests,
# first completion median 9.7 s (max 26.6 s). The first cold start per GPU type after a deploy takes
# the snapshot (176-459 s), and Modal re-took one on 2 of 44 later placements (188 s, 252 s).
GPU_SNAPSHOT_BASE_MODELS: frozenset[str] = frozenset({"Qwen/Qwen3.5-9B-Base"})

# Set in the engine process before vLLM spawns EngineCore, so both processes inherit them.
SNAPSHOT_ENGINE_ENVIRONMENT: dict[str, str] = {
    # UniProcExecutor binds torch.distributed's init socket to get_ip(); the container's routable
    # address can differ after a restore, loopback cannot.
    "VLLM_HOST_IP": "127.0.0.1",
    # The ZMQ IPC sockets between this process and EngineCore live here; keep the path fixed.
    "VLLM_RPC_BASE_PATH": "/tmp/flash-vllm-rpc",
    # Inductor's compile worker pool is a set of subprocesses that Modal documents as a snapshot
    # failure source; compile in-process (cache hits make this nearly free after the first boot).
    "TORCHINDUCTOR_COMPILE_THREADS": "1",
}


def gpu_snapshot_enabled(base_model: str) -> bool:
    """Whether ``base_model``'s Modal engine class boots from a CPU+GPU memory snapshot."""
    return base_model in GPU_SNAPSHOT_BASE_MODELS


def snapshot_class_options(enabled: bool) -> dict[str, Any]:
    """Extra ``app.cls`` options for a snapshotting engine class (none when disabled)."""
    if not enabled:
        return {}
    return {
        "enable_memory_snapshot": True,
        "experimental_options": {"enable_gpu_snapshot": True},
    }
