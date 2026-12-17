"""Hosted serving on Modal: on-demand GPU engines only.

The public router, Lambda fleet control and DeepSeek pool scaling run on the Azure serving host
(``flash.serving.vm``), which calls these ``*_ModalGPU`` engine classes as its Modal fallback.
"""

import os
from pathlib import Path
from typing import Any

import modal

from flash.serving.app.rollout import model_engine_name
from flash.serving.app.timeouts import (
    REQUEST_TIMEOUT_SECONDS,
    STARTUP_TIMEOUT_SECONDS,
)

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - only relevant for global modal installs
    load_dotenv = None


SERVING_DIR = Path(__file__).resolve().parent
# flash/serving/app/ -> flash/serving/ -> flash/ -> repo root. the app used to sit one level below
# its repo root; after the moves it is three, so walking up too few parents would look for .env
# inside the flash package and load nothing, leaving a production deploy silently unconfigured.
REPO_DIR = SERVING_DIR.parent.parent.parent

# deployment identity is resolved before dotenv so development can never inherit production wiring.
# modal.is_local() is true in remote child processes too, so the remote marker must also be absent.
_validate_deploy_wiring = modal.is_local() and os.environ.get("MODAL_IS_REMOTE") != "1"
_ALLOWED_SERVING_DEPLOYMENT_MODES = frozenset({"production", "development"})
_requested_deployment_mode = os.environ.get("SERVING_DEPLOYMENT_MODE", "").strip()
SERVING_DEPLOYMENT_MODE = _requested_deployment_mode or "production"
MODAL_ENVIRONMENT = str(modal.config.config.get("environment") or "").strip()
if _validate_deploy_wiring:
    if SERVING_DEPLOYMENT_MODE not in _ALLOWED_SERVING_DEPLOYMENT_MODES:
        raise ValueError(
            "SERVING_DEPLOYMENT_MODE must be 'production' or 'development', "
            f"not {SERVING_DEPLOYMENT_MODE!r}"
        )
    if SERVING_DEPLOYMENT_MODE == "development" and MODAL_ENVIRONMENT != "dev":
        raise ValueError("development serving must target Modal environment 'dev'")
    if SERVING_DEPLOYMENT_MODE == "production" and MODAL_ENVIRONMENT == "dev":
        raise ValueError("production serving must not target Modal environment 'dev'")
    if load_dotenv is not None and SERVING_DEPLOYMENT_MODE == "production":
        load_dotenv(REPO_DIR / ".env")

APP_NAME = "freesolo-lora-serving"  # hardcoded; no deploy-time knob
if _validate_deploy_wiring and SERVING_DEPLOYMENT_MODE == "development":
    missing = [] if os.environ.get("HF_TOKEN", "").strip() else ["HF_TOKEN"]
    if not os.environ.get("FLASH_ARTIFACT_BLOB_SAS_URL", "").strip():
        missing.extend(
            name
            for name in (
                "FLASH_ARTIFACT_BLOB_ACCOUNT_URL",
                "FLASH_ARTIFACT_BLOB_CONTAINER",
                "AZURE_TENANT_ID",
                "AZURE_CLIENT_ID",
                "AZURE_CLIENT_SECRET",
            )
            if not os.environ.get(name, "").strip()
        )
    if missing:
        raise ValueError(
            "development serving requires explicit environment wiring: " + ", ".join(missing)
        )
HF_CACHE_VOLUME_NAME = "freesolo-lora-serving-hf-cache"
HOSTING_CACHE_MOUNT = "/vol/hosting-cache"


# ── Autoscaling / container config: HARDCODED (no deploy-time knobs) ──────────────────────────────
# Like src/settings.py, these are plain constants, not env vars — a config either exists here or it
# doesn't; there is nothing to tune at deploy time. Every value is the proven default. (The wiring
# below — HF/internal key, backend + Supabase URLs — stays env-configured because it is per-deploy
# credentials, not tuning.)
from flash.serving.app.gpu_tiers import (  # noqa: E402, F401  (re-exported)
    SCALEDOWN_WINDOW_SECONDS_BY_GPU,
    SUPPORTED_GPUS,
    scaledown_window_for,
)

# A spare GPU per active model doubles the allocation for lightly loaded pools, then
# remains billable through the 35-minute idle window. Scale GPUs from actual demand.
ENGINE_BUFFER_CONTAINERS = 0
# Ceiling for engines without a sequence cap; Qwen engines use their own max_num_seqs.
MAX_INPUTS = 64
TARGET_INPUTS = max(1, MAX_INPUTS * 3 // 4)
# engines enable trust_remote_code, so their secret uses an allowlist: future credentials
# default to staying router-only. engines hydrate adapter state per request from the router-forwarded
# record; HF_TOKEN reads upstream weights. Azure uses a read-only container SAS or a
# dedicated service principal with Blob Data Reader scoped only to this artifact container.
_ENGINE_SECRET_NAMES = (
    "HF_TOKEN",
    "FLASH_ARTIFACT_BLOB_SAS_URL",
    "FLASH_ARTIFACT_BLOB_ACCOUNT_URL",
    "FLASH_ARTIFACT_BLOB_CONTAINER",
    "AZURE_TENANT_ID",
    "AZURE_CLIENT_ID",
    "AZURE_CLIENT_SECRET",
)


def _secret_from(values: dict[str, str]) -> modal.Secret | None:
    return modal.Secret.from_dict(values) if values else None


def _engine_secret() -> modal.Secret | None:
    return _secret_from(
        {name: value for name in _ENGINE_SECRET_NAMES if (value := os.environ.get(name))}
    )


engine_secret = _engine_secret()
engine_secrets = [engine_secret] if engine_secret is not None else []

image = (
    # cuda 13, not 12.8: `serve-runtime` below pins vllm 0.23.0, which requires torch 2.11.0, whose
    # linux wheels depend on the -cu13 nvidia packages -- and vllm's own `_C` extension links
    # libcudart.so.13. a 12.8 base still deploys clean, because pip resolves the cuda 13 stack
    # regardless; the mismatch only surfaces later as `ImportError: libcudart.so.13` on a rented
    # gpu. `Dockerfile.serve` pairs this same pin with a cuda 13 base and asserts the linkage at
    # build time -- this image resolves the same bounds, so it needs the same pairing.
    modal.Image.from_registry(
        # digest-pinned so modal rebuilds use the exact cuda runtime validated here.
        "nvidia/cuda:13.0.0-devel-ubuntu22.04@sha256:1470d2d7904fac4e5cb3bdfd4993305c46d3ee76deb0213eaaf248e5cf9c7400",
        add_python="3.12",
    )
    .apt_install("build-essential", "git", "ninja-build")
    # the app's own pyproject went away with the move; flash's `serve-runtime` extra now carries the
    # same model-path bounds (vllm pinned exactly, transformers ranged), and `serving` carries the
    # app's own deps. the image resolves from these bounds, NOT uv.lock, so the bounds are the
    # contract -- see the notes on both extras in pyproject.toml.
    .pip_install_from_pyproject(
        str(REPO_DIR / "pyproject.toml"),
        optional_dependencies=["serve-runtime", "serving"],
    )
    # copy the fail-closed repair into the image before running it. this is a build-time source
    # backport, not a runtime hook: it verifies exact vllm 0.23.0 pre/post hashes without importing
    # vllm or torch. a separate pass rejects a successful no-op, then the script is removed.
    .add_local_file(
        str(REPO_DIR / "docker" / "patch_vllm_moe_lora.py"),
        remote_path="/root/patch_vllm_moe_lora.py",
        copy=True,
    )
    .run_commands(
        "python /root/patch_vllm_moe_lora.py && "
        "python /root/patch_vllm_moe_lora.py --verify && "
        "rm /root/patch_vllm_moe_lora.py"
    )
    # no in-engine kernel-patching hook is installed. under vllm v1 the model runs in a separate
    # enginecore process, so patches applied in this process never reach the model. a prior attempt's
    # extra cuda context and gpu self-tests also stole the post-init slack flashinfer needs for its
    # lazily allocated decode workspace. the build-time repair above runs before either process.
    # no quantization package is needed: fp8 weights and kv are built into vllm. the old bitsandbytes
    # qlora serving path is gone because nothing references it.
    .env(
        {
            "HF_HOME": HOSTING_CACHE_MOUNT,
            "HF_HUB_CACHE": f"{HOSTING_CACHE_MOUNT}/hub",
            "TRANSFORMERS_CACHE": f"{HOSTING_CACHE_MOUNT}/transformers",
            # vLLM's own cache root, on the SAME persistent volume as the weight caches above.
            # It defaults to ~/.cache/vllm (vllm/envs.py), which is ephemeral container storage, so
            # every scale-from-zero re-compiled the model from scratch: vLLM writes its torch.compile
            # artifacts to VLLM_CACHE_ROOT/torch_compile_cache/<hash>/ (vllm/compilation/backends.py),
            # plus modelinfos/ and the GPU p2p cache. With a zero minimum and a 30-minute
            # scaledown window that cost is paid on every cold start — it is the torch.compile +
            # graph-capture portion of the cold boots measured for STARTUP_TIMEOUT_SECONDS.
            # vLLM's own startup benchmark DEFINES a cold start this way (benchmarks/startup.py
            # cold_startup() points VLLM_CACHE_ROOT at a fresh mkdtemp), so leaving it unset on
            # ephemeral storage reproduces that worst case involuntarily.
            # Reuse is safe by construction: the cache directory name is a sha256 over
            # [env_hash, config_hash, code_hash, compiler_hash], so a different vLLM version, engine
            # config, or model code lands in a DIFFERENT directory rather than loading a stale graph.
            # Production and development share HF_CACHE_VOLUME_NAME but Modal environment isolation
            # namespaces the volume, so the two deployments cannot read each other's entries.
            "VLLM_CACHE_ROOT": f"{HOSTING_CACHE_MOUNT}/vllm",
            # FlashInfer derives its JIT workspace from this separate root, not VLLM_CACHE_ROOT.
            # Persist compiled kernels across scale-to-zero restarts, as customer-owned serving does.
            "FLASHINFER_WORKSPACE_BASE": f"{HOSTING_CACHE_MOUNT}/flashinfer",
            # Triton's cache is a third root (default ~/.triton/cache, ephemeral). The Qwen3.5
            # GDN layers run FLA Triton kernels whose first call JIT-compiles and autotunes every
            # config: on A10 that was 62-64 s of "Initial profiling/warmup run" on EVERY 0.8B
            # boot (2026-12-12; ~21 chunk_scaled_dot_kkt_fwd_kernel variants compiled), plus the
            # JIT spikes logged on the first requests. Persist the binaries and, with
            # TRITON_CACHE_AUTOTUNING, the autotune winners; both cache keys include the GPU
            # target, and the engine adds a per-card subdirectory (modal_engine).
            "TRITON_CACHE_DIR": f"{HOSTING_CACHE_MOUNT}/triton",
            "TRITON_CACHE_AUTOTUNING": "1",
            # Disable the HF Xet/CAS checkpoint-download path. It intermittently fails engine init
            # with "CAS Client Error: Format error: I/O error: error decoding response body"
            # (huggingface_hub xet_get inside vLLM download_weights_from_hf) and crash-looped 27B FP8
            # serving boots (2 of 3 attempts). HF_HUB_DISABLE_XET=1 forces the deterministic HTTP
            # downloader; a matched re-serve with it set booted the engine and served cleanly. This
            # supersedes the prior HF_XET_HIGH_PERFORMANCE tuning, which is moot once Xet is disabled.
            "HF_HUB_DISABLE_XET": "1",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            # Expandable segments let the CUDA allocator grow existing allocations rather than
            # fragmenting into many small blocks. Reduces peak VRAM and OOM frequency for
            # multi-LoRA serving where adapter load/unload creates allocation pressure.
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            # Keep DeepGEMM out of the FP8 fused-MoE backend race. The validated 35B path
            # leaves moe_backend unset/auto and lets vLLM select a working FP8-MoE backend; this
            # MoE-only env keeps the image away from the DeepGEMM path that previously crash-looped.
            "VLLM_MOE_USE_DEEP_GEMM": "0",
        }
    )
    # Ship the package under its REAL import path. This used to be
    # `add_local_dir(src, remote_path="/root/src")`, which was correct when the app was its own
    # repo and its modules imported each other as `src.X`. After the move they import each other
    # as `flash.serving.src.X`, and a bare `/root/src` tree cannot satisfy that -- the container
    # would raise `ModuleNotFoundError: No module named 'flash.serving'` on the first engine call,
    # long after `modal deploy` reported success. `add_local_python_source` mounts `flash/` into
    # /root (which is on the container PYTHONPATH), so the in-container import path matches the
    # one the test suite exercises. Only .py files are included, per the method's default `ignore`.
    .add_local_python_source("flash")
)

app = modal.App(APP_NAME, image=image)
hf_cache_volume = modal.Volume.from_name(HF_CACHE_VOLUME_NAME, create_if_missing=True)


# Retain the GPU implementation, registering only the providers selected below.
from flash.serving.app.gpu_snapshot import (  # noqa: E402
    gpu_snapshot_enabled,
    snapshot_class_options,
)
from flash.serving.app.inference_provider import (  # noqa: E402
    capacity_for,
    modal_gpus_for,
)
from flash.serving.app.modal_engine import HostedModalEngine  # noqa: E402
from flash.serving.src.engine.lora_engine import _LoraEngineImpl  # noqa: E402, F401

# ---- One Modal LoraEngine class per GPU tier -----------------------------------------------------
# model_config is a pure-stdlib module (no heavy deps), so importing it at module scope is safe for
# `modal deploy` (which imports modal_app.py locally) — unlike the vllm/transformers imports, which
# stay lazy inside the engine methods.
from flash.serving.src.engine.model_config import (  # noqa: E402
    base_models,
    engine_overrides_for,
)


def _engine_concurrency(base_model: str) -> tuple[int, int]:
    """return Modal input admission aligned with the engine's sequence capacity.

    Fill the qualified sequence capacity before requesting another GPU. A 75% target
    provisioned extra replicas while ordinary n=1 batches still had room. Keep the hard
    request cap at the sequence limit so this does not introduce a hidden vLLM queue.
    n>1 requests still share the same bounded scheduler capacity. Larger sequence caps
    need GPU qualification, especially for the memory-bound 35B MoE. Models without an
    authored cap use the global ceiling.
    """
    configured = engine_overrides_for(base_model).get("max_num_seqs")
    if configured is None:
        return MAX_INPUTS, MAX_INPUTS
    max_inputs = max(1, min(MAX_INPUTS, int(configured)))
    return max_inputs, max_inputs


def engine_class(
    gpu: str | list[str],
    class_name: str,
    *,
    snapshot: bool,
    implementation: type = HostedModalEngine,
) -> type:
    """The undecorated Modal engine class; ``snapshot`` selects its lifecycle hooks.

    A ``snapshot`` class must be decorated with ``snapshot_class_options(True)``: Modal rejects
    ``snap=True`` hooks on a class without ``enable_memory_snapshot``.

    Set the class identity before decorators so Modal can re-import it remotely.
    """

    class _Engine(implementation):
        base_model: str = modal.parameter()

        if snapshot:
            # Runs once per snapshot: boot, warm up and sleep (see gpu_snapshot).
            @modal.enter(snap=True)
            async def load(self) -> None:
                await self._load_for_snapshot()

            # Runs in every container, restored or not, before it admits inputs.
            @modal.enter(snap=False)
            async def restore(self) -> None:
                await self._restore_from_snapshot()

        else:

            @modal.enter()
            async def load(self) -> None:
                await self._load()

        @modal.exit()
        async def shutdown(self) -> None:
            await self._shutdown()

        @modal.method()
        async def register(
            self,
            record_dict: dict[str, Any],
            deployment_generation: str | None = None,
        ) -> dict[str, Any]:
            self._note_input()
            return await self._register(record_dict, deployment_generation)

        @modal.method()
        async def generate(
            self,
            payload_dict: dict[str, Any],
            record_dict: dict[str, Any] | None = None,
            expected_checkpoint: str | None = None,
            generation_id: str | None = None,
        ) -> dict[str, Any]:
            self._note_input()
            return await self._generate(
                payload_dict, record_dict, expected_checkpoint, generation_id
            )

        @modal.method()
        async def stream_generate_call(
            self,
            payload_dict: dict[str, Any],
            record_dict: dict[str, Any] | None,
            expected_checkpoint: str | None,
            generation_id: str,
            dispatch_deadline_unix: float,
            queue_id: str,
            invocation_nonce: str,
        ) -> dict[str, Any]:
            from flash.serving.src.stream_channel.engine import stream_generate_call

            self._note_input()
            # A regular async invocation avoids Modal's generator-output drain on
            # disconnect, which can time out and kill a shared GPU replica.
            return await stream_generate_call(
                self,
                payload_dict,
                record_dict,
                expected_checkpoint,
                generation_id,
                dispatch_deadline_unix,
                queue_id,
                invocation_nonce,
            )

        @modal.method()
        async def unregister(
            self,
            org_id: str,
            model_id: str,
            expected_generation: str | None = None,
        ) -> dict[str, Any]:
            self._note_input()
            return await self._unregister(org_id, model_id, expected_generation)

        @modal.method()
        async def health(self) -> dict[str, Any]:
            self._note_input()
            result = self._health()
            return await result if hasattr(result, "__await__") else result

    _Engine.pinned_gpu = gpu
    # Modal must see the final module-level identity before decoration.
    _Engine.__name__ = class_name
    _Engine.__qualname__ = class_name
    return _Engine


def _build_engine(
    gpu: str | list[str],
    class_name: str,
    max_inputs: int,
    target_inputs: int,
    max_capacity: int = 2,
    snapshot: bool = False,
) -> Any:
    """Register a Modal GPU engine class under a stable model name."""
    _Engine = engine_class(gpu, class_name, snapshot=snapshot)
    globals()[class_name] = _Engine
    resources = {
        "image": image,
        "startup_timeout": STARTUP_TIMEOUT_SECONDS,
        "gpu": gpu,
        "secrets": engine_secrets,
        "volumes": {HOSTING_CACHE_MOUNT: hf_cache_volume},
        **snapshot_class_options(snapshot),
    }
    engine = app.cls(
        **resources,
        region="us",
        scaledown_window=scaledown_window_for(gpu[0] if isinstance(gpu, list) else gpu),
        timeout=REQUEST_TIMEOUT_SECONDS,
        # Parameterized classes require a zero decorator floor; the serving host's capacity
        # controller sets each bound instance's ceiling.
        min_containers=0,
        max_containers=max_capacity,
        buffer_containers=ENGINE_BUFFER_CONTAINERS,
    )(modal.concurrent(max_inputs=max_inputs, target_inputs=target_inputs)(_Engine))
    globals()[class_name] = engine
    return engine


# The Azure serving host prefers Lambda workers and falls back to these classes, which share
# each model's max_capacity with its Lambda pool (lambda_cloud.pool_capacity).
MODAL_FALLBACK_BY_MODEL: dict[str, Any] = {
    bm: _build_engine(
        modal_gpus_for(bm),
        model_engine_name(bm) + "_ModalGPU",
        *_engine_concurrency(bm),
        max_capacity=capacity_for(bm, "modal")[1],
        snapshot=gpu_snapshot_enabled(bm),
    )
    for bm in base_models()
}


@app.local_entrypoint()
def start_all(base_model: str | None = None) -> None:
    """Explicitly boot deployed gpu engines and wait for them to report healthy.

    Normal deploys leave gpu engines at zero until inference or adapter registration reaches the
    matching base model. This manual diagnostic can boot one model with ``--base-model`` or every
    catalog model without changing the scale-to-zero deployment.
    """
    from flash.serving.src.engine.model_config import base_models

    started = {}
    failures: list[str] = []
    models = [base_model] if base_model else list(base_models())
    for bm in models:
        name = model_engine_name(bm) + "_ModalGPU"
        instance = modal.Cls.from_name(APP_NAME, name)(base_model=bm)
        started[name] = instance.health.spawn()
    for bm, handle in started.items():
        try:
            print(f"started {bm}: {handle.get(timeout=1800)}", flush=True)
        except Exception as exc:  # report per-model startup failures, keep going
            failure = f"{bm}: {type(exc).__name__}: {exc}"
            failures.append(failure)
            print(f"FAILED  {failure}", flush=True)
    if failures:
        raise RuntimeError(
            f"serving warm failed for {len(failures)} model(s): {'; '.join(failures)}"
        )
