"""Hosted serving: Modal CPU admission controllers own Lambda GPU workers.

Model-scoped identities preserve admission, scale-to-zero and rolling handoffs.
The public router and the separate DeepSeek deployment remain on Modal.
"""

import os
import time
import uuid
from pathlib import Path
from typing import Any

import modal

from flash.serving.app.authorization_response import _authorize_response as _authorize_response
from flash.serving.app.rollout import model_engine_name
from flash.serving.app.router_wiring import (
    _AUTH_CACHE_MAX_ENTRIES as _AUTH_CACHE_MAX_ENTRIES,
)
from flash.serving.app.router_wiring import (
    _AUTH_CACHE_REFRESH_SECONDS as _AUTH_CACHE_REFRESH_SECONDS,
)
from flash.serving.app.router_wiring import (
    _AUTH_CACHE_TTL_SECONDS as _AUTH_CACHE_TTL_SECONDS,
)
from flash.serving.app.router_wiring import (
    _AUTH_STALE_IF_ERROR_SECONDS as _AUTH_STALE_IF_ERROR_SECONDS,
)
from flash.serving.app.router_wiring import _base_model_records as _base_model_records
from flash.serving.app.router_wiring import _build_chat_authorizer as _build_chat_authorizer
from flash.serving.app.router_wiring import _build_usage_outbox as _build_usage_outbox
from flash.serving.app.timeouts import (
    LAMBDA_STARTUP_TIMEOUT_SECONDS,
    REQUEST_TIMEOUT_SECONDS,
    ROUTER_TIMEOUT_SECONDS,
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
# branded serving hostname, served alongside the default *.modal.run url once dns + tls resolve.
# this remains environment-driven because custom domains must already be verified in the target modal
# workspace. production keeps the domain optional for local and fork workspaces, while the official
# development deployment fails closed on its isolated public domain.
_DEVELOPMENT_SERVING_DOMAIN = "serve-dev.freesolo.co"
SERVING_CUSTOM_DOMAIN = os.environ.get("SERVING_CUSTOM_DOMAIN", "").strip()
if (
    _validate_deploy_wiring
    and SERVING_DEPLOYMENT_MODE == "development"
    and SERVING_CUSTOM_DOMAIN != _DEVELOPMENT_SERVING_DOMAIN
):
    raise ValueError(f"development SERVING_CUSTOM_DOMAIN must be {_DEVELOPMENT_SERVING_DOMAIN}")
if _validate_deploy_wiring and SERVING_DEPLOYMENT_MODE == "development":
    required = (
        "FREESOLO_INTERNAL_KEY",
        "PLATFORM_BACKEND_URL",
        "SUPABASE_PROJECT_REF",
        "SUPABASE_PROJECT_REF_DEV",
        "SUPABASE_URL",
        "SUPABASE_SERVICE_ROLE_KEY",
    )
    missing = [name for name in required if not os.environ.get(name, "").strip()]
    if not os.environ.get("HF_TOKEN", "").strip():
        missing.append("HF_TOKEN")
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
    backend_url = os.environ.get("PLATFORM_BACKEND_URL", "").strip().rstrip("/")
    if backend_url != "https://api-dev.freesolo.co":
        raise ValueError("development PLATFORM_BACKEND_URL must be https://api-dev.freesolo.co")
    production_ref = os.environ["SUPABASE_PROJECT_REF"].strip()
    dev_ref = os.environ["SUPABASE_PROJECT_REF_DEV"].strip()
    if production_ref == dev_ref:
        raise ValueError("production and development Supabase project refs must differ")
    expected_supabase_url = f"https://{dev_ref}.supabase.co"
    if os.environ["SUPABASE_URL"].strip().rstrip("/") != expected_supabase_url:
        raise ValueError("development SUPABASE_URL must match SUPABASE_PROJECT_REF_DEV")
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
    engine_scaledown_window,
    scaledown_window_for,
)

# A spare GPU per active model doubles the allocation for lightly loaded pools, then
# remains billable through the 35-minute idle window. Scale GPUs from actual demand;
# retain a cheap CPU-router buffer so admission does not wait on router startup.
ENGINE_BUFFER_CONTAINERS = 0
ROUTER_BUFFER_CONTAINERS = 1
# Router concurrency and the fallback ceiling for engines without a sequence cap.
# Qwen engines use their own qualified max_num_seqs, not this router capacity.
MAX_INPUTS = 64
TARGET_INPUTS = max(1, MAX_INPUTS * 3 // 4)
# The router is async I/O: production peaks used ~0.24 cores across ~10 routers while each
# reserved 2. Admit more streams per router so load does not fan out into idle reservations.
ROUTER_MAX_INPUTS = 128
ROUTER_TARGET_INPUTS = max(1, ROUTER_MAX_INPUTS * 3 // 4)
# Modal bills the larger of request and use; requests below are soft, so bursts still run.
ROUTER_CPU = 0.5
ROUTER_MEMORY_MIB = 1024
# A Lambda proxy only forwards to its GPU VM; measured peak use is ~0.4 cores.
PROXY_CPU = 0.5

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
_RUNTIME_SECRET_NAMES = (
    *_ENGINE_SECRET_NAMES,
    "SERVING_DEPLOYMENT_MODE",
    "SERVING_CUSTOM_DOMAIN",
    "PLATFORM_BACKEND_URL",
    "FREESOLO_INTERNAL_KEY",
    # immutable deployment provenance and attempt identity used by the public readiness endpoint.
    "FREESOLO_DEPLOYMENT_SHA",
    "FREESOLO_DEPLOYMENT_ID",
    "SUPABASE_PROJECT_REF",
    "SUPABASE_PROJECT_REF_DEV",
    "SUPABASE_URL",
    "SUPABASE_SERVICE_ROLE_KEY",
    "DEEPINFER_PROXY_KEY",
    "DEEPINFER_PROXY_SECRET",
    # credentials and wiring, plus the billing drainer's concurrency override (usage_outbox.py).
    "FLASH_SERVING_USAGE_DELIVERY_CONCURRENCY",
    # router stale-if-error window for authorization (authorization_stale.py).
    "FLASH_SERVING_AUTH_STALE_IF_ERROR_SECONDS",
    # reserved H100 routing load bound (reserved_routing.py, validated at import).
    "FLASH_RESERVED_LOAD_EPSILON",
    "FLASH_RESERVED_LOAD_FLOOR",
    "FLASH_RESERVED_RETRY_ON_FAILURE",  # retry once on another slot (reserved_retry.py)
)


def _runtime_values() -> dict[str, str]:
    return {name: value for name in _RUNTIME_SECRET_NAMES if (value := os.environ.get(name))}


def _secret_from(values: dict[str, str]) -> modal.Secret | None:
    return modal.Secret.from_dict(values) if values else None


def _runtime_secret() -> modal.Secret | None:
    return _secret_from(_runtime_values())


def _engine_secret() -> modal.Secret | None:
    return _secret_from(
        {name: value for name in _ENGINE_SECRET_NAMES if (value := os.environ.get(name))}
    )


runtime_secret = _runtime_secret()
runtime_secrets = [runtime_secret] if runtime_secret is not None else []

engine_secret = _engine_secret()
engine_secrets = [engine_secret] if engine_secret is not None else []

# Reserved serving is decided once here and baked into every image (see reserved.active).
from flash.serving.lambda_cloud import reserved, reserved_acquire, reserved_watchdog  # noqa: E402
from flash.serving.lambda_cloud import reserved_retry as retry  # noqa: E402

_reserved_env = reserved.baked_env(MODAL_ENVIRONMENT)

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
            # This deploy's reserved-serving decision, for the router's routing and health.
            **_reserved_env,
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
from flash.serving.app.inference_provider import (  # noqa: E402
    capacity_for,
    modal_gpus_for,
)
from flash.serving.app.modal_engine import HostedModalEngine  # noqa: E402
from flash.serving.lambda_cloud.proxy import LambdaEngineProxy  # noqa: E402
from flash.serving.src.engine.lora_engine import _LoraEngineImpl  # noqa: E402, F401

lambda_controller_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("openssl")
    .pip_install("httpx>=0.27", "modal==1.6.2")
    .env(_reserved_env)
    .add_local_python_source("flash")
)
lambda_proxy_secrets = [
    modal.Secret.from_dict(
        {
            **{name: os.environ[name] for name in _ENGINE_SECRET_NAMES if os.environ.get(name)},
            "FREESOLO_DEPLOYMENT_SHA": os.environ.get("FREESOLO_DEPLOYMENT_SHA", ""),
        }
    )
]
# ---- One Modal LoraEngine class per GPU tier -----------------------------------------------------
# model_config is a pure-stdlib module (no heavy deps), so importing it at module scope is safe for
# `modal deploy` (which imports modal_app.py locally) — unlike the vllm/transformers imports, which
# stay lazy inside the engine methods.
from flash.serving.src.engine.model_config import (  # noqa: E402
    base_models,
    engine_overrides_for,
    gpu_for,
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


def _build_engine(
    gpu: str | list[str],
    class_name: str,
    max_inputs: int,
    target_inputs: int,
    provider: str = "lambda",
    max_capacity: int = 2,
    reserved_slot: int = 0,
) -> Any:
    """Register a Modal GPU engine or Lambda CPU proxy under a stable model name.

    Set the class identity before decorators so Modal can re-import it remotely.
    """
    implementation = {
        "modal": HostedModalEngine,
        "reserved": reserved.ReservedLambdaEngineProxy,
    }.get(provider, LambdaEngineProxy)

    class _Engine(implementation):
        base_model: str = modal.parameter()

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
            return await self._register(record_dict, deployment_generation)

        @modal.method()
        async def generate(
            self,
            payload_dict: dict[str, Any],
            record_dict: dict[str, Any] | None = None,
            expected_checkpoint: str | None = None,
            generation_id: str | None = None,
        ) -> dict[str, Any]:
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
            return await self._unregister(org_id, model_id, expected_generation)

        @modal.method()
        async def health(self) -> dict[str, Any]:
            result = self._health()
            return await result if hasattr(result, "__await__") else result

    # Lambda reports actual hardware remotely; Modal is pinned by its decorator.
    _Engine.pinned_gpu = gpu if provider == "modal" else None
    _Engine.reserved_slot = reserved_slot
    # Modal must see the final module-level identity before decoration.
    _Engine.__name__ = class_name
    _Engine.__qualname__ = class_name
    globals()[class_name] = _Engine
    resources = (
        {
            "image": image,
            "startup_timeout": STARTUP_TIMEOUT_SECONDS,
            "gpu": gpu,
            "secrets": engine_secrets,
            "volumes": {HOSTING_CACHE_MOUNT: hf_cache_volume},
        }
        if provider == "modal"
        else {
            "image": lambda_controller_image,
            "startup_timeout": LAMBDA_STARTUP_TIMEOUT_SECONDS,
            "cpu": PROXY_CPU,
            "memory": 2048,
            "nonpreemptible": True,  # Modal supports this only for CPU workloads.
            "secrets": (
                [modal.Secret.from_name(reserved.SECRET_NAME)]
                if provider == "reserved"
                else lambda_proxy_secrets
            ),
        }
    )
    engine = app.cls(
        **resources,
        region="us",
        scaledown_window=engine_scaledown_window(provider, gpu),
        timeout=REQUEST_TIMEOUT_SECONDS,
        # Parameterized classes require a zero decorator floor. Apply the model
        # floor to its bound instance during router startup.
        min_containers=0,
        max_containers=max_capacity,
        buffer_containers=ENGINE_BUFFER_CONTAINERS,
    )(modal.concurrent(max_inputs=max_inputs, target_inputs=target_inputs)(_Engine))
    globals()[class_name] = engine
    return engine


def _configured_engine(model, provider, suffix=""):
    _, maximum = capacity_for(model, provider)
    return _build_engine(
        modal_gpus_for(model) if provider == "modal" else gpu_for(model),
        model_engine_name(model) + suffix,
        *_engine_concurrency(model),
        provider=provider,
        max_capacity=maximum,
    )


# In main, once its workers secret exists, 9B Base is served only by reserved H100 slots. A model
# with preferred slots (reserved.PREFERRED_MODELS; none since 2026-11-29) keeps these on-demand
# engines for whenever none of its slots is healthy; every other model uses only them.
ENGINE_BY_MODEL: dict[str, Any] = {
    bm: _configured_engine(bm, "lambda")
    for bm in base_models()
    if not reserved.enabled(bm, MODAL_ENVIRONMENT)
}
MODAL_FALLBACK_BY_MODEL: dict[str, Any] = {
    bm: _configured_engine(bm, "modal", "_ModalGPU")
    for bm in base_models()
    if not reserved.enabled(bm, MODAL_ENVIRONMENT)
}
# Indexed by slot - 1; each slot's proxy carries its own model's name and concurrency.
RESERVED_ENGINES = (
    tuple(
        _build_engine(
            "H100",
            model_engine_name(model) + f"_ReservedH100{slot}",
            *_engine_concurrency(model),
            provider="reserved",
            max_capacity=1,
            reserved_slot=slot,
        )
        for slot, model in reserved.SLOT_MODELS.items()
    )
    if reserved.active(MODAL_ENVIRONMENT)
    else ()
)
if RESERVED_ENGINES:
    reserved_watchdog.register_watchdog(app, lambda_controller_image, __name__)
_acq = (app, lambda_controller_image, lambda_proxy_secrets, MODAL_ENVIRONMENT, __name__)
reserved_acquire.register_acquire(*_acq)


def _reserved(model: str) -> bool:
    return bool(RESERVED_ENGINES) and reserved.enabled(model, MODAL_ENVIRONMENT)


def _engine_cls_for(base_model: str) -> Any:
    """Stable model identity, with independently qualified hardware and concurrency."""
    gpu_for(base_model)  # Reject unsupported models before dispatch.
    return ENGINE_BY_MODEL[base_model]


class _ModalEnginePool:
    """Dispatches router calls through a stable, independently scaled model identity."""

    def __init__(self):
        from flash.serving.deepinfer.app.client import HostedDeepInfer

        self._deepinfer = HostedDeepInfer()
        from flash.serving.app.provider_selection import bind_lambda_control

        self._fleet, self._provider_selection = bind_lambda_control()
        # Watchdog-quarantined reserved workers are skipped for routing and registration.
        self._reserved_health = reserved_watchdog.HealthView.for_engines(RESERVED_ENGINES)

    async def _each_reserved(self, model, label, call, *, record=None):
        slots = await self._reserved_health.home(model, record)  # record: its home slots only
        await reserved_watchdog.each_slot(RESERVED_ENGINES, model, slots, label, call)

    async def _engine_for(self, model, record=None, *, slots=True):
        return (await self._routed(model, record, slots=slots))[0]

    async def _routed(self, model, record=None, *, slots=True, avoid=None):
        """(engine, reserved slot or None, never ``avoid``'s); counts in flight on that slot."""
        health = self._reserved_health if slots else None  # slots=False: the on-demand pool
        if health and (slot := await health.route(model, record, avoid)):
            return RESERVED_ENGINES[slot - 1](base_model=model), slot
        if (
            model in MODAL_FALLBACK_BY_MODEL
            and await self._provider_selection.choose(model) == "modal"
        ):
            return MODAL_FALLBACK_BY_MODEL[model](base_model=model), None
        return _engine_cls_for(model)(base_model=model), None

    async def start(self):
        await self._fleet.activate.remote.aio(os.environ["FREESOLO_DEPLOYMENT_SHA"])
        # Lambda startup must never block the router: requests use the fallback
        # until a worker publishes a healthy, hardware-validated heartbeat.

    async def aclose(self):
        await self._deepinfer.aclose()

    @staticmethod
    def _record_payload(record: Any) -> dict[str, Any]:
        from flash.serving.src.io.schemas import internal_adapter_payload

        return internal_adapter_payload(record)

    async def generate(
        self,
        base_model: str,
        payload: Any,
        record: Any,
        *,
        expected_checkpoint: str | None = None,
    ) -> dict[str, Any]:
        from flash.serving.deepinfer.contract.config import MODEL_ID as deepseek_model

        if base_model == deepseek_model:
            return await self._deepinfer.generate(
                base_model, payload, record, expected_checkpoint=expected_checkpoint
            )
        from flash.serving.src.io.cache_namespace import internal_generation_payload

        generation_id = payload.generation_id
        if not generation_id:
            raise RuntimeError("generation id is required before modal dispatch")
        args = (internal_generation_payload(payload), self._record_payload(record))

        def run(engine):  # retried once on another slot if the worker failed before any output
            return engine.generate.remote.aio(*args, expected_checkpoint, generation_id)

        return await retry.call(self._reserved_health, self._routed, base_model, record, run)

    async def stream_generate(
        self,
        base_model: str,
        payload: Any,
        record: Any,
        *,
        expected_checkpoint: str | None = None,
    ):
        from flash.serving.deepinfer.contract.config import MODEL_ID as deepseek_model

        if base_model == deepseek_model:
            stream = self._deepinfer.stream_generate(
                base_model, payload, record, expected_checkpoint=expected_checkpoint
            )
            try:
                async for event in stream:
                    yield event
            finally:
                await stream.aclose()
            return
        from flash.serving.src.io.cache_namespace import internal_generation_payload

        generation_id = payload.generation_id
        if not generation_id:
            raise RuntimeError("generation id is required before modal dispatch")
        from flash.serving.src.stream_channel.client import CancellableStreamChannel

        deadline = time.time() + ROUTER_TIMEOUT_SECONDS

        def channel(engine):  # a fresh channel per attempt (retried only before any event)
            return CancellableStreamChannel(
                spawn_method=engine.stream_generate_call,
                payload_dict=internal_generation_payload(payload),
                record_dict=self._record_payload(record),
                expected_checkpoint=expected_checkpoint,
                generation_id=generation_id,
                dispatch_deadline_unix=deadline,
                invocation_nonce=uuid.uuid4().hex,
            )

        stream = retry.stream(self._reserved_health, self._routed, base_model, record, channel)
        try:
            async for event in stream:
                yield event
        finally:
            await stream.aclose()

    async def register(self, base_model: str, record: Any) -> None:
        payload = self._record_payload(record)
        generation = getattr(record, "deployment_generation", None)

        def call(engine):
            return engine.register.remote.aio(payload, generation)

        if _reserved(base_model):
            await self._each_reserved(base_model, "register", call, record=record)
        elif not await reserved_watchdog.register_preferred(  # preferred: healthy home slots
            self._reserved_health, RESERVED_ENGINES, base_model, record, call
        ):
            await call(await self._engine_for(base_model, slots=False))

    async def unregister(
        self,
        base_model: str,
        org_id: str,
        model_id: str,
        expected_generation: str | None = None,
    ) -> None:
        def evict(engine):
            return engine.unregister.remote.aio(org_id, model_id, expected_generation)

        if _reserved(base_model):
            await self._each_reserved(base_model, "unregister", evict)
            return
        await reserved_watchdog.unregister_preferred(  # a preferred model's slot copies too
            self._reserved_health, RESERVED_ENGINES, base_model, evict
        )
        if base_model in MODAL_FALLBACK_BY_MODEL:
            from flash.serving.app.provider_selection import unregister_active

            engines = [
                ENGINE_BY_MODEL[base_model](base_model=base_model),
                MODAL_FALLBACK_BY_MODEL[base_model](base_model=base_model),
            ]
            await unregister_active(engines, org_id, model_id, expected_generation)
        else:
            engine = await self._engine_for(base_model)
            await evict(engine)


@app.function(
    secrets=runtime_secrets,
    region="us-east",  # keep admission, private HTTP dispatch, and serving ingress nearby
    cpu=ROUTER_CPU,  # HTTP parsing and stream framing; the engine handles tokenization
    memory=ROUTER_MEMORY_MIB,  # reservation, not a hard cap: request bursts can use more
    nonpreemptible=True,  # a CPU-host interruption cannot resume an open token stream
    min_containers=1,  # one warm CPU front door (hardcoded; no deploy-time knob)
    buffer_containers=ROUTER_BUFFER_CONTAINERS,
    startup_timeout=ROUTER_TIMEOUT_SECONDS + 60,  # warm active pools before accepting traffic
    timeout=ROUTER_TIMEOUT_SECONDS,  # must cover engine cold start (see ROUTER_TIMEOUT_SECONDS)
)
@modal.concurrent(max_inputs=ROUTER_MAX_INPUTS, target_inputs=ROUTER_TARGET_INPUTS)
@modal.asgi_app(
    label=APP_NAME,
    # Claim the branded domain only when one is configured for this workspace; empty => omit it so the
    # app deploys on its default *.modal.run url (see SERVING_CUSTOM_DOMAIN).
    custom_domains=[SERVING_CUSTOM_DOMAIN] if SERVING_CUSTOM_DOMAIN else None,
)
def router():
    from flash.serving.src.http.rate_limit import SupabaseRateLimiter
    from flash.serving.src.http.router import AdapterRouter, build_serving_app
    from flash.serving.src.store import settings as cfg
    from flash.serving.src.store.persistence import get_adapter_for_request, load_adapters
    from flash.serving.src.store.settings import Settings

    settings = Settings()
    # Seed the base-model records alongside the persisted LoRA adapters so every base model is
    # reachable by name with no adapter. Re-seed on every reload (hydrate replaces the registry).
    adapter_router = AdapterRouter(load_adapters(settings) + _base_model_records())
    pool = _ModalEnginePool()
    return build_serving_app(
        pool,
        adapter_router,
        internal_key=settings.internal_key,
        deployment_sha=settings.deployment_sha,
        deployment_id=settings.deployment_id,
        # Reload on a routing miss so a stale router still resolves a just-registered adapter.
        reload_records=lambda: load_adapters(settings) + _base_model_records(),
        lookup_record=lambda org_id, model_id: get_adapter_for_request(org_id, model_id, settings),
        reload_interval_seconds=cfg.RELOAD_INTERVAL_SECONDS,
        # durable capture is required in configured serving deployments.
        usage_store=_build_usage_outbox(settings),
        rate_limiter=SupabaseRateLimiter(settings),
        # External chat auth is ALWAYS enforced: a request needs a Freesolo API key whose org owns
        # the adapter (the backend authorizes), or the shared internal key to bypass. The authorizer
        # must be wired (backend URL + internal key) or non-internal chat fails closed.
        chat_authorizer=_build_chat_authorizer(settings),
    )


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
        for name in reserved_watchdog.warm_names(bm, MODAL_ENVIRONMENT, model_engine_name(bm)):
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
