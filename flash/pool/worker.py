"""``python -m flash.pool.worker``: one always-warm multi-tenant LoRA training worker on one GPU.

Startup order matters on a shared card: the vLLM sampler starts first (its memory check needs
its ``--sampler-gpu-fraction`` of the card free), then the trainer loads the frozen base model,
then the clock starts and the API accepts sessions. The worker needs ``FREESOLO_INTERNAL_KEY``
to verify tokens; it serves plain HTTP unless ``--tls-cert``/``--tls-key`` are given.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
from pathlib import Path

GIB = 1024**3


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog="python -m flash.pool.worker")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--revision", default=None)
    parser.add_argument(
        "--worker-id", default=os.environ.get("FLASH_POOL_WORKER_ID") or socket.gethostname()
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--workdir", default=os.environ.get("FLASH_POOL_WORKDIR", "/tmp/flash-pool")
    )
    parser.add_argument("--max-tokens", type=int, default=4096, help="context per datum / sample")
    parser.add_argument("--max-batch", type=int, default=64)
    parser.add_argument("--max-lora-rank", type=int, default=None, help="default: catalog cap")
    parser.add_argument("--pack-tokens", type=int, default=16384, help="padded tokens per pass")
    parser.add_argument("--adapter-gpu-gib", type=float, default=16.0)
    parser.add_argument("--adapter-cpu-gib", type=float, default=64.0)
    parser.add_argument("--max-sessions", type=int, default=64)
    parser.add_argument("--sampler", choices=("vllm", "hf"), default="vllm")
    parser.add_argument("--sampler-gpu-fraction", type=float, default=0.35)
    parser.add_argument("--sampler-max-loras", type=int, default=8)
    parser.add_argument("--sampler-max-model-len", type=int, default=None)
    parser.add_argument("--sampler-enforce-eager", action="store_true")
    parser.add_argument("--tls-cert", default=None)
    parser.add_argument("--tls-key", default=None)
    return parser.parse_args(argv)


def _prepare_kernels():
    """The training worker's GDN kernel guards (Hopper tilelang, sm100 Triton); best effort."""
    try:
        from flash.engine.worker import perf

        perf._force_fla_triton_gdn_on_sm100()
        perf._ensure_fla_fastpath_on_hopper()
        perf._restrict_fla_gdn_autotune_on_blackwell()
    except Exception as error:
        print(f"flash pool: kernel setup skipped ({type(error).__name__})", flush=True)


def load_model(model_id, revision=None, device="cuda"):
    """(model, tokenizer, pinned revision, language prefix) with flash.custom's module layout.

    Image-capable catalog models load their multimodal class, exactly like custom/SFT, so the
    adapter's module paths (``model.language_model...``) deploy unchanged; only language
    modules are adapted.
    """
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    from flash.core.catalog import MODELS, supports_image_training

    config = AutoConfig.from_pretrained(model_id, revision=revision, trust_remote_code=False)
    revision = getattr(config, "_commit_hash", None) or revision
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=False)
    model_class = AutoModelForCausalLM
    if supports_image_training(model_id):
        from transformers import AutoModelForImageTextToText

        model_class = AutoModelForImageTextToText
    info = MODELS.get(model_id)
    prefix = (info.lora_language_prefix.strip(".") if info else "") or None
    model = model_class.from_pretrained(
        model_id,
        revision=revision,
        trust_remote_code=False,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device)
    model.config._commit_hash = revision
    return model, tokenizer, revision, prefix


def build_engine(model, tokenizer, *, model_id, revision, prefix, args):
    from flash.pool.engine import PoolEngine
    from flash.pool.lora import LoraRegistry, linear_targets

    registry = LoraRegistry(model, linear_targets(model, prefix))
    return PoolEngine(
        model,
        tokenizer,
        registry,
        model_id=model_id,
        revision=revision,
        language_prefix=prefix,
        workdir=args.workdir,
        max_tokens=args.max_tokens,
        max_batch=args.max_batch,
        max_lora_rank=args.max_lora_rank or _catalog_rank(model_id),
        pack_tokens=args.pack_tokens,
    )


def _catalog_rank(model_id):
    from flash.core.catalog import serving_lora_rank_cap

    return serving_lora_rank_cap(model_id) or 64


def build_scheduler(engine, args):
    from flash.pool.scheduler import PoolScheduler
    from flash.pool.tenant import Pager
    from flash.pool.usage import UsageLedger

    workdir = Path(args.workdir)
    pager = Pager(
        device=engine.device,
        gpu_bytes=int(args.adapter_gpu_gib * GIB),
        cpu_bytes=int(args.adapter_cpu_gib * GIB),
        directory=workdir / "paged",
    )
    ledger = UsageLedger(workdir / "usage.sqlite3")
    return PoolScheduler(
        engine, pager, ledger, worker_id=args.worker_id, max_sessions=args.max_sessions
    )


class Worker:
    """Owns startup so the API answers (503) while the model and sampler load."""

    def __init__(self, args):
        self.args = args
        self.scheduler = None

    async def start(self):
        from flash.pool.sampler import HfSampler, VllmSampler

        args = self.args
        _prepare_kernels()
        sampler = None
        if args.sampler == "vllm":
            sampler = VllmSampler(
                args.base_model,
                args.revision,
                gpu_memory_utilization=args.sampler_gpu_fraction,
                max_loras=args.sampler_max_loras,
                max_lora_rank=args.max_lora_rank or _catalog_rank(args.base_model),
                max_model_len=args.sampler_max_model_len or args.max_tokens,
                enforce_eager=args.sampler_enforce_eager,
            )
            await sampler.start()
        model, tokenizer, revision, prefix = await asyncio.to_thread(
            load_model, args.base_model, args.revision
        )
        engine = build_engine(
            model, tokenizer, model_id=args.base_model, revision=revision, prefix=prefix, args=args
        )
        scheduler = build_scheduler(engine, args)
        if sampler is None:
            sampler = HfSampler(engine, scheduler.run_compute, _resident(scheduler))
        await scheduler.start(sampler)
        self.scheduler = scheduler
        print(json.dumps({"flash_pool_ready": scheduler.health()}), flush=True)


def _resident(scheduler):
    def ensure(tenant):
        scheduler.pager.admit([tenant], scheduler.all_tenants())

    return ensure


def create_worker_app(args):
    from fastapi.responses import JSONResponse

    from flash.pool.server import create_app

    worker = Worker(args)
    proxy = _LazyScheduler(worker)
    app = create_app(proxy, on_startup=worker.start)

    @app.middleware("http")
    async def loading(request, call_next):
        if worker.scheduler is None:
            return JSONResponse({"detail": "worker is starting"}, status_code=503)
        return await call_next(request)

    return app


class _LazyScheduler:
    """Forwards to the scheduler once startup has built it."""

    def __init__(self, worker):
        object.__setattr__(self, "_worker", worker)

    @property
    def worker_id(self):
        return self._worker.args.worker_id

    def __getattr__(self, name):
        return getattr(self._worker.scheduler, name)


def main(argv=None):
    import uvicorn

    args = parse_args(argv)
    if not os.environ.get("FREESOLO_INTERNAL_KEY"):
        raise SystemExit("FREESOLO_INTERNAL_KEY is required to verify pool tokens")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    Path(args.workdir).mkdir(parents=True, exist_ok=True)
    tls = {}
    if args.tls_cert and args.tls_key:
        tls = {"ssl_certfile": args.tls_cert, "ssl_keyfile": args.tls_key}
    uvicorn.run(
        create_worker_app(args),
        host=args.host,
        port=args.port,
        access_log=False,
        timeout_graceful_shutdown=5,
        **tls,
    )


if __name__ == "__main__":
    main()
