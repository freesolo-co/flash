"""Paid cold-start A/B of Modal GPU memory snapshots for the 9B Base engine (H100 and L40S).

Deploys a separate app (``flash-gpu-snapshot-bench``, own cache volume) with engine classes built
by ``modal_app.engine_class`` from the production ``HostedModalEngine``: ``PlainBench`` (normal
``@modal.enter`` boot), ``SnapBench`` (``snap=True`` boot+warmup+sleep, ``snap=False`` wake),
``SleepBench`` (the same sleep/wake engine in one plain enter hook, no snapshot: the parity control)
and ``PlainBenchL40S``/``SnapBenchL40S`` on 9B Base's production Modal tier. Nothing routes customer
traffic here and no production app, volume or secret is used.

Each sample stops every container of the class first, so the call measures a true cold start:
client call -> container start (or snapshot restore) -> first completed generation through the
production ``generate`` path, either on the base model or on a synthetic seeded LoRA adapter
(loaded after restore, through the registry/lock path, never in the snapshot). ``--prime`` first
fills the volume caches and takes each snapshot class's snapshot.

Snapshots exist only for deployed apps:
  modal deploy -e main scripts/benchmark_gpu_snapshot.py
  python scripts/benchmark_gpu_snapshot.py --samples 0 --prime
  python scripts/benchmark_gpu_snapshot.py --samples 3
  modal app stop -e main flash-gpu-snapshot-bench
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import modal

from flash.serving.app.gpu_snapshot import snapshot_class_options
from flash.serving.app.modal_app import engine_class, image
from flash.serving.app.modal_engine import HostedModalEngine
from flash.serving.app.timeouts import REQUEST_TIMEOUT_SECONDS, STARTUP_TIMEOUT_SECONDS

APP_NAME = "flash-gpu-snapshot-bench"
ENVIRONMENT = "main"
MODEL = "Qwen/Qwen3.5-9B-Base"
MOUNT = "/vol/hosting-cache"
ADAPTER_DIR = f"{MOUNT}/bench-adapter-r16-s20261216"
ADAPTER_RANK = 16
SEED = 20261216
PROMPT = "List the first ten prime numbers and explain why 1 is not prime."
MAX_TOKENS = 48
COLD_START_TIMEOUT_SECONDS = 900
RUN_ID = "snapbench"
LORA_RECORD = {
    "model_id": f"{RUN_ID}/final",
    "checkpoint": f"{RUN_ID}/final",
    "repo_id": "bench/synthetic-adapter",
    "base_model": MODEL,
    "thinking": False,
    "org_id": "bench-org",
    "run_id": RUN_ID,
    "artifact_revision": "a" * 40,
    "artifact_digest": "b" * 64,
    "artifact_fingerprint": "c" * 64,
    "lora_rank": ADAPTER_RANK,
}
BASE_RECORD = {
    "model_id": MODEL,
    "repo_id": MODEL,
    "base_model": MODEL,
    "serve_base_model": True,
    "thinking": False,
    "private": False,
}

volume = modal.Volume.from_name("flash-gpu-snapshot-bench-cache", create_if_missing=True)
app = modal.App(APP_NAME)


def _write_seeded_adapter(root: Path) -> None:
    """A deterministic rank-16 all-linear adapter with nonzero B, so LoRA output differs."""
    import torch
    from benchmark_lora_caps import _adapter_shapes
    from safetensors.torch import save_file

    shapes = _adapter_shapes(MODEL)
    generator = torch.Generator().manual_seed(SEED)
    tensors = {}
    for name, fan_in, fan_out in shapes:
        prefix = "base_model.model." + name
        a = torch.randn(ADAPTER_RANK, fan_in, generator=generator) / fan_in**0.5
        b = torch.randn(fan_out, ADAPTER_RANK, generator=generator) * 0.02
        tensors[prefix + ".lora_A.weight"] = a.to(torch.bfloat16)
        tensors[prefix + ".lora_B.weight"] = b.to(torch.bfloat16)
    staging = root.with_name(root.name + ".tmp")
    staging.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(staging / "adapter_model.safetensors"))
    (staging / "adapter_config.json").write_text(
        json.dumps(
            {
                "base_model_name_or_path": MODEL,
                "peft_type": "LORA",
                "task_type": "CAUSAL_LM",
                "r": ADAPTER_RANK,
                "lora_alpha": ADAPTER_RANK,
                "lora_dropout": 0,
                "bias": "none",
                "target_modules": sorted({name.rsplit(".", 1)[-1] for name, _, _ in shapes}),
            }
        )
    )
    staging.rename(root)


class BenchEngine(HostedModalEngine):
    """Production engine; only the adapter source is local and diagnostics are exposed."""

    async def _ensure_adapter_local_locked(self, record):
        root = Path(ADAPTER_DIR)
        if not (root / "adapter_model.safetensors").exists():
            _write_seeded_adapter(root)
            volume.commit()
        return root

    async def _load_for_snapshot(self):
        await super()._load_for_snapshot()
        self._bench_snapshot_wall = time.time()

    async def _restore_from_snapshot(self):
        self._bench_restore_gap = time.time() - self._bench_snapshot_wall
        await super()._restore_from_snapshot()

    def _health(self):
        health = super()._health()
        health["bench"] = {
            "replica_id": self._replica_id,
            "boot_seconds": self._replica_boot_duration_seconds,
            # Seconds between the snapshot and this restore hook: ~0 in the container that
            # took the snapshot, large in a container restored from it.
            "restore_gap_seconds": getattr(self, "_bench_restore_gap", None),
            "registry_size": len(self._lora_entries),
        }
        return health


class SleepControlEngine(BenchEngine):
    """Boot, sleep and wake in one plain ``@modal.enter``: the sleep-mode engine, no snapshot.

    The control that separates restore effects from the sleep-mode engine configuration itself.
    """

    async def _load(self):
        await self._load_for_snapshot()
        await self._restore_from_snapshot()


def _register(name: str, *, snapshot: bool, gpu: str = "H100", implementation=BenchEngine):
    cls = engine_class([gpu], name, snapshot=snapshot, implementation=implementation)
    cls.__module__ = __name__  # Modal re-imports the class from this module in the container
    globals()[name] = cls
    decorated = app.cls(
        image=image.add_local_file(
            Path(__file__).with_name("benchmark_lora_caps.py"), "/root/benchmark_lora_caps.py"
        ),
        gpu=gpu + "!" if gpu == "H100" else gpu,
        region="us",
        volumes={MOUNT: volume},
        startup_timeout=STARTUP_TIMEOUT_SECONDS,
        timeout=REQUEST_TIMEOUT_SECONDS,
        scaledown_window=60,
        min_containers=0,
        max_containers=1,
        buffer_containers=0,
        **snapshot_class_options(snapshot),
    )(modal.concurrent(max_inputs=64, target_inputs=64)(cls))
    globals()[name] = decorated
    return decorated


PlainBench = _register("PlainBench", snapshot=False)
SnapBench = _register("SnapBench", snapshot=True)
SleepBench = _register("SleepBench", snapshot=False, implementation=SleepControlEngine)
# 9B Base's production Modal tier.
PlainBenchL40S = _register("PlainBenchL40S", snapshot=False, gpu="L40S")
SnapBenchL40S = _register("SnapBenchL40S", snapshot=True, gpu="L40S")


def _payload(model_id):
    return {
        "model_id": model_id,
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
    }


def _stop_containers():
    """Stop every container of the bench app and wait until none is listed."""
    for _ in range(60):
        listed = subprocess.run(
            ["modal", "container", "list", "-e", ENVIRONMENT, "--json"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        ours = [row for row in json.loads(listed) if row.get("app_name") == APP_NAME]
        if not ours:
            return
        for row in ours:
            subprocess.run(
                ["modal", "container", "stop", "--yes", row["container_id"]],
                capture_output=True,
                text=True,
            )
        time.sleep(5)
    raise RuntimeError("bench containers did not stop")


def _cold_sample(class_name, lora):
    _stop_containers()
    engine = modal.Cls.from_name(APP_NAME, class_name, environment_name=ENVIRONMENT)(
        base_model=MODEL
    )
    record = LORA_RECORD if lora else BASE_RECORD
    started = time.monotonic()
    call = engine.generate.spawn(_payload(record["model_id"]), record)
    try:
        result = call.get(timeout=COLD_START_TIMEOUT_SECONDS)
    except (TimeoutError, modal.exception.TimeoutError):
        call.cancel()
        return {"class": class_name, "lora": lora, "error": "cold start timed out"}
    elapsed = time.monotonic() - started
    health = engine.health.remote()
    return {
        "class": class_name,
        "lora": lora,
        "cold_start_to_completion_seconds": round(elapsed, 2),
        "text": result["text"],
        "token_ids": result["token_ids"],
        "attested_adapter": result.get("lora_request_adapter"),
        "bench": health.get("bench"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--classes", default="PlainBench,SnapBench")  # comma separated
    parser.add_argument("--out", default="/tmp/gpu_snapshot_bench.jsonl")
    parser.add_argument(
        "--prime",
        action="store_true",
        help="first fill the volume caches + adapter (PlainBench) and take the snapshot (SnapBench)",
    )
    args = parser.parse_args()
    with open(args.out, "a") as out:
        if args.prime:
            for class_name in args.classes.split(","):
                row = _cold_sample(class_name, True) | {"sample": "prime"}
                print(json.dumps(row), flush=True)
                out.write(json.dumps(row) + "\n")
        for index in range(args.samples):
            for class_name in args.classes.split(","):
                for lora in (False, True):
                    row = _cold_sample(class_name, lora) | {"sample": index}
                    print(json.dumps(row), flush=True)
                    out.write(json.dumps(row) + "\n")
                    out.flush()
    _stop_containers()


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    main()
