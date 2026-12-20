"""Offline single-card Flash training. Run with python -m scripts.bench_spot_worker.

Use a fresh worker image with one GPU, network disabled (loopback only), a new
empty /tmp mount and the full pinned snapshot already in the HF cache. Collect
/tmp/benchmark before discarding the worker. CPU smoke checks only the recipe.
"""

import argparse
import hashlib
import inspect
import json
import os
import shutil
import socket
from dataclasses import replace
from pathlib import Path

from flash.core.spec import FIXED_SEED, EnvironmentSpec, GpuSpec, JobSpec, TrainSpec, parse_seed
from flash.providers.core.base import get_gpu_info
from flash.providers.core.vram_sizing import required_vram_gb
from scripts.bench_spot_models import REVISIONS

GRPO_SHAPES = {8: (2, 4), 32: (8, 4), 128: (16, 8)}


class SentenceEnv:
    id = "local/benchmark/sentence"

    def __init__(self, prompts=8):
        self.prompts = prompts

    def dataset(self):
        words = ("moon", "tree", "hill", "lake", "star", "road", "boat", "bird")
        words += ("rain", "wind", "snow", "leaf", "rock", "fire", "sand", "wave")
        return [
            {"word": word, "answer": f"The {word} was glowing in the morning sky."}
            for word in words[: self.prompts]
        ]

    def prompt_messages(self, row):
        prompt = f"Write one 40-character sentence containing the word {row['word']}."
        return [{"role": "user", "content": prompt}]

    def sft_completion(self, row):
        return [{"role": "assistant", "content": row["answer"]}]

    def reward(self, response, row, state):
        # Dense prefix reward also differentiates siblings that reach the generation cap.
        text = response.strip().lower()
        return 0.5 * (row["word"] in text) + 0.5 / (1 + abs(len(text) - 40))


def make_spec(model, algorithm, gpu, steps, *, completions=None, seed=FIXED_SEED):
    if completions is not None and (algorithm != "grpo" or completions not in GRPO_SHAPES):
        raise ValueError("choose 8, 32 or 128 completions for GRPO only")
    prompts, group = GRPO_SHAPES[8 if completions is None else completions]
    if steps < 4:
        raise ValueError("at least four optimizer steps are required")
    options = (
        # Unpacked GDN training consumes one example per update. Match it on all workers.
        {"batch_size": 1}
        if algorithm == "sft"
        else {
            "prompts_per_step": prompts,
            "group_size": group,
            "max_completion_tokens": 64,
            "mask_truncated_completions": False,
            "rollout_mode": "sync",
        }
    )
    return JobSpec(
        model=model,
        model_revision=REVISIONS[model],
        model_revision_auto=True,
        algorithm=algorithm,
        seed=parse_seed(seed),
        environment=EnvironmentSpec(
            id=SentenceEnv.id,
            resolved_sha=hashlib.sha256(inspect.getsource(SentenceEnv).encode()).hexdigest()[:40],
        ),
        train=TrainSpec(max_steps=steps, lora_rank=8, max_context_tokens=256, **options),
        gpu=GpuSpec(type=gpu, provider="spot", count=1, max_count=1),
    )


def profile_sft(spec, env):
    from flash import __version__
    from flash.engine.profiling.sft_workload import prepare_sft_workload
    from flash.engine.profiling.tokenizer import load_control_plane_tokenizer
    from flash.engine.profiling.workload_profile import sft_profile_input_digest

    spec = replace(
        spec,
        workload_profile_input_digest=sft_profile_input_digest(
            spec, tokenizer_revision=spec.model_revision, producer_version=__version__
        ),
        workload_profile_producer_version=__version__,
    )
    prepared = prepare_sft_workload(
        spec, env, tokenizer_loader=load_control_plane_tokenizer, producer_version=__version__
    )
    return replace(spec, workload_profile=prepared.profile.to_dict())


def require_isolation():
    if {name for _, name in socket.if_nameindex()} != {"lo"}:
        raise RuntimeError("requires a network-isolated worker with loopback only")
    tmp = Path("/tmp")
    if not tmp.is_mount() or any(tmp.iterdir()) or Path("/checkpoint-handoff").exists():
        raise RuntimeError("requires a fresh, empty /tmp mount and no checkpoint handoff")
    if any(
        os.environ.get(k)
        for k in ("HF_REPO", "WANDB_API_KEY", "HF_TOKEN", "FLASH_WEIGHT_CACHE_DIR")
    ):
        raise RuntimeError("use a clean worker without storage, secrets or shared weight mounts")
    python = os.environ.get("FLASH_VERL_PYTHON", "").strip()
    if not Path(python).is_file() or not os.access(python, os.X_OK):
        raise RuntimeError("requires preinstalled FLASH_VERL_PYTHON")
    # The worker uses fixed paths. Claim this mount once, including on a failed launch.
    (tmp / ".bench_spot_worker").touch(exist_ok=False)
    os.environ.update(
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        # The Hub snapshot mount is read-only. Verl builds Arrow data from local Parquet.
        HF_DATASETS_CACHE=str(tmp / "datasets"),
        TRANSFORMERS_OFFLINE="1",
        FLASH_ARM="spot",
    )


def offline_admission(spec):
    """Use the pinned snapshot's tensor headers instead of the unreachable Hub API."""
    from math import prod

    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    from flash.core.catalog import MODELS
    from flash.engine.plan import model_config_probe, vram

    revision = REVISIONS[spec.model]
    if revision != spec.model_revision:
        raise ValueError("unexpected benchmark revision")
    snapshot = Path(snapshot_download(spec.model, revision=revision, local_files_only=True))
    if snapshot.name != revision:
        raise ValueError("snapshot is not the requested pin")
    config = json.loads((snapshot / "config.json").read_text())
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]
    counts = 0
    shards = set(index.values())
    if not shards or shards != {p.name for p in snapshot.glob("*.safetensors")}:
        raise ValueError("incomplete or unexpected snapshot shards")
    for filename in shards:
        with safe_open(snapshot / filename, framework="np") as handle:
            keys = set(handle.keys())
            if keys != {k for k, v in index.items() if v == filename}:
                raise ValueError("safetensors index does not match local weights")
            counts += sum(prod(handle.get_slice(k).get_shape()) for k in keys)
    geometry = (counts / 1e9, *vram._config_geometry(config))
    if min(geometry) <= 0 or model_config_probe._config_mismatches(MODELS[spec.model], *geometry):
        raise ValueError("incomplete or incompatible pinned model geometry")
    # Single-use process: seed the same SHA-keyed memo used by SFT and GRPO launchers.
    model_config_probe._CONFIG_PROBE_MEMO[spec.model, revision] = geometry
    need = required_vram_gb(
        spec.model,
        spec.algorithm,
        train=spec.train,
        thinking=spec.thinking,
        model_revision=revision,
    )
    if need > get_gpu_info(spec.gpu.type).vram_gb:
        raise ValueError(f"pinned snapshot requires {need} GB on one card")
    return need


def train(spec, env):
    require_isolation()
    pinned_need = offline_admission(spec)
    import torch

    from flash.engine.worker.perf import preflight_gpu_occupancy
    from flash.engine.worker.runtime.kernel_warmup import configure_kernel_cache
    from flash.engine.worker.runtime.state import WorkerConfig, WorkerContext
    from flash.engine.worker.train.entry.rl_train import run_rl_train
    from flash.engine.worker.train.entry.sft_train import run_sft_train

    # Enter below the managed bootstrap: it can repair packages and fetch a staged env.
    preflight_gpu_occupancy(1)
    if torch.cuda.device_count() != 1 or spec.gpu.type not in torch.cuda.get_device_name(0):
        raise RuntimeError(f"expected exactly one visible {spec.gpu.type}")
    configure_kernel_cache()
    if spec.algorithm == "sft":
        spec = profile_sft(spec, env)
    config = WorkerConfig(spec=spec, run_mode=spec.phase, phase=spec.phase, seed=spec.seed)
    context = WorkerContext(config, active_env=env)
    try:
        run = run_sft_train if spec.algorithm == "sft" else run_rl_train
        run(context=context)
    finally:
        context.close()
    return {"pinned_vram_gb": pinned_need, **collect(spec, Path("/tmp"))}


def collect(spec, tmp):
    metrics = json.loads((tmp / "metrics.json").read_text())
    if (
        not (tmp / "DONE").is_file()
        or metrics["model_id"] != spec.model
        or metrics["notes"]["job_spec"]["model_revision"] != spec.model_revision
        or metrics["seed"] != spec.seed
        or metrics["phase"] != spec.phase
        or metrics["step"] != spec.train.max_steps
        or metrics["notes"]["resumed"]
    ):
        raise RuntimeError("worker did not finish the requested fresh run")
    # Supply the allocation fields normally stamped by the runner, leaving raw metrics intact.
    out = tmp / "benchmark"
    out.mkdir()
    metrics.update(allocated_gpu=spec.gpu.type, allocated_gpu_count=1)
    (out / "metrics.json").write_text(json.dumps(metrics))
    if spec.algorithm == "grpo":
        from scripts.benchmark_grpo import summarize

        journal = tmp / f"rl_train_seed{spec.seed}" / "runtime" / "step_metrics.jsonl"
        shutil.copyfile(journal, out / "step_metrics.jsonl")
        return summarize(out)
    return {
        k: metrics[k]
        for k in ("step", "train_tokens", "wall_seconds", "train_throughput_toks_per_s")
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--model", required=True, choices=REVISIONS)
    parser.add_argument("--algorithm", required=True, choices=("sft", "grpo"))
    parser.add_argument("--gpu", choices=("H100", "H200"))
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--completions", type=int, choices=GRPO_SHAPES)
    parser.add_argument("--seed", type=int, default=FIXED_SEED)
    parser.add_argument("--cpu-smoke", action="store_true")
    args = parser.parse_args(argv)
    if not args.cpu_smoke and not args.gpu:
        parser.error("real training requires explicit --gpu")
    if args.steps < 4:
        parser.error("--steps must be at least 4")
    try:
        spec = make_spec(
            args.model,
            args.algorithm,
            args.gpu or "",
            args.steps,
            completions=args.completions,
            seed=args.seed,
        )
    except ValueError as exc:
        parser.error(str(exc))
    # Use Flash's catalog estimate. Passing a SHA to the allocator requires live Hub metadata.
    need = required_vram_gb(spec.model, spec.algorithm, train=spec.train, thinking=spec.thinking)
    if args.gpu and need > get_gpu_info(args.gpu).vram_gb:
        parser.error(f"Flash estimates {need} GB; does not fit one {args.gpu}")
    env = SentenceEnv(prompts=max(8, spec.train.prompts_per_step or 0))
    report = {**vars(args), "model_revision": spec.model_revision, "required_vram_gb": need}
    if args.algorithm == "grpo":
        report.update(
            prompts_per_step=spec.train.prompts_per_step,
            group_size=spec.train.group_size,
            completions=spec.train.prompts_per_step * spec.train.group_size,
        )
    if args.cpu_smoke:
        for row in env.dataset():
            response = env.sft_completion(row)[0]["content"]
            if not env.prompt_messages(row) or env.reward(response, row, None) <= env.reward(
                "", row, None
            ):
                raise ValueError("invalid sentence workload")
    else:
        report["results"] = train(spec, env)
    print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
