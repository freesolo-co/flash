"""Paid, isolated A/B of LoRA engine caps (max_lora_rank, max_cpu_loras) on one held GPU.

Never deploys or routes customer traffic. Each config boots the production engine
(``_LoraEngineImpl``) with the given caps on the same GPU, one after another, and records:

- KV-cache capacity (vLLM GPU blocks x block size) and VRAM after boot;
- base-model throughput (64 concurrent, 512- and 4096-token prompts, 256 output tokens);
- multi-adapter throughput: ``--adapters`` distinct synthetic rank-``--adapter-rank``
  all-linear adapters (zero weights, every language-model linear layer, the shape Flash
  trains), ``--concurrency`` concurrent requests spread over them, ``--rounds`` rounds. With
  more adapters than ``max_loras`` (16) GPU slots, every round evicts and reloads adapters, so
  a CPU pool smaller than the adapter set reloads from disk.

Run: modal run -e main scripts/benchmark_lora_caps.py --configs 128:16,64:16,64:64
A third field ``nostats`` boots without the /health stats logger (engine_stats.py), so
``64:64,64:64:nostats`` measures that logger's overhead on the same GPU.
Results are output tokens / wall seconds for each concurrent wave, plus TTFT percentiles.
"""

import asyncio
import json
import math
import subprocess
import time
import uuid
from pathlib import Path

import modal

from flash.serving.app.modal_app import engine_secrets, hf_cache_volume, image

app = modal.App("flash-lora-caps-ab")
MODEL = "Qwen/Qwen3.5-9B-Base"


def _adapter_shapes(model):
    """(module path, in, out) for every language-model linear layer, from the HF config only."""
    import torch
    from transformers import AutoConfig, AutoModelForImageTextToText

    from flash.serving.src.engine.model_config import engine_overrides_for

    revision = engine_overrides_for(model).get("tokenizer_revision")
    config = AutoConfig.from_pretrained(model, revision=revision)
    with torch.device("meta"):  # shapes only, no weights allocated
        skeleton = AutoModelForImageTextToText.from_config(config)
    shapes = [
        (name, module.in_features, module.out_features)
        for name, module in skeleton.named_modules()
        if isinstance(module, torch.nn.Linear)
        and ".language_model.layers." in name
        and "lm_head" not in name
    ]
    if not shapes:
        raise RuntimeError("no language-model linear layers found")
    return shapes


def _write_adapter(root, model, shapes, rank):
    import torch
    from safetensors.torch import save_file

    root.mkdir(parents=True, exist_ok=True)
    targets = sorted({name.rsplit(".", 1)[-1] for name, _, _ in shapes})
    (root / "adapter_config.json").write_text(
        json.dumps(
            {
                "base_model_name_or_path": model,
                "peft_type": "LORA",
                "task_type": "CAUSAL_LM",
                "r": rank,
                "lora_alpha": rank,
                "lora_dropout": 0,
                "bias": "none",
                "target_modules": targets,
            }
        )
    )
    tensors = {}
    for name, fan_in, fan_out in shapes:
        prefix = "base_model.model." + name
        tensors[prefix + ".lora_A.weight"] = torch.zeros(rank, fan_in, dtype=torch.bfloat16)
        tensors[prefix + ".lora_B.weight"] = torch.zeros(fan_out, rank, dtype=torch.bfloat16)
    save_file(tensors, str(root / "adapter_model.safetensors"))
    return targets


def _gpu_memory():
    return subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()


def _percentile(values, fraction):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * fraction) - 1)]


async def _wave(engine, tokens, concurrency, prompt_length, loras=()):
    from vllm import SamplingParams

    async def request(index):
        request_id = "ab-" + uuid.uuid4().hex
        lora = loras[index % len(loras)] if loras else None
        start, first, last = time.monotonic(), None, None
        stream = engine.engine.generate(
            {"prompt_token_ids": tokens[:prompt_length], "cache_salt": request_id},
            SamplingParams(temperature=0, max_tokens=256, ignore_eos=True),
            request_id,
            lora_request=lora,
        )
        try:
            async for output in stream:
                last = output
                if first is None and output.outputs and output.outputs[0].token_ids:
                    first = time.monotonic() - start
        finally:
            await stream.aclose()
        if last is None or not last.finished or len(last.outputs[0].token_ids) != 256:
            raise RuntimeError("incomplete generation")
        return first, time.monotonic() - start

    start = time.monotonic()
    async with asyncio.timeout(900):
        rows = await asyncio.gather(*(request(i) for i in range(concurrency)))
    elapsed = time.monotonic() - start
    ttfts = [r[0] for r in rows]
    return {
        "concurrency": concurrency,
        "prompt_tokens": prompt_length,
        "adapters": len(loras),
        "elapsed": round(elapsed, 3),
        "output_tokens_per_second": round(256 * concurrency / elapsed, 1),
        "p50_ttft": round(_percentile(ttfts, 0.5), 3),
        "p95_ttft": round(_percentile(ttfts, 0.95), 3),
        "p95_latency": round(_percentile([r[1] for r in rows], 0.95), 3),
    }


def _kv_tokens(engine):
    for path in ("vllm_config", "engine_core.vllm_config"):
        obj = engine.engine
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
            cache = obj.cache_config
            if cache.num_gpu_blocks:
                return int(cache.num_gpu_blocks) * int(cache.block_size)
        except AttributeError:
            continue
    return None


async def _measure(config, n_adapters, adapter_rank, concurrency, rounds):
    import vllm
    from vllm.lora.request import LoRARequest

    from flash.serving.src.engine import model_config
    from flash.serving.src.engine.lora_engine import _LoraEngineImpl

    max_lora_rank, max_cpu_loras, stats = config
    overrides = model_config._BY_MODEL[MODEL]["engine"]
    overrides.update(max_lora_rank=max_lora_rank, max_cpu_loras=max_cpu_loras)
    build = vllm.AsyncLLMEngine.from_engine_args
    if not stats:  # boot exactly as before engine_stats: no stat logger at all
        vllm.AsyncLLMEngine.from_engine_args = lambda args, **_: build(args)
    engine = _LoraEngineImpl()
    engine.base_model = MODEL
    start = time.monotonic()
    try:
        await engine._load()
    finally:
        vllm.AsyncLLMEngine.from_engine_args = build
    result = {
        "max_lora_rank": max_lora_rank,
        "max_cpu_loras": max_cpu_loras,
        "stats_logger": stats,
        "max_loras": overrides.get("max_loras"),
        "boot_seconds": round(time.monotonic() - start, 1),
        "kv_cache_tokens": _kv_tokens(engine),
        "gpu_memory_mib_after_boot": _gpu_memory(),
        "waves": [],
    }
    tokens = engine.tokenizer.encode(
        "A checklist for testing reliable software systems. " * 2000, add_special_tokens=False
    )
    shapes = await asyncio.to_thread(_adapter_shapes, MODEL)
    loras = []
    for i in range(n_adapters):
        root = Path(f"/tmp/ab-adapter-{adapter_rank}-{i}")
        targets = await asyncio.to_thread(_write_adapter, root, MODEL, shapes, adapter_rank)
        loras.append(LoRARequest(f"ab-{i}", i + 1, str(root)))
    result["adapter_targets"] = targets
    result["adapter_layers"] = len(shapes)
    for length in (512, 4096):
        result["waves"].append({"kind": "base", **await _wave(engine, tokens, 64, length)})
    for round_index in range(rounds):
        row = await _wave(engine, tokens, concurrency, 512, loras)
        result["waves"].append({"kind": f"adapters round {round_index + 1}", **row})
    result["health"] = engine._health()
    print("CONFIG_RESULT", json.dumps(result), flush=True)
    engine._liveness_task.cancel()
    await asyncio.gather(engine._liveness_task, return_exceptions=True)
    engine.engine.shutdown()
    return result


@app.function(
    image=image,
    secrets=engine_secrets,
    gpu="H100!",
    region="us",
    max_containers=1,
    buffer_containers=0,
    single_use_containers=True,
    timeout=7200,
    volumes={"/vol/hosting-cache": hf_cache_volume},
)
async def measure_configs(configs, n_adapters, adapter_rank, concurrency, rounds):
    import gc

    results = []
    for config in configs:
        results.append(await _measure(config, n_adapters, adapter_rank, concurrency, rounds))
        gc.collect()
        await asyncio.sleep(2)
        used = _gpu_memory().split(",")[0].strip()
        print("GPU_AFTER_SHUTDOWN_MIB", used, flush=True)
        if int(used) > 1024:
            raise RuntimeError("engine shutdown retained GPU memory; later configs would be biased")
    return results


@app.local_entrypoint()
def main(
    configs: str = "128:16,64:16,64:64",
    adapters: int = 32,
    adapter_rank: int = 32,
    concurrency: int = 64,
    rounds: int = 3,
    output: str = "results/lora-caps-ab.json",
):
    pairs = []
    for spec in configs.split(","):
        fields = spec.split(":")
        if len(fields) not in (2, 3) or (len(fields) == 3 and fields[2] != "nostats"):
            raise ValueError("configs are max_lora_rank:max_cpu_loras[:nostats]")
        pairs.append((int(fields[0]), int(fields[1]), len(fields) == 2))
    if any(adapter_rank > rank for rank, _, _ in pairs):
        raise ValueError("every config's max_lora_rank must be >= --adapter-rank")
    results = measure_configs.remote(pairs, adapters, adapter_rank, concurrency, rounds)
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {len(results)} configs to {path}", flush=True)
