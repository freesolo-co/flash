"""Paid, isolated latency A/B of 9B Base engine scheduler / decoding options on one held H100.

Never deploys or routes customer traffic. Each config boots the production engine
(``_LoraEngineImpl``, production catalog overrides) with a few engine kwargs changed, on the same
GPU one after another, and replays a closed-loop mix shaped like the 9B Base hosted traffic of
2026-12-07 (internal.serving_usage_outbox, ~209k requests):

- prompt lengths: 47% < 1k, 29% 1-4k, 22% 4-16k, 2% 16-32k tokens; each prompt starts with one
  of 16 shared ~1.5k-token prefixes (production prefix-cache hit rate was ~36-40%);
- output lengths: 44% one token (scoring), 35% 2-63, 17% 64-511, 4% 512-2048;
- 15% of requests run through one of 8 rank-32 all-linear LoRA adapters (zero weights).

Prompts are real chat text (ultrachat), sampled at temperature 0.7 with ``ignore_eos`` so the
output length is fixed: realistic text matters for speculative decoding acceptance.

Each config runs closed loops at ``--levels`` concurrent requests (in flight per GPU) for
``--seconds`` each after a warm-up, and records TTFT, TPOT (mean inter-token time after the
first token), end-to-end latency percentiles and aggregate token throughput. ``steady_output_tps``
counts tokens delivered by successful streams during the fixed window, including warm-up requests
still in flight. ``output_tps`` measures requests started in the window through their final drain.

Configs (comma separated, fields joined by ``+``):
  base              production engine kwargs unchanged
  chunk=N           max_num_batched_tokens=N
  mtp=K             speculative_config={"method": "mtp", "num_speculative_tokens": K}
  gdn=B             GDN prefill kernel B (triton | flashinfer | cutedsl | auto)
  model=M           another catalog base model (cold waves only; pass --gpu for its tier)
Every config first measures a cold wave (8 concurrent ~1k-token / 20-token requests right after
boot and Flash's startup warmup) against an identical second wave, and for 9B Base the same for
the first LoRA requests.
Run: modal run -e main scripts/benchmark_serving_latency.py --configs base,chunk=4096,mtp=2
"""

import asyncio
import copy
import json
import math
import random
import subprocess
import time
import traceback
import uuid
from pathlib import Path

import modal

from flash.serving.app.modal_app import engine_secrets, hf_cache_volume, image

app = modal.App("flash-serving-latency-ab")
MODEL = "Qwen/Qwen3.5-9B-Base"
SEED = 20261208
PREFIXES = 16
PREFIX_TOKENS = 1500
ADAPTERS = 8
ADAPTER_RANK = 32
LORA_SHARE = 0.15
PROMPT_BUCKETS = ((0.47, 100, 1000), (0.29, 1000, 4000), (0.22, 4000, 16000), (0.02, 16000, 32000))
OUTPUT_BUCKETS = ((0.44, 1, 1), (0.35, 2, 63), (0.17, 64, 511), (0.04, 512, 2048))


def _bucket(rng, buckets):
    roll, acc = rng.random(), 0.0
    for share, low, high in buckets:
        acc += share
        if roll <= acc:
            return int(math.exp(rng.uniform(math.log(low), math.log(high + 1))))
    return buckets[-1][2]


def _percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[max(0, math.ceil(len(ordered) * fraction) - 1)], 4)


def _gpu_memory():
    return subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()


def _corpus_tokens(tokenizer):
    """One long token stream of real chat text, plus 16 shared prefixes cut from its start."""
    subprocess.run(["pip", "install", "-q", "datasets"], check=True)  # mounted image: no layer
    from datasets import load_dataset

    rows = load_dataset("HuggingFaceH4/ultrachat_200k", split="test_sft[:3000]")
    text = "\n\n".join(f"{m['role']}: {m['content']}" for row in rows for m in row["messages"])
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if len(tokens) < 200_000:
        raise RuntimeError(f"corpus too small: {len(tokens)} tokens")
    return tokens


def _workload(tokens, n, rng):
    """``n`` request specs: (prompt token ids, output tokens, adapter index or None)."""
    prefixes = [tokens[i * PREFIX_TOKENS : (i + 1) * PREFIX_TOKENS] for i in range(PREFIXES)]
    body_start = PREFIXES * PREFIX_TOKENS
    specs = []
    for _ in range(n):
        length = _bucket(rng, PROMPT_BUCKETS)
        output = _bucket(rng, OUTPUT_BUCKETS)
        if length > PREFIX_TOKENS + 64:
            prefix = prefixes[rng.randrange(PREFIXES)]
            tail = length - len(prefix)
        else:
            prefix, tail = [], length
        offset = rng.randrange(body_start, len(tokens) - tail - 1)
        adapter = rng.randrange(ADAPTERS) if rng.random() < LORA_SHARE else None
        specs.append((prefix + tokens[offset : offset + tail], output, adapter))
    return specs


async def _closed_loop(engine, specs, loras, concurrency, seconds, warmup):
    from vllm import SamplingParams

    rows, cursor = [], iter(range(10**9))
    if seconds <= 0:
        raise ValueError("measurement window must be positive")
    measure_from = time.monotonic() + warmup
    stop_at = measure_from + seconds
    steady_tokens = 0
    errors = []

    async def one(spec):
        prompt, output, adapter = spec
        request_id = "lat-" + uuid.uuid4().hex
        start, first, last, count = time.monotonic(), None, None, 0
        in_window = 0
        stream = engine.engine.generate(
            {"prompt_token_ids": prompt},
            SamplingParams(temperature=0.7, top_p=0.95, max_tokens=output, ignore_eos=True),
            request_id,
            lora_request=loras[adapter] if adapter is not None else None,
        )
        try:
            async for item in stream:
                last = item
                if item.outputs:
                    now = time.monotonic()
                    # vLLM streams cumulative IDs. One speculative burst can add many tokens.
                    total = len(item.outputs[0].token_ids)
                    if measure_from <= now < stop_at:
                        in_window += total - count
                    count = total
                    if first is None and count:
                        first = now
        finally:
            await stream.aclose()
        end = time.monotonic()
        if last is None or not last.finished or count != output:
            raise RuntimeError(f"incomplete generation {count}/{output}")
        tpot = (end - first) / (count - 1) if count > 1 else None
        return {
            "start": start,
            "ttft": first - start,
            "e2e": end - start,
            "tpot": tpot,
            "prompt": len(prompt),
            "output": output,
            "in_window": in_window,
            "lora": adapter is not None,
            "cached": getattr(last, "num_cached_tokens", None) or 0,
        }

    async def worker():
        nonlocal steady_tokens
        while time.monotonic() < stop_at:
            spec = specs[next(cursor) % len(specs)]
            try:
                row = await one(spec)
            except Exception as exc:  # recorded, not fatal: one bad request must not void a run
                errors.append(repr(exc))
                continue
            steady_tokens += row["in_window"]
            if row["start"] >= measure_from:
                rows.append(row)

    await asyncio.gather(*(worker() for _ in range(concurrency)))
    window = seconds + (time.monotonic() - stop_at)
    long_rows = [r for r in rows if r["output"] >= 512]
    return {
        "concurrency": concurrency,
        "requests": len(rows),
        "errors": len(errors),
        "first_error": errors[0] if errors else None,
        "ttft_p50": _percentile([r["ttft"] for r in rows], 0.5),
        "ttft_p95": _percentile([r["ttft"] for r in rows], 0.95),
        "tpot_p50_ms": _percentile([r["tpot"] * 1000 for r in rows if r["tpot"]], 0.5),
        "tpot_p95_ms": _percentile([r["tpot"] * 1000 for r in rows if r["tpot"]], 0.95),
        "e2e_p50": _percentile([r["e2e"] for r in rows], 0.5),
        "e2e_p95": _percentile([r["e2e"] for r in rows], 0.95),
        "e2e_p95_long_outputs": _percentile([r["e2e"] for r in long_rows], 0.95),
        "lora_e2e_p95": _percentile([r["e2e"] for r in rows if r["lora"]], 0.95),
        "per_request_out_tps_p50": _percentile(
            [(r["output"] - 1) / (r["e2e"] - r["ttft"]) for r in rows if r["output"] > 1], 0.5
        ),
        "steady_output_tps": round(steady_tokens / seconds, 1),
        "output_tps": round(sum(r["output"] for r in rows) / window, 1),
        "prompt_tps": round(sum(r["prompt"] for r in rows) / window, 1),
        "prefix_cache_share": round(
            sum(r["cached"] for r in rows) / max(1, sum(r["prompt"] for r in rows)), 3
        ),
    }


def _parse(spec):
    extra = {}
    for field in spec.split("+"):
        if field == "base":
            continue
        name, _, value = field.partition("=")
        if name == "chunk":
            extra["max_num_batched_tokens"] = int(value)
        elif name == "mtp":
            extra["speculative_config"] = {"method": "mtp", "num_speculative_tokens": int(value)}
        elif name == "gdn":  # GDN prefill kernel, applied as the catalog override
            extra["_gdn_prefill_backend"] = value
        elif name == "model":  # another catalog base model (cold waves only unless 9B Base)
            extra["_model"] = value
        else:
            raise ValueError(f"unknown config field {field!r}")
    return extra


SCHEMAS = (
    {
        "type": "object",
        "properties": {
            "verdict": {"type": "string", "enum": ["yes", "no"]},
            "score": {"type": "integer"},
        },
        "required": ["verdict", "score"],
    },
    {
        "type": "object",
        "properties": {
            "label": {"type": "string"},
            "reasons": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["label"],
    },
)


async def _cold_wave(
    engine, tokens, offset, lora=None, concurrency=8, prompt=1000, output=20, schema=None
):
    """``concurrency`` simultaneous requests shaped like the slow first requests that cold
    27B/35B replicas served on 2026-12-07 (~1k-token prompts, ~20 output tokens)."""
    from vllm import SamplingParams

    async def one(index):
        start = offset + index * prompt
        request_id = "cold-" + uuid.uuid4().hex
        began, first = time.monotonic(), None
        if schema is None:
            sampling = SamplingParams(
                temperature=0.7, top_p=0.95, max_tokens=output, ignore_eos=True
            )
        else:  # structured output, as judge-style production calls send
            from vllm.sampling_params import StructuredOutputsParams

            sampling = SamplingParams(
                temperature=0.7,
                top_p=0.95,
                max_tokens=output,
                structured_outputs=StructuredOutputsParams(json=schema),
            )
        stream = engine.engine.generate(
            {"prompt_token_ids": tokens[start : start + prompt]},
            sampling,
            request_id,
            lora_request=lora,
        )
        try:
            async for item in stream:
                if first is None and item.outputs and item.outputs[0].token_ids:
                    first = time.monotonic() - began
        finally:
            await stream.aclose()
        return first, time.monotonic() - began

    async with asyncio.timeout(600):
        rows = await asyncio.gather(*(one(i) for i in range(concurrency)))
    return {
        "ttft_max": round(max(r[0] for r in rows), 3),
        "e2e_max": round(max(r[1] for r in rows), 3),
        "e2e_p50": _percentile([r[1] for r in rows], 0.5),
    }


def _png_data_url(seed, width=1280, height=800):
    """A random screenshot-sized PNG as a data URL (noise blocks, so it is not trivially small)."""
    import base64
    import io

    from PIL import Image

    rng = random.Random(seed)
    image = Image.new("RGB", (width, height), (255, 255, 255))
    pixels = image.load()
    for _ in range(400):
        x, y = rng.randrange(width - 40), rng.randrange(height - 40)
        color = (rng.randrange(256), rng.randrange(256), rng.randrange(256))
        for dx in range(0, 40, 2):
            for dy in range(0, 40, 2):
                pixels[x + dx, y + dy] = color
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


async def _image_wave(engine, seed, concurrency=8, output=20):
    """``concurrency`` screenshot + question requests through Flash's own prompt preparation
    (multimodal processor + chat template), then the engine: the path image requests take."""
    from vllm import SamplingParams

    from flash.serving.src.io.schemas import GenerateRequest

    async def one(index):
        payload = GenerateRequest.model_validate(
            {
                "model_id": engine.base_model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": _png_data_url(seed + index)},
                            },
                            {"type": "text", "text": "Did the task succeed? Answer yes or no."},
                        ],
                    }
                ],
                "max_tokens": output,
            }
        )
        began, first = time.monotonic(), None
        prompt_input = await engine._prepare_prompt_input(payload, False)
        prepared = time.monotonic() - began
        stream = engine.engine.generate(
            prompt_input,
            SamplingParams(temperature=0.7, top_p=0.95, max_tokens=output, ignore_eos=True),
            "img-" + uuid.uuid4().hex,
        )
        try:
            async for item in stream:
                if first is None and item.outputs and item.outputs[0].token_ids:
                    first = time.monotonic() - began
        finally:
            await stream.aclose()
            engine._close_prompt_images(prompt_input)
        return prepared, first, time.monotonic() - began

    async with asyncio.timeout(600):
        rows = await asyncio.gather(*(one(i) for i in range(concurrency)))
    return {
        "prepare_max": round(max(r[0] for r in rows), 3),
        "ttft_max": round(max(r[1] for r in rows), 3),
        "e2e_max": round(max(r[2] for r in rows), 3),
        "e2e_p50": _percentile([r[2] for r in rows], 0.5),
    }


async def _measure(spec, levels, seconds, warmup):
    from benchmark_lora_caps import _adapter_shapes, _write_adapter  # same synthetic adapters
    from vllm.lora.request import LoRARequest

    from flash.serving.src.engine import boot
    from flash.serving.src.engine.lora_engine import _LoraEngineImpl

    extra = _parse(spec)
    model = extra.pop("_model", MODEL)
    gdn = extra.pop("_gdn_prefill_backend", None)
    original = boot.engine_args_for

    def patched(base_model, overrides, cfg):
        if gdn is not None:
            overrides = {**overrides, "gdn_prefill_backend": gdn}
        kwargs = original(base_model, overrides, cfg)
        kwargs.update(copy.deepcopy(extra))  # vLLM mutates speculative_config in place
        return kwargs

    boot.engine_args_for = patched
    engine = _LoraEngineImpl()
    engine.base_model = model
    start = time.monotonic()
    result = {
        "config": spec,
        "model": model,
        "gdn_prefill_backend": gdn,
        "engine_kwargs_changed": json.loads(json.dumps(extra)),
    }
    try:
        await engine._load()
    except Exception as exc:
        result["boot_error"] = "".join(traceback.format_exception_only(exc)).strip()[-2000:]
        print("CONFIG_RESULT", json.dumps(result), flush=True)
        return result
    finally:
        boot.engine_args_for = original
    result["boot_seconds"] = round(time.monotonic() - start, 1)
    result["gpu_memory_mib_after_boot"] = _gpu_memory()
    try:
        # First image requests: vision encoder + processor are not covered by text-only warmup.
        try:
            result["image_first_wave"] = await _image_wave(engine, 1000)
            result["image_second_wave"] = await _image_wave(engine, 2000)
        except Exception as exc:
            result["image_error"] = "".join(traceback.format_exception_only(exc)).strip()[-1500:]
        print("COLD_RESULT", spec, json.dumps(result), flush=True)
        tokens = await asyncio.to_thread(_corpus_tokens, engine.tokenizer)
        # Cold start: the first wave after boot+warmup vs an identical second wave.
        result["cold_first_wave"] = await _cold_wave(engine, tokens, 100_000)
        result["cold_second_wave"] = await _cold_wave(engine, tokens, 120_000)
        # First structured-output requests: grammar backend init, then a new schema, then a repeat.
        result["json_first_wave"] = await _cold_wave(engine, tokens, 180_000, schema=SCHEMAS[0])
        result["json_new_schema_wave"] = await _cold_wave(
            engine, tokens, 200_000, schema=SCHEMAS[1]
        )
        result["json_same_schema_wave"] = await _cold_wave(
            engine, tokens, 220_000, schema=SCHEMAS[0]
        )
        print("COLD_RESULT", spec, json.dumps(result), flush=True)
        if model != MODEL:
            levels = []  # other models: cold waves only
        specs = _workload(tokens, 4000, random.Random(SEED))
        loras = []
        if levels:
            shapes = await asyncio.to_thread(_adapter_shapes, model)
            for i in range(ADAPTERS):
                root = Path(f"/tmp/lat-adapter-{i}")
                await asyncio.to_thread(_write_adapter, root, model, shapes, ADAPTER_RANK)
                loras.append(LoRARequest(f"lat-{i}", i + 1, str(root)))
            result["lora_first_wave"] = await _cold_wave(engine, tokens, 140_000, loras[0])
            result["lora_second_wave"] = await _cold_wave(engine, tokens, 160_000, loras[1])
            print("COLD_RESULT", spec, json.dumps(result), flush=True)
        result["levels"] = []
        for level in levels:
            async with asyncio.timeout(seconds + warmup + 900):  # a deadlocked kernel fails here
                row = await _closed_loop(engine, specs, loras, level, seconds, warmup)
            print("LEVEL_RESULT", spec, json.dumps(row), flush=True)
            result["levels"].append(row)
        health = engine._health()
        result["engine_stats"] = health.get("engine_stats")
    except Exception as exc:
        result["run_error"] = "".join(traceback.format_exception_only(exc)).strip()[-2000:]
    print("CONFIG_RESULT", json.dumps(result), flush=True)
    engine._liveness_task.cancel()
    await asyncio.gather(engine._liveness_task, return_exceptions=True)
    engine.engine.shutdown()
    return result


@app.function(
    image=image.add_local_file(
        Path(__file__).with_name("benchmark_lora_caps.py"), "/root/benchmark_lora_caps.py"
    ),
    secrets=engine_secrets,
    gpu="H100!",
    region="us",
    max_containers=1,
    buffer_containers=0,
    single_use_containers=True,
    timeout=4 * 3600,
    volumes={"/vol/hosting-cache": hf_cache_volume},
)
async def measure_configs(specs, levels, seconds, warmup):
    import gc

    import vllm

    print("VLLM_VERSION", vllm.__version__, flush=True)
    results = []
    for spec in specs:
        results.append(await _measure(spec, levels, seconds, warmup))
        gc.collect()
        await asyncio.sleep(3)
        used = _gpu_memory().split(",")[0].strip()
        print("GPU_AFTER_SHUTDOWN_MIB", used, flush=True)
        if int(used) > 1024:
            raise RuntimeError("engine shutdown retained GPU memory; later configs would be biased")
    return results


@app.local_entrypoint()
def main(
    configs: str = "base,chunk=4096,chunk=2048,mtp=2,chunk=4096+mtp=2",
    levels: str = "8,24,56",
    seconds: int = 120,
    warmup: int = 20,
    gpu: str = "H100!",
    output: str = "results/serving-latency-ab.json",
):
    specs = [c.strip() for c in configs.split(",") if c.strip()]
    for spec in specs:
        _parse(spec)
    function = measure_configs.with_options(gpu=gpu)
    level_list = [int(x) for x in levels.split(",") if x.strip()]
    results = function.remote(specs, level_list, seconds, warmup)
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {len(results)} configs to {path}", flush=True)
