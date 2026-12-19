"""Offline Flash stream_generate A/B on one shared stock vLLM async engine.

Run python -m scripts.bench_spot_stream_e2e --reference /mnt/generation-95bef359.py
with the pinned snapshot in the local HF cache and one GPU exposed. No HTTP or LoRA.
"""

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
from types import ModuleType
from types import SimpleNamespace as Obj

from flash.core.catalog import MODELS
from flash.serving.src.engine import generation
from scripts.bench_spot_models import REVISIONS
from scripts.bench_spot_serve_stream import REFERENCE


def consumers(path):
    source = path.read_bytes()
    current = hashlib.sha256(Path(generation.__file__).read_bytes()).hexdigest()
    if hashlib.sha256(source).hexdigest() != REFERENCE or current == REFERENCE:
        raise ValueError("expected 95bef359 generation.py and distinct current source")
    baseline = ModuleType("baseline")
    exec(compile(source, str(path), "exec"), baseline.__dict__)
    return {"reference": baseline, "current": generation}, current


def start(model):
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        VLLM_NO_USAGE_STATS="1",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        VLLM_LOGGING_LEVEL="ERROR",
    )
    import torch
    import vllm
    from huggingface_hub import snapshot_download

    if vllm.__version__ != "0.23.0" or torch.cuda.device_count() != 1:
        raise RuntimeError("stock vLLM 0.23.0 and exactly one CUDA GPU required")
    if MODELS[model].is_moe and torch.cuda.mem_get_info()[1] < 130 * 1024**3:
        raise ValueError("MoE serving requires a single card with at least 130 GiB")
    snapshot = snapshot_download(model, revision=REVISIONS[model], local_files_only=True)
    settings = {
        "dtype": "bfloat16",
        "seed": 42,
        "generation_config": "vllm",
        "max_model_len": 1024,
        "max_num_seqs": 8,
        "enable_prefix_caching": False,
        "gdn_prefill_backend": "triton",
        "gpu_memory_utilization": 0.85,
    }
    info = {"vllm": vllm.__version__, "gpu": torch.cuda.get_device_name(), "settings": settings}
    args = vllm.AsyncEngineArgs(model=snapshot, **settings)
    return vllm.AsyncLLMEngine.from_engine_args(args), info


def owner(engine, model):
    # Flash's raw completion envelope doesn't expose ignore_eos. Apply only that
    # override on both arms, before vLLM registers the request. Keep DELTA + text.
    def generate(prompt, sampling, request_id, **options):
        if any(value is not None for value in options.values()):
            raise ValueError("expected plain base-model generation")
        sampling.ignore_eos = True
        return engine.generate(prompt, sampling, request_id)

    async def prepare(payload, thinking):
        return {"prompt": payload.prompt}

    async def no_adapter(*args):
        return None, None

    return Obj(
        engine=Obj(generate=generate),
        base_model=model,
        _lora_request=no_adapter,
        _lora_request_attestation=lambda *_: None,
        _enforce_expected_checkpoint=lambda *_: "base",
        _thinking_default=lambda *_: False,
        _structured_outputs_state=lambda *_: (None, None, None),
        _prepare_prompt_input=prepare,
        _close_prompt_images=lambda *_: None,
        _replica_identifier=lambda: "local",
        _self_heal_if_dead=lambda *_: None,
    )


def check(events, model, tokens):
    ready, *chunks, finished, final = events
    prompt = ready["prompt_token_ids"]
    if ready["type"] != "ready" or not prompt or not ready["completion_token_ids"]:
        raise ValueError("invalid ready event")
    ids, text = [], []
    for event in events:
        if (
            event["prompt_tokens"] != len(prompt)
            or event["cached_tokens"] != 0
            or not event["cached_tokens_reported"]
            or event["reasoning_tokens"] != 0
        ):
            raise ValueError("invalid prompt/cache/reasoning usage")
    for event in chunks:
        if event["type"] not in ("delta", "usage_progress") or event["index"] != 0:
            raise ValueError("invalid stream chunk")
        ids.extend(event["token_ids"])
        if event["type"] == "delta":
            text.append(event["text"])
        if event["completion_tokens"] != len(ids):
            raise ValueError("invalid completion usage")
    choice = {"index": 0, "text": "".join(text), "token_ids": ids, "finish_reason": "length"}
    if (
        len(ids) != tokens
        or not choice["text"]
        or ready["completion_token_ids"] != chunks[0]["token_ids"]
        or ready["completion_tokens"] != len(ready["completion_token_ids"])
        or finished["type"] != "choice_finished"
        or finished["index"] != 0
        or finished["finish_reason"] != "length"
        or finished["completion_tokens"] != tokens
        or final["type"] != "final"
        or not final["ok"]
        or final["model_id"] != model
        or final["prompt_token_ids"] != prompt
        or final["completion_token_ids"] != ids
        or final["completion_tokens"] != tokens
        or final["choices"] != [choice]
    ):
        raise ValueError("stream, usage or terminal mismatch")
    return prompt, choice


async def batch(module, worker, prompts, tokens):
    async def consume(prompt):
        payload = {
            "model_id": worker.base_model,
            "prompt": prompt,
            "max_tokens": tokens,
            "temperature": 0.0,
        }
        events = []
        async for event in module.stream_generate(worker, payload):
            if not events:
                ttft = perf_counter() - start_time  # batch submission to first token-bearing ready
            events.append(event)
        if not events:
            raise ValueError("empty stream")
        return ttft, events

    start_time = perf_counter()
    results = await asyncio.gather(*(consume(prompt) for prompt in prompts))
    elapsed = perf_counter() - start_time
    # Check outside the timed interval. Native DELTA batches can coalesce differently.
    outputs = [check(events, worker.base_model, tokens) for _, events in results]
    count = sum(len(choice["token_ids"]) for _, choice in outputs)
    return outputs, {
        "elapsed_s": elapsed,
        "ttft_s": [ttft for ttft, _ in results],
        "prompt_tokens": sum(len(prompt) for prompt, _ in outputs),
        "output_tokens": count,
        "output_tokens_s": count / elapsed,
        "output_sha256": hashlib.sha256(json.dumps(outputs).encode()).hexdigest(),
    }


async def run(args):
    if args.repeats < 2:
        raise ValueError("require at least two measured pairs")
    modules, current = consumers(args.reference)
    engine, info = start(args.model)
    samples = []
    try:
        worker = owner(engine, args.model)
        for concurrency in (1, 8):
            for trial in range(args.repeats + 1):
                prompts = [
                    f"Chapter {trial + 1}.{i + 1}: The history of astronomy\n\nThe first recorded"
                    for i in range(concurrency)
                ]
                previous = None
                for name in reversed(modules) if trial % 2 else modules:
                    outputs, stats = await batch(modules[name], worker, prompts, args.tokens)
                    if previous is not None and outputs != previous:
                        raise ValueError(
                            f"output mismatch: concurrency={concurrency}, trial={trial}"
                        )
                    previous = outputs
                    if trial:  # discard one checked warm-up pair per concurrency
                        samples.append(
                            dict(arm=name, trial=trial, concurrency=concurrency, **stats)
                        )
    finally:
        engine.shutdown()
    return {
        "ok": True,
        "parity": True,
        "model": args.model,
        "revision": REVISIONS[args.model],
        "reference": "95bef359",
        "current_sha256": current,
        "tokens_per_request": args.tokens,
        "engine": info,
        "samples": samples,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--model", choices=REVISIONS, default="Qwen/Qwen3.5-0.8B-Base")
    parser.add_argument("--tokens", choices=(128, 256), type=int, default=128)
    parser.add_argument("--repeats", type=int, default=4)
    options = parser.parse_args()
    with os.fdopen(os.dup(1), "w") as output:
        os.dup2(2, 1)  # keep native engine and worker logs off JSON stdout
        try:
            print(json.dumps(asyncio.run(run(options)), allow_nan=False), file=output, flush=True)
        except Exception as exc:
            print(json.dumps({"ok": False, "parity": False, "error": str(exc)}), file=output)
            raise SystemExit(1) from None
