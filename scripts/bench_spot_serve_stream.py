"""Synthetic batched logits -> D2H -> isolated Flash stream_generate replay, not model TPS."""

import argparse
import asyncio
import gc
import hashlib
import json
import sys
from pathlib import Path
from statistics import median
from time import perf_counter
from types import ModuleType
from types import SimpleNamespace as Obj
from unittest.mock import patch

from flash.serving.src.engine import generation

REFERENCE = "9a80ea3fd4ca34afd7258006ea693e605c2286577ac3ed90136802b9192dda3f"  # 95bef359
PROMPT = [11, 12, 13]
VOCAB = 2048


def produce(expected, repeats, report):
    import torch

    n = len(expected)
    target = (torch.arange(n, device="cuda") * 37 + 17) % VOCAB
    logits = torch.empty((n, VOCAB), device="cuda")
    host = torch.empty(n, dtype=torch.long, pin_memory=True)
    start, mid, end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
    gpu, copy = [], []
    for trial in range(repeats + 1):
        start.record()
        ids = logits.zero_().scatter_(1, target[:, None], 1.0).argmax(1)
        mid.record()
        host.copy_(ids, non_blocking=True)
        end.record()
        end.synchronize()
        tokens = host.tolist()
        if tokens != expected:
            raise ValueError(f"CUDA token mismatch on trial {trial}")
        if trial:
            gpu.append(start.elapsed_time(mid))
            copy.append(mid.elapsed_time(end))
    if min(gpu + copy) <= 0:
        raise ValueError("invalid CUDA interval")
    report.update(device=torch.cuda.get_device_name(), logits_ms=gpu, d2h_ms=copy)
    return tokens


def owner(ids, texts):
    outputs = []
    for i, (token, text) in enumerate(zip(ids, texts, strict=True), 1):
        reason = "length" if i == len(ids) else None
        delta = Obj(index=0, text=text, token_ids=[token], finish_reason=reason)
        outputs.append(Obj(outputs=[delta], prompt_token_ids=PROMPT, num_cached_tokens=2))

    async def generate(*args, **kwargs):
        for output in outputs:
            yield output

    return Obj(
        engine=Obj(generate=generate),
        base_model="synthetic",
        _lora_request=lambda *_: asyncio.sleep(0, (None, None)),
        _lora_request_attestation=lambda *_: None,
        _enforce_expected_checkpoint=lambda *_: "base",
        _thinking_default=lambda *_: False,
        _structured_outputs_state=lambda *_: (None, None, None),
        _prepare_prompt_input=lambda *_: asyncio.sleep(0, {"prompt_token_ids": PROMPT}),
        _close_prompt_images=lambda *_: None,
        _replica_identifier=lambda: "local",
        _self_heal_if_dead=lambda *_: None,
    )


async def replay(module, engine, ids, texts):
    n = len(ids)
    payload = {"model_id": "synthetic", "prompt": "example", "max_tokens": n}
    gc.collect()
    start = perf_counter()
    events = [event async for event in module.stream_generate(engine, payload)]
    elapsed = perf_counter() - start
    ready, *deltas, finished, final = events
    if (
        ready["type"] != "ready"
        or ready["prompt_token_ids"] != PROMPT
        or ready["completion_token_ids"] != ids[:1]
    ):
        raise ValueError("invalid ready event")
    for i, event in enumerate(events):
        if (
            event["completion_tokens"] != min(n, max(i, 1))
            or event["prompt_tokens"] != len(PROMPT)
            or event["cached_tokens"] != 2
            or not event["cached_tokens_reported"]
            or event["reasoning_tokens"] != 0
        ):
            raise ValueError(f"usage mismatch at {i}")
    for event, token, text in zip(deltas, ids, texts, strict=True):
        if (
            event["type"] != "delta"
            or event["index"] != 0
            or event["logprobs"] is not None
            or event["text"] != text
            or event["token_ids"] != [token]
        ):
            raise ValueError("delta mismatch")
    choice = {"index": 0, "text": "".join(texts), "token_ids": ids, "finish_reason": "length"}
    if (
        finished["type"] != "choice_finished"
        or finished["index"] != 0
        or finished["finish_reason"] != "length"
        or final["type"] != "final"
        or final["model_id"] != payload["model_id"]
        or not final["ok"]
        or final["choices"] != [choice]
        or final["completion_token_ids"] != ids
        or final["prompt_token_ids"] != PROMPT
    ):
        raise ValueError("terminal mismatch")
    return elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--cpu-smoke", action="store_true")
    parser.add_argument("--tokens", type=int, default=32768)
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()
    n, repeats = args.tokens, args.repeats
    if n < 1 or repeats < 1:
        raise ValueError("tokens and repeats must be positive")
    source = args.reference.read_bytes()
    current = hashlib.sha256(Path(generation.__file__).read_bytes()).hexdigest()
    if hashlib.sha256(source).hexdigest() != REFERENCE or current == REFERENCE:
        raise ValueError("expected 95bef359 generation.py and distinct current source")
    baseline = ModuleType("baseline")
    exec(compile(source, str(args.reference), "exec"), baseline.__dict__)
    report = {"cpu_smoke": args.cpu_smoke, "tokens": n, "reference": "95bef359"}
    report.update(current_sha256=current, vocab=VOCAB, workload="synthetic_stream_generate_replay")
    expected = [(37 * i + 17) % VOCAB for i in range(n)]
    ids = expected if args.cpu_smoke else produce(expected, repeats, report)
    texts = [f" {i:03x}" for i in ids]
    engine = owner(ids, texts)
    modules = {"reference": baseline, "current": generation}
    samples = {name: [] for name in modules}
    stub = {
        "vllm": Obj(SamplingParams=Obj),
        "vllm.sampling_params": Obj(RequestOutputKind=Obj(DELTA=1)),
    }
    with patch.dict(sys.modules, stub), asyncio.Runner() as runner:
        for trial in range(1 if args.cpu_smoke else repeats + 1):
            for name in reversed(modules) if trial % 2 else modules:
                seconds = runner.run(replay(modules[name], engine, ids, texts))
                if trial:
                    samples[name].append(seconds)
    if not args.cpu_smoke:
        rates = {name: n / median(times) for name, times in samples.items()}
        report.update(host_seconds=samples, host_tokens_s=rates)
        report["host_speedup"] = rates["current"] / rates["reference"]
    return {**report, "parity": True}


if __name__ == "__main__":
    try:
        print(json.dumps(main(), allow_nan=False))
    except Exception as exc:
        print(json.dumps({"error": str(exc), "parity": False}))
        sys.exit(1)
