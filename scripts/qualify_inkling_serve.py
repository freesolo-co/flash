"""Offline single-H100 hosted-worker probe. Pass the pinned local snapshot directory only."""

import asyncio
import os
import sys
import tempfile
from pathlib import Path
from uuid import uuid4

import httpx
import torch

from flash.adapters.targets import resolve_lora_targeting
from flash.core.inkling import INKLING_ID, INKLING_REVISION
from flash.engine.worker.verl.checkpoints import stamp_adapter_dir_provenance
from flash.serving.lambda_cloud.worker import create_app, worker_for
from flash.serving.src.engine.support import _adapter_source_cache_dir
from flash.serving.src.io.responses import openai_chat_completion
from flash.serving.src.io.schemas import AdapterRecord, internal_adapter_payload
from flash.serving.src.store import settings


def base_record():
    return AdapterRecord(
        model_id=INKLING_ID,
        base_model=INKLING_ID,
        repo_id=INKLING_ID,
        serve_base_model=True,
        thinking=False,
    )


def adapter_record(org="qualification", rank=64, revision="a"):
    record = AdapterRecord(
        model_id="probe/final",
        run_id="probe",
        checkpoint="probe/final",
        org_id=org,
        base_model=INKLING_ID,
        repo_id="offline/adapter",
        thinking=True,
        lora_rank=rank,
        artifact_revision=revision * 40,
        artifact_digest=revision * 64,
        artifact_fingerprint="0" * 64,
    )
    record.artifact_fingerprint = record.immutable_fingerprint()
    return record


def save_delta(model, record):
    # A deterministic, nonzero native adapter. Verify actual logits, not just its receipt.
    torch.manual_seed(82)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if ".lora_B." in name:
                parameter.normal_(std=0.002)
    path = _adapter_source_cache_dir(settings.ADAPTER_CACHE_DIR, record)
    model.save_pretrained(path, save_embedding_layers=False)
    # Exercise the same export boundary as published SFT and GRPO adapters.
    targeting = resolve_lora_targeting(INKLING_ID, algorithm="sft", multimodal=False)
    stamp_adapter_dir_provenance(
        str(path), INKLING_ID, INKLING_REVISION, exclude_modules=targeting.exclude_modules
    )
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if ".lora_B." in name:
                parameter.zero_()
    return path


async def generate(client, record, **overrides):
    request = {"generation_id": uuid4().hex}
    payload = {
        "model_id": record.model_id,
        "n": 1,
        "max_tokens": 192,
        "messages": [
            {"role": "user", "content": "What is 17 times 3? Reply with just the number."}
        ],
        "chat_template_kwargs": {"enable_thinking": True},
        **overrides,
    }
    body = {
        **request,
        "record": internal_adapter_payload(record),
        "payload": payload,
        "expected_checkpoint": record.checkpoint,
    }
    stop = asyncio.Event()

    async def renew():
        while not stop.is_set():
            try:
                await asyncio.wait_for(stop.wait(), timeout=1)
            except TimeoutError:
                (await client.post("/lease", json=request)).raise_for_status()

    (await client.post("/lease", json=request)).raise_for_status()
    async with asyncio.TaskGroup() as group:
        group.create_task(renew())
        try:
            result = await client.post("/generate", json=body)
        finally:
            stop.set()
    result.raise_for_status()
    return result.json()


async def probe(client, engine):
    health = await client.get("/health")
    health.raise_for_status()
    assert health.json()["capacity"] == 1
    logits = []

    def capture(_module, _inputs, output):
        if not logits:
            logits.append(output[0, -1].detach().float().cpu())

    hook = engine.model.get_base_model().lm_head.register_forward_hook(capture)
    base, delta = base_record(), adapter_record()
    original = await generate(client, base)
    first = logits.pop()
    public = openai_chat_completion(
        completion_id="probe", created=0, model_id=INKLING_ID, generation=original, provenance=None
    )
    assert public["choices"][0]["message"]["content"].strip().rstrip(".") == "51"
    assert original["finish_reason"] == "stop"
    assert 0 < original["reasoning_tokens"] < original["completion_tokens"]
    assert original["completion_tokens"] == len(original["token_ids"])
    await asyncio.to_thread(save_delta, engine.model, delta)
    register = await client.post("/register", json={"record": internal_adapter_payload(delta)})
    register.raise_for_status()
    adapted = await generate(
        client, delta, max_tokens=2, chat_template_kwargs={"enable_thinking": False}
    )
    changed = logits.pop()
    assert adapted["lora_request_adapter"] == adapted["checkpoint"] == delta.model_id
    assert adapted["thinking"]
    assert adapted["prompt_token_ids"] == original["prompt_token_ids"]
    assert torch.isfinite(changed).all()
    assert not torch.equal(first, changed)
    restored = await generate(client, base)
    hook.remove()
    torch.testing.assert_close(logits.pop(), first, rtol=0, atol=0)
    assert restored["token_ids"] == original["token_ids"]
    assert "lora_request_adapter" not in restored
    print(
        "Inkling hosted HTTP passed: base / LoRA / base",
        {
            "tokens": original["completion_tokens"],
            "max_logit_delta": (first - changed).abs().max().item(),
            "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
        },
        flush=True,
    )


async def main(path):
    os.environ["HF_HUB_OFFLINE"] = "1"
    engine = worker_for(INKLING_ID)
    engine.snapshot = path
    token = uuid4().hex
    app = create_app(engine, token)
    with tempfile.TemporaryDirectory() as cache:
        settings.ADAPTER_CACHE_DIR = Path(cache)
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="https://worker",
                headers={"Authorization": f"Bearer {token}"},
            ) as client,
        ):
            await probe(client, engine)


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 2 or not Path(sys.argv[1]).is_dir():
        raise SystemExit("Run without -O and pass one pinned Inkling snapshot directory")
    asyncio.run(main(sys.argv[1]))
