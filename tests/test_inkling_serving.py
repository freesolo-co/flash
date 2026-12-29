"""Exercise hosted HTTP admission against actual native tiny PEFT models, not a vLLM stub."""

import asyncio
import json
import os
import threading
from pathlib import Path

import httpx
import pytest

from flash.core.catalog import INKLING_ID
from flash.serving.lambda_cloud.worker import create_app, worker_for
from flash.serving.src.engine import inkling
from flash.serving.src.io.responses import openai_chat_completion
from flash.serving.src.io.schemas import internal_adapter_payload
from flash.serving.src.store import settings

torch = pytest.importorskip("torch")
pytest.importorskip("transformers.models.inkling2_loop")
pytest.importorskip("peft")

from flash.engine.worker.train.sft.child.inkling_model import attach_lora, load_delta
from scripts.qualify_inkling_serve import adapter_record, base_record, generate, save_delta
from tests.test_inkling_model import tiny_model


class Tokenizer:
    eos_token_id = 2
    pad_token_id = 0
    all_special_ids = (0, 2, 3, 4, 5, 6)

    def convert_tokens_to_ids(self, token):
        return {
            "<|message_model|>": 3,
            "<|content_text|>": 4,
            "<|content_thinking|>": 5,
            "<|end_message|>": 6,
        }[token]

    def apply_chat_template(self, messages, **kwargs):
        return [7, 8 if kwargs["reasoning_effort"] == "high" else 9, 10]

    def encode(self, text, **kwargs):
        return [7] * len(text)

    def decode(self, ids):
        return "".join(map(str, ids))


def _model(rank=64, alpha=64):
    model = attach_lora(tiny_model(), rank, alpha)
    model.get_base_model().activation_checkpointing_disable()
    return model.eval().requires_grad_(False)


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def hosted(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "ADAPTER_CACHE_DIR", tmp_path)
    monkeypatch.setattr(inkling, "_load_native", lambda _: (_model(), Tokenizer()))
    engine = worker_for(INKLING_ID)
    app = create_app(engine, "secret")
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="https://worker",
            headers={"Authorization": "Bearer secret"},
        ) as client,
    ):
        yield client, engine


@pytest.mark.anyio
async def test_http_tenant_and_base_isolation(hosted):
    client, engine = hosted
    assert (await client.get("/health", headers={"Authorization": "bad"})).status_code == 401
    health = (await client.get("/health")).json()
    assert health["capacity"] == 1
    assert health["configured_gpu"] == "H100"
    assert (await client.post("/stream", json={})).status_code == 400
    first, second = adapter_record("tenant-a", 2), adapter_record("tenant-b", 5, "b")
    expected = []
    inputs = torch.tensor([[7, 8, 10]])
    with torch.no_grad(), engine.model.disable_adapter():
        original = engine.model(input_ids=inputs).logits[:, -1].clone()
    for record in [first, second]:
        reference = _model(record.lora_rank, 7)
        # save_delta reseeds B, so reload the exact persisted values for the independent run.
        directory = save_delta(reference, record)
        assert (
            json.loads((directory / "adapter_config.json").read_text())["target_modules"]
            == "all-linear"
        )
        load_delta(reference, directory)
        expected.append(reference(input_ids=inputs).logits[:, -1].clone())
        response = await client.post("/register", json={"record": internal_adapter_payload(record)})
        response.raise_for_status()
    assert not torch.equal(expected[0], expected[1])
    actual = []
    hook = engine.model.get_base_model().register_forward_hook(
        lambda _module, _inputs, output: actual.append(output.logits[:, -1].clone())
    )
    for record, logits in [
        (first, expected[0]),
        (second, expected[1]),
        (first, expected[0]),
        (base_record(), original),
    ]:
        result = await generate(client, record, max_tokens=1)
        assert result["prompt_token_ids"] == [7, 8, 10]
        assert result.get("lora_request_adapter") == record.checkpoint
        torch.testing.assert_close(actual.pop(), logits, rtol=1e-5, atol=1e-6)
    hook.remove()
    trained = await generate(
        client, first, max_tokens=1, chat_template_kwargs={"enable_thinking": False}
    )
    assert trained["thinking"] is True
    base = await generate(
        client, base_record(), max_tokens=1, chat_template_kwargs={"enable_thinking": False}
    )
    assert base["prompt_token_ids"] == [7, 9, 10]
    raw = await generate(
        client, base_record(), messages=None, prompt="abc", max_tokens=3, seed=7, temperature=0.7
    )
    repeat = await generate(
        client, base_record(), messages=None, prompt="abc", max_tokens=3, seed=7, temperature=0.7
    )
    assert raw["token_ids"] == repeat["token_ids"]
    removed = await client.post(
        "/unregister", json={"org_id": first.org_id, "model_id": first.model_id}
    )
    assert removed.json()["removed"] == first.model_id
    with pytest.raises(httpx.HTTPStatusError, match="400"):
        await generate(client, first, max_tokens=1)
    other = await generate(client, second, max_tokens=1)
    assert other["checkpoint"] == second.model_id


@pytest.mark.anyio
async def test_http_rejects_invalid_inputs_and_bindings(hosted):
    client, _ = hosted
    forged = internal_adapter_payload(adapter_record())
    forged["org_id"] = "another-tenant"
    assert (await client.post("/register", json={"record": forged})).status_code == 400
    record = base_record()
    body = {
        "record": internal_adapter_payload(record),
        "generation_id": "id",
        "payload": {"model_id": INKLING_ID, "prompt": "test", "max_tokens": 1},
    }
    assert (await client.post("/generate", json=body)).status_code == 504
    for patch in (
        {"expected_checkpoint": "other/final"},
        {"record": {**body["record"], "base_model": "other"}},
    ):
        await client.post("/lease", json={"generation_id": "id"})
        response = await client.post("/generate", json={**body, **patch})
        assert response.status_code == 400
    for kwargs in (
        {"max_tokens": 2046},
        {"n": 2},
        {"stop": ["end"]},
        {"logprobs": True},
        {"messages": [{"role": "user", "content": "<|message_model|>"}]},
        {"messages": [{"role": "user", "content": [{"type": "image"}]}]},
        {"chat_template_kwargs": {"reasoning_effort": "high"}},
    ):
        with pytest.raises(httpx.HTTPStatusError, match="400"):
            await generate(client, record, **kwargs)
    valid = await generate(client, record, messages=None, prompt="a" * 2047, max_tokens=1)
    assert valid["prompt_tokens"] == 2047


@pytest.mark.anyio
async def test_public_chat_through_native_vm(hosted, tmp_path, monkeypatch):
    from contextlib import asynccontextmanager
    from types import SimpleNamespace

    from flash.serving.src.engine import inkling_config
    from tests.serving import test_base_model_serving as public
    from tests.serving import test_nebius_fleet as fleet

    private, engine = hosted
    monkeypatch.setenv("FLASH_VM_NEBIUS_SPOT", "serve")
    monkeypatch.setenv("FLASH_VM_NEBIUS_SPOT_MODELS", INKLING_ID)
    monkeypatch.setenv("FLASH_VM_LAMBDA_CONTROL", "1")
    monkeypatch.setenv(inkling_config.PRICE_ENV, "1,2")
    host = fleet._host(tmp_path, fleet.settings(fleet.US), "integration")
    host.leading = host.active = True
    calls = []

    async def call(route, body):
        assert route == "/generate"
        assert body["payload"]["messages"][0]["role"] == "system"
        lease = await private.post("/lease", json={"generation_id": body["generation_id"]})
        lease.raise_for_status()
        response = await private.post(route, json=body)
        response.raise_for_status()
        calls.append(response.json())
        return calls[-1]

    @asynccontextmanager
    async def acquire(*args):
        yield SimpleNamespace(owner="local", transport=SimpleNamespace(call=call))

    monkeypatch.setattr(host.pools[INKLING_ID], "acquire", acquire)
    delta = adapter_record(rank=2)
    delta.deployment_generation = "generation-a"
    save_delta(_model(2, 4), delta)
    store = public.RecordingUsageStore()
    app = public.build_serving_app(
        host,
        public.AdapterRouter([base_record(), delta]),
        internal_key=public.INTERNAL_KEY,
        chat_authorizer=public.FakeAuthorizer(delta.org_id),
        usage_store=store,
        rate_limiter=public.allow_offline_inference,
    )
    # Force marker tokens only at the final logits; generation, PEFT, the VM payload,
    # native decoding and the public billable usage event all execute normally.
    sequence = [3, 5, 7, 8, 6, 3, 4, 9, 6, 2]
    tokens = iter(sequence * 2)

    def force(_module, _inputs, output):
        output.logits[:, -1].fill_(-1000)
        output.logits[:, -1, next(tokens)] = 1000

    hook = engine.model.get_base_model().register_forward_hook(force)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="https://public"
    ) as client:
        for model_id, thinking in [(INKLING_ID, False), (delta.model_id, True)]:
            response = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer test"},
                json={
                    "model": model_id,
                    "temperature": 0,
                    "max_tokens": 12,
                    "messages": [
                        {"role": "developer", "content": "Answer briefly."},
                        {"role": "user", "content": [{"type": "text", "text": "hello"}]},
                    ],
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            assert response.status_code == 200, response.text
            assert response.json()["choices"][0]["message"] == {
                "role": "assistant",
                "content": "9",
                "reasoning_content": "78",
            }
            assert calls[-1]["thinking"] is thinking
            assert calls[-1]["token_ids"] == sequence
            assert store.finalized[-1].target.public_model_id == model_id
            assert store.finalized[-1].target.artifact_fingerprint == (
                delta.artifact_fingerprint if model_id == delta.model_id else None
            )
            assert store.finalized[-1].facts.reasoning_tokens == 2
    hook.remove()
    assert len(store.finalized) == 2


@pytest.mark.anyio
async def test_private_abort_stops_generation(hosted, monkeypatch):
    client, _ = hosted
    entered = threading.Event()
    original = inkling._generate_native

    def wait_for_abort(*args):
        entered.set()
        assert args[-1].wait(3)
        return original(*args)

    monkeypatch.setattr(inkling, "_generate_native", wait_for_abort)
    req = {"generation_id": "abort-me"}
    (await client.post("/lease", json=req)).raise_for_status()
    task = asyncio.create_task(
        client.post(
            "/generate",
            json={
                **req,
                "record": internal_adapter_payload(base_record()),
                "payload": {"model_id": INKLING_ID, "prompt": "abc", "max_tokens": 1},
            },
        )
    )
    assert await asyncio.to_thread(entered.wait, 2)
    (await client.post("/abort", json=req)).raise_for_status()
    assert (await task).status_code == 504
    assert (await client.get("/health")).json()["running"] == 0


@pytest.mark.anyio
async def test_cancel_does_not_release_native_slot(hosted, monkeypatch):
    client, engine = hosted
    entered, release, second = threading.Event(), threading.Event(), threading.Event()
    original = inkling._generate_native

    def slow(*args):
        if not entered.is_set():
            entered.set()
            release.wait(3)
        else:
            second.set()
        return original(*args)

    monkeypatch.setattr(inkling, "_generate_native", slow)
    task = asyncio.create_task(
        engine._generate(
            {"model_id": INKLING_ID, "prompt": "x"},
            internal_adapter_payload(base_record()),
            None,
            "first",
        )
    )
    assert await asyncio.to_thread(entered.wait, 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    following = asyncio.create_task(generate(client, base_record(), max_tokens=1))
    await asyncio.sleep(0.05)
    assert not second.is_set()
    release.set()
    await following
    assert second.is_set()


def test_raw_peft_targets_must_match_the_resident_slot(tmp_path):
    model = _model()
    _model(2, 4).save_pretrained(tmp_path, save_embedding_layers=False)
    config = tmp_path / "adapter_config.json"
    cfg = json.loads(config.read_text())
    targets = cfg["target_modules"]
    assert isinstance(targets, list)
    inkling._install(model, tmp_path, 2)
    for invalid in (".*", targets[:-1], [*targets, "lm_head"], [*targets, {}]):
        config.write_text(json.dumps({**cfg, "target_modules": invalid}))
        with pytest.raises(ValueError, match="metadata"):
            inkling._install(model, tmp_path, 2)


def test_adapter_rejects_nonfinite_or_malformed(monkeypatch, tmp_path):
    from safetensors.torch import load_file, save_file

    monkeypatch.setattr(settings, "ADAPTER_CACHE_DIR", tmp_path)
    model = _model()
    directory = save_delta(_model(2, 4), adapter_record(rank=2))
    with pytest.raises(ValueError, match="metadata"):
        inkling._install(model, directory, 4)
    path = directory / "adapter_model.safetensors"
    tensors = {key: value.clone() for key, value in load_file(path).items()}
    key = next(iter(tensors))
    save_file({**tensors, "unexpected.weight": torch.zeros(1)}, path)
    with pytest.raises(ValueError, match="inventory"):
        inkling._install(model, directory, 2)
    save_file({**tensors, key: tensors[key][:1].clone()}, path)
    with pytest.raises(ValueError, match="factors"):
        inkling._install(model, directory, 2)
    tensors[key].fill_(float("nan"))
    save_file(tensors, path)
    with pytest.raises(ValueError, match="factors"):
        inkling._install(model, directory, 2)
    tensors.popitem()
    save_file(tensors, path)
    with pytest.raises(ValueError, match="inventory"):
        inkling._install(model, directory, 2)
    path.write_bytes(b"truncated")
    with pytest.raises(ValueError, match="adapter file"):
        inkling._install(model, directory, 2)


def test_parse_thought_and_truncated_thought_when_thinking_disabled():
    thought = [3, 5, 7, 8]
    assert inkling._parse(Tokenizer(), thought, chat=True) == ("", "78", 2)
    assert inkling._parse(Tokenizer(), [7, 8], chat=True) == ("", None, 0)
    parsed = inkling._parse(Tokenizer(), [*thought, 6, 3, 4, 9, 6, 2], chat=True)
    assert parsed == ("9", "78", 2)
    generation = {
        "thinking": False,
        "choices": [{"index": 0, "text": parsed[0], "reasoning_content": parsed[1]}],
        "prompt_tokens": 3,
        "completion_tokens": 10,
        "reasoning_tokens": 2,
    }
    reply = openai_chat_completion(
        completion_id="c", created=0, model_id=INKLING_ID, generation=generation, provenance=None
    )
    assert reply["choices"][0]["message"] == {
        "role": "assistant",
        "content": "9",
        "reasoning_content": "78",
    }
    assert reply["usage"]["completion_tokens_details"] == {"reasoning_tokens": 2}


def test_official_tokenizer_response():
    from transformers import PreTrainedTokenizerFast

    if not (path := os.getenv("FLASH_INKLING_TOKENIZER_DIR")):
        pytest.skip("no official tokenizer")
    tok = PreTrainedTokenizerFast.from_pretrained(Path(path), local_files_only=True)
    thought = "a thought"
    ids = tok.encode(
        f"<|message_model|><|content_thinking|>{thought}<|end_message|><|message_model|><|content_text|>51<|end_message|>"
        + tok.eos_token
    )
    assert inkling._parse(tok, ids, chat=True) == ("51", thought, len(tok.encode(thought)))
