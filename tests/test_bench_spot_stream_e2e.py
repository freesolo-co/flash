"""Run the real Flash consumer on CPU with a stub at the stock vLLM boundary."""

import asyncio
import hashlib
import os
import sys
from types import SimpleNamespace as Obj

import pytest

from scripts import bench_spot_stream_e2e as bench

MODEL = "Qwen/Qwen3.5-0.8B-Base"


@pytest.fixture
def setup_engine(monkeypatch):
    state = Obj(starts=0, stops=0, active=0, peak=0, requests=[], drift=None)

    async def generate(prompt, sampling, request_id):
        assert sampling.temperature == 0
        assert sampling.ignore_eos
        assert sampling.output_kind == "delta"
        assert sampling.max_tokens == 128
        assert request_id not in {r[0] for r in state.requests}
        state.requests.append((request_id, prompt["prompt"]))
        number = len(state.requests)
        state.active += 1
        state.peak = max(state.peak, state.active)
        await asyncio.sleep(0)
        state.active -= 1
        # Empty text can legitimately produce usage_progress, then a coalesced delta.
        ids = list(range(1, 128))
        text = " real text"
        if number == 4 and state.drift == "text":
            text += "!"
        if number == 4 and state.drift == "ids":
            ids[0] += 1
        for tokens, delta, reason in [([0], "", None), (ids, text, "length")]:
            choice = Obj(index=0, text=delta, token_ids=tokens, finish_reason=reason)
            yield Obj(outputs=[choice], prompt_token_ids=[42, 43], num_cached_tokens=0)

    def shutdown():
        state.stops += 1

    def build(settings):
        assert settings.model == "/local/snapshot"
        assert not settings.enable_prefix_caching
        state.starts += 1
        return Obj(generate=generate, shutdown=shutdown)

    def snapshot(model, *, revision, local_files_only):
        assert model == MODEL
        assert revision == bench.REVISIONS[MODEL]
        assert local_files_only
        assert os.environ["HF_HUB_OFFLINE"] == "1"
        return "/local/snapshot"

    monkeypatch.setattr(os, "environ", os.environ.copy())
    cuda = Obj(device_count=lambda: 1, get_device_name=lambda: "stub")
    vllm = Obj(
        __version__="0.23.0",
        AsyncEngineArgs=Obj,
        AsyncLLMEngine=Obj(from_engine_args=build),
        SamplingParams=Obj,
    )
    monkeypatch.setitem(sys.modules, "torch", Obj(cuda=cuda))
    monkeypatch.setitem(sys.modules, "huggingface_hub", Obj(snapshot_download=snapshot))
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(
        sys.modules, "vllm.sampling_params", Obj(RequestOutputKind=Obj(DELTA="delta"))
    )
    source = b"from flash.serving.src.engine.generation import stream_generate"
    monkeypatch.setattr(bench, "REFERENCE", hashlib.sha256(source).hexdigest())
    args = Obj(model=MODEL, reference=Obj(read_bytes=lambda: source), tokens=128, repeats=2)
    return args, state


def test_shared_engine_and_alternating_pairs(setup_engine):
    args, state = setup_engine
    report = asyncio.run(bench.run(args))
    assert report["parity"]
    assert state.starts == state.stops == 1
    assert len(state.requests) == 2 * (1 + args.repeats) * (1 + 8)
    assert state.peak == 8
    for n in (1, 8):
        rows = [row for row in report["samples"] if row["concurrency"] == n]
        assert [r["trial"] for r in rows] == [1, 1, 2, 2]
        assert [r["arm"] for r in rows] == ["current", "reference", "reference", "current"]
        for row in rows:
            assert row["output_tokens"] == n * 128
            assert row["prompt_tokens"] == n * 2
            assert len(row["ttft_s"]) == n
            assert 0 < max(row["ttft_s"]) <= row["elapsed_s"]
            assert row["output_tokens_s"] == n * 128 / row["elapsed_s"]


@pytest.mark.parametrize("drift", ["text", "ids"])
def test_exact_parity_and_teardown(setup_engine, drift):
    args, state = setup_engine
    state.drift = drift
    with pytest.raises(ValueError, match="output mismatch"):
        asyncio.run(bench.run(args))
    assert state.stops == 1


def test_reject_bad_usage(setup_engine, monkeypatch):
    args, state = setup_engine
    original = bench.generation.stream_generate

    async def corrupt(*args):
        async for event in original(*args):
            if event["type"] == "usage_progress":
                event["completion_tokens"] += 1
            yield event

    monkeypatch.setattr(bench.generation, "stream_generate", corrupt)
    with pytest.raises(ValueError, match="completion usage"):
        asyncio.run(bench.run(args))
    assert state.stops == 1


def test_reject_untrusted_reference_before_exec():
    with pytest.raises(ValueError, match="95bef359"):
        bench.consumers(Obj(read_bytes=lambda: b"raise AssertionError"))
