"""Spot preemption: draining workers hand generations back and the router resumes them elsewhere."""

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from flash.serving.lambda_cloud.transport import WorkerError, check_response
from flash.serving.lambda_cloud.worker import Drain, create_app
from flash.serving.src.io.schemas import internal_adapter_payload
from flash.serving.vm import host as host_module
from flash.serving.vm.resume import MAX_STREAM_RESUMES, StreamProgress
from tests.serving import test_serve_structured_outputs as structured_helpers
from tests.serving.test_lambda_worker import fake_engine
from tests.serving.test_vm_host import (
    MODEL,
    FakeTransport,
    force_lambda,
    lambda_pool_with,
    make_pool,
    run,
)

modal_app_module = structured_helpers.modal_app_module


# ---- engine: resume continues a generation --------------------------------------------------------
class _DecodingTok(structured_helpers._Tok):
    def decode(self, token_ids, skip_special_tokens=True):
        return "".join(chr(value) for value in token_ids)


class _RecordingEngine:
    def __init__(self, batches):
        self.batches = batches
        self.prompts, self.sampling = [], []

    async def generate(self, prompt_input, sampling_params, request_id, **_kwargs):
        self.prompts.append(prompt_input)
        self.sampling.append(sampling_params)
        for batch in self.batches:
            yield batch


def _batch(tokens, text, finish=None, prompt=None):
    return SimpleNamespace(
        outputs=[SimpleNamespace(index=0, text=text, token_ids=tokens, finish_reason=finish)],
        prompt_token_ids=prompt,
        num_cached_tokens=0,
    )


def _resumed_engine(modal_app_module, batches):
    eng = structured_helpers._engine(modal_app_module)
    eng.tokenizer = _DecodingTok()
    eng.engine = _RecordingEngine(batches)
    return eng


def _stream(eng, payload, **kwargs):
    record = internal_adapter_payload(eng.registry.get(None, "r1"))

    async def collect():
        return [e async for e in eng._stream_generate(payload, record, **kwargs)]

    return asyncio.run(collect())


def test_resume_appends_sent_tokens_and_reports_one_generation(modal_app_module):
    prompt = [ord(c) for c in "hi"]
    sent = [ord(c) for c in "abc"]
    eng = _resumed_engine(
        modal_app_module,
        [
            _batch([ord("d")], "d", prompt=prompt + sent),
            _batch([ord("e")], "e", "stop", prompt=prompt + sent),
        ],
    )
    events = _stream(
        eng,
        {"model_id": "r1", "prompt": "hi", "max_tokens": 10},
        resume={"token_ids": sent, "text": "abc"},
    )
    assert eng.engine.prompts[0]["prompt_token_ids"][-3:] == sent
    assert eng.engine.sampling[0].max_tokens == 7
    deltas = [e["text"] for e in events if e["type"] == "delta"]
    assert deltas == ["d", "e"]  # nothing the client already has is repeated
    final = events[-1]
    assert final["type"] == "final"
    assert final["choices"][0]["text"] == "abcde"
    assert final["choices"][0]["token_ids"] == [*sent, ord("d"), ord("e")]
    # usage is the whole generation: the original prompt once, every completion token
    assert final["prompt_tokens"] == 2
    assert final["completion_tokens"] == 5
    assert final["prompt_token_ids"] == prompt


def test_resume_emits_text_the_failed_worker_held_back(modal_app_module):
    sent = [ord(c) for c in "abcd"]
    eng = _resumed_engine(modal_app_module, [_batch([ord("e")], "e", "stop", prompt=[1, *sent])])
    events = _stream(
        eng,
        {"model_id": "r1", "prompt": "x", "max_tokens": 10},
        resume={"token_ids": sent, "text": "ab"},  # "cd" was never released
    )
    assert [e["text"] for e in events if e["type"] == "delta"] == ["cd", "e"]
    assert events[-1]["choices"][0]["text"] == "abcde"


def test_resume_with_tools_emits_the_parsers_held_back_text():
    from flash.serve.runtime.tool_calls import ToolCallStreamParser
    from flash.serving.src.engine.generation import ReasoningTokenCounter, _seed_resume

    owner = SimpleNamespace(tokenizer=_DecodingTok())
    payload = SimpleNamespace(stop="END")
    parsers = {0: ToolCallStreamParser(())}
    choice = {0: {"text": "", "token_ids": [], "finish_reason": None}}
    ids = [ord(c) for c in "hello"]
    held = _seed_resume(
        owner, payload, ids, "hel", choice, [], ReasoningTokenCounter(None), parsers
    )
    assert held == "lo"  # generated, not yet released by the stop buffer, not a tool call


@pytest.mark.parametrize(
    ("payload", "resume", "match"),
    [
        ({"n": 2, "temperature": 0.7}, {"token_ids": [1], "text": ""}, "single-choice"),
        ({"max_tokens": 3}, {"token_ids": [1, 2, 3], "text": ""}, "no tokens left"),
        ({}, {"token_ids": [], "text": ""}, "token ids"),
        ({}, {"token_ids": ["x"], "text": ""}, "token ids"),
        (
            {"structured_outputs": {"regex": r"\d+"}},
            {"token_ids": [1], "text": ""},
            "structured",
        ),
        ({"frequency_penalty": 0.5}, {"token_ids": [1], "text": ""}, "penalty"),
        ({"presence_penalty": -0.5}, {"token_ids": [1], "text": ""}, "penalty"),
    ],
)
def test_unsupported_resumes_are_refused(modal_app_module, payload, resume, match):
    eng = _resumed_engine(modal_app_module, [_batch([1], "x", "stop", prompt=[1])])
    with pytest.raises(ValueError, match=match):
        _stream(eng, {"model_id": "r1", "prompt": "hi", **payload}, resume=resume)
    assert eng.engine.prompts == []  # refused before any GPU work


def _two_batches(first_finish=None):
    return [
        _batch([ord("a")], "a", first_finish, prompt=[1]),
        _batch([ord("b")], "b", "stop", prompt=[1]),
    ]


def test_engine_migrates_between_native_batches_only(modal_app_module):
    eng = _resumed_engine(modal_app_module, _two_batches())
    events = _stream(eng, {"model_id": "r1", "prompt": "x"}, migrate_check=lambda: True)
    # the whole first batch went out, then the hand-back; the second batch was never read
    assert [e["type"] for e in events] == ["ready", "delta", "migrate"]


def test_engine_never_migrates_a_finished_choice(modal_app_module):
    eng = _resumed_engine(modal_app_module, [_batch([ord("a")], "a", "stop", prompt=[1])])
    events = _stream(eng, {"model_id": "r1", "prompt": "x"}, migrate_check=lambda: True)
    assert [e["type"] for e in events] == ["ready", "delta", "choice_finished", "final"]


@pytest.mark.parametrize(
    ("stop", "generated", "refused"),
    [
        ("END", "the EN", True),  # the resume point may sit inside "END"
        (["xyz", "END"], "the E", True),
        ("END", "the end", False),
        ("END", "helloEND", True),  # the stop was generated: the generation already ended
        ("END", "the ", False),
    ],
)
def test_resume_is_refused_inside_a_stop_sequence(modal_app_module, stop, generated, refused):
    tokens = [ord(c) for c in generated]
    eng = _resumed_engine(modal_app_module, [_batch([ord("!")], "!", "stop", prompt=[1])])
    payload = {"model_id": "r1", "prompt": "hi", "max_tokens": 50, "stop": stop}
    resume = {"token_ids": tokens, "text": generated}
    if refused:
        with pytest.raises(ValueError, match="stop sequence"):
            _stream(eng, payload, resume=resume)
    else:
        assert _stream(eng, payload, resume=resume)[-1]["type"] == "final"


# ---- router: progress and resume -----------------------------------------------------------------
def test_progress_tracks_what_the_client_received():
    progress = StreamProgress()
    assert progress.forward({"type": "ready"})
    assert progress.forward({"type": "delta", "index": 0, "text": "ab", "token_ids": [1, 2]})
    assert progress.forward({"type": "usage_progress", "index": 0, "token_ids": [3]})
    assert not progress.forward({"type": "ready"})  # a resumed engine's second ready
    assert progress.resume() == {"token_ids": [1, 2, 3], "text": "ab"}
    assert progress.request({"x": 1}) == {"x": 1, "resume": progress.resume()}
    assert progress.can_resume()
    progress.forward({"type": "delta", "index": 1, "text": "", "token_ids": [9]})
    assert not progress.can_resume()  # multi-choice streams are not resumed


def test_a_resume_target_that_starts_over_is_refused():
    progress = StreamProgress()
    progress.forward({"type": "ready"})
    progress.forward({"type": "delta", "text": "ab", "token_ids": [1, 2]})
    progress.begin_resume(WorkerError("gone"))
    # an older engine ignores ``resume``: its ready carries no confirmation
    with pytest.raises(ValueError, match="did not continue"):
        progress.forward({"type": "ready"})


def test_resumed_usage_keeps_the_original_cache_and_timings():
    progress = StreamProgress()
    usage = {
        "cached_tokens": 30,
        "cached_tokens_reported": True,
        "time_to_first_token_seconds": 0.2,
    }
    progress.forward({"type": "ready", **usage, "inference_time_seconds": 0.2})
    progress.forward(
        {"type": "delta", "text": "a", "token_ids": [1], **usage, "inference_time_seconds": 5.0}
    )
    progress.begin_resume(WorkerError("gone"))
    assert progress.forward({"type": "ready", "resumed": 1}) is None
    resumed = progress.forward(
        {
            "type": "final",
            "cached_tokens": 0,  # the resume target's cache was cold
            "cached_tokens_reported": True,
            "time_to_first_token_seconds": 1.5,
            "queue_wait_seconds": 0.4,  # the original reported none
            "inference_time_seconds": 2.0,
        }
    )
    assert resumed["cached_tokens"] == 30
    assert resumed["time_to_first_token_seconds"] == 0.2
    assert "queue_wait_seconds" not in resumed
    assert resumed["inference_time_seconds"] == 7.0


def test_a_reserved_pool_never_resumes_on_modal(tmp_path, monkeypatch):
    async def go():
        pool, _ = make_pool(tmp_path)
        force_lambda(pool)
        original = WorkerError("gone", 502)
        lp = lambda_pool_with(
            pool,
            {"a": _BreakingTransport("a", [_broken([_delta("ab", [1, 2])], original)])},
        )
        lp.replicas["a"].reserved_slot = 1  # a reserved (exclusive) pool
        monkeypatch.setattr(host_module, "RESUME_WAIT_SECONDS", 0.05)

        async def modal_resume(*args):
            raise AssertionError("a reserved pool must not fall back to Modal")
            yield

        monkeypatch.setattr(pool, "_modal_resume_stream", modal_resume)
        with pytest.raises(WorkerError) as raised:
            await _collect(pool)
        assert raised.value is original

    run(go())


class _StreamTransport(FakeTransport):
    """Records each stream request body."""

    def __init__(self, owner, results):
        super().__init__(owner, results)
        self.bodies = []

    async def stream(self, body):
        self.bodies.append(body)
        async for event in super().stream(body):
            yield event


def _broken(events, error):
    """A worker stream that yields ``events`` and then fails with ``error``."""

    class _Broken(list):
        pass

    result = _Broken(events)
    result.error = error
    return result


class _BreakingTransport(_StreamTransport):
    async def stream(self, body):
        self.bodies.append(body)
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        for event in result:
            yield event
        if getattr(result, "error", None) is not None:
            raise result.error


def _delta(text, tokens):
    return {"type": "delta", "index": 0, "text": text, "token_ids": tokens}


def _collect(pool):
    async def go():
        return [
            e async for e in pool.stream_generate(MODEL, SimpleNamespace(generation_id="g"), None)
        ]

    return go()


@pytest.mark.parametrize(
    "failure",
    [
        WorkerError("draining", 503, migrated=True),  # preemption notice
        WorkerError("connection lost", 502),  # the VM vanished mid-stream
    ],
)
def test_stream_resumes_on_another_worker_after_output(tmp_path, failure):
    async def go():
        pool, engine = make_pool(tmp_path)
        force_lambda(pool)
        first = _BreakingTransport(
            "a", [_broken([{"type": "ready"}, _delta("Hel", [1, 2])], failure)]
        )
        second = _BreakingTransport(
            "b",
            [
                [
                    {"type": "ready", "resumed": 2},
                    _delta("lo", [3]),
                    {"type": "choice_finished"},
                    {"type": "final"},
                ]
            ],
        )
        lp = lambda_pool_with(pool, {"a": first, "b": second})
        lp.replicas["b"].in_flight = 1  # "a" is picked first
        events = await _collect(pool)
        assert [e["type"] for e in events] == [
            "ready",
            "delta",
            "delta",
            "choice_finished",
            "final",
        ]
        assert "".join(e.get("text", "") for e in events) == "Hello"
        assert second.bodies[0]["resume"] == {"token_ids": [1, 2], "text": "Hel"}
        assert "resume" not in first.bodies[0]
        assert engine.calls == []

    run(go())


def test_stream_resume_stops_after_the_limit(tmp_path):
    async def go():
        pool, _ = make_pool(tmp_path)
        force_lambda(pool)
        failure = WorkerError("draining", 503, migrated=True)

        class Migrating(_StreamTransport):
            async def stream(self, body):  # continues what it is given, then migrates again
                self.bodies.append(body)
                resumed = len((body.get("resume") or {}).get("token_ids", []))
                yield {"type": "ready", **({"resumed": resumed} if resumed else {})}
                yield _delta("x", [resumed])
                raise failure

        transports = {owner: Migrating(owner, []) for owner in "abc"}
        lambda_pool_with(pool, transports)
        with pytest.raises(WorkerError, match="draining"):
            await _collect(pool)
        attempts = sum(len(t.bodies) for t in transports.values())
        assert attempts == MAX_STREAM_RESUMES + 1

    run(go())


def test_refused_resume_reports_the_original_failure(tmp_path):
    async def go():
        pool, _ = make_pool(tmp_path)
        force_lambda(pool)
        original = WorkerError("connection lost", 502)
        lp = lambda_pool_with(
            pool,
            {
                "a": _BreakingTransport("a", [_broken([_delta("x", [1])], original)]),
                "b": _BreakingTransport("b", [ValueError("resume is not supported")]),
            },
        )
        lp.replicas["b"].in_flight = 1
        with pytest.raises(WorkerError) as raised:
            await _collect(pool)
        assert raised.value is original

    run(go())


def test_a_lone_worker_resumes_on_modal(tmp_path, monkeypatch):
    async def go():
        pool, _ = make_pool(tmp_path)
        force_lambda(pool)
        lambda_pool_with(
            pool,
            {
                "a": _BreakingTransport(
                    "a",
                    [_broken([{"type": "ready"}, _delta("ab", [1, 2])], WorkerError("gone", 502))],
                )
            },
        )
        seen = []

        async def modal_resume(base_model, body, progress):
            seen.append(progress.resume())
            yield {"type": "ready", "resumed": 2}
            yield _delta("c", [3])
            yield {"type": "final"}

        monkeypatch.setattr(pool, "_modal_resume_stream", modal_resume)
        events = await _collect(pool)
        assert seen == [{"token_ids": [1, 2], "text": "ab"}]
        assert [e["type"] for e in events] == ["ready", "delta", "delta", "final"]

    run(go())


def test_failures_before_output_keep_the_single_retry(tmp_path):
    async def go():
        pool, _ = make_pool(tmp_path)
        force_lambda(pool)
        lp = lambda_pool_with(
            pool,
            {
                "a": _BreakingTransport("a", [WorkerError("draining", 502, retryable=True)]),
                "b": _BreakingTransport("b", [[{"type": "final"}]]),
            },
        )
        lp.replicas["b"].in_flight = 1
        assert await _collect(pool) == [{"type": "final"}]
        assert "resume" not in lp.replicas["b"].transport.bodies[0]

    run(go())


# ---- transport ------------------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["migrate", "draining"])
def test_a_draining_worker_refusal_is_retryable_and_migrated(kind):
    response = httpx.Response(503, json={"kind": kind})
    with pytest.raises(WorkerError) as raised:
        check_response(response)
    assert raised.value.retryable
    assert raised.value.migrated


def test_migrated_survives_pickling():
    import pickle

    error = pickle.loads(pickle.dumps(WorkerError("x", 503, migrated=True)))
    assert error.migrated
    assert error.status_code == 503


# ---- worker drain ---------------------------------------------------------------------------------
BODY = {
    "payload": {"model_id": "m", "prompt": "test"},
    "record": {"model_id": "m"},
    "expected_checkpoint": None,
    "generation_id": "g1",
}


def _draining_app(engine):
    drain = Drain()
    return drain, create_app(engine, "private", drain=drain)


def test_draining_worker_refuses_new_generations_but_renews_running_ones():
    drain, app = _draining_app(fake_engine())
    headers = {"Authorization": "Bearer private"}
    with TestClient(app) as client:
        assert client.post("/lease", json={"generation_id": "old"}, headers=headers).json() == {
            "ok": True
        }
        drain.start(grace=60)
        assert client.get("/health", headers=headers).json()["draining"] is True
        refused = client.post("/lease", json={"generation_id": "new"}, headers=headers)
        assert refused.status_code == 503
        assert refused.json() == {"kind": "draining"}
        renewed = client.post("/lease", json={"generation_id": "old"}, headers=headers)
        assert renewed.json() == {"ok": True}


def test_worker_gives_the_engine_its_drain_state_as_migrate_check():
    engine = fake_engine()
    checks = []

    async def stream(*args, migrate_check, **kwargs):
        yield {"type": "ready"}
        checks.append(migrate_check())
        drain.migrate_at = 0  # the drain grace runs out mid-generation
        checks.append(migrate_check())
        yield {"type": "migrate"}

    engine._stream_generate = stream
    drain, app = _draining_app(engine)
    headers = {"Authorization": "Bearer private"}
    with TestClient(app) as client:
        client.post("/lease", json={"generation_id": "g1"}, headers=headers)
        lines = client.post("/stream", json=BODY, headers=headers).text.splitlines()
    assert checks == [False, True]
    assert [json.loads(line)["type"] for line in lines] == ["ready", "migrate"]


def test_worker_forwards_resume_to_the_engine():
    engine = fake_engine()
    seen = {}

    async def stream(*args, **kwargs):
        seen.update(kwargs)
        yield {"type": "final"}

    engine._stream_generate = stream
    _, app = _draining_app(engine)
    headers = {"Authorization": "Bearer private"}
    resume = {"token_ids": [1], "text": "a"}
    with TestClient(app) as client:
        client.post("/lease", json={"generation_id": "g1"}, headers=headers)
        client.post("/stream", json={**BODY, "resume": resume}, headers=headers)
        client.post("/lease", json={"generation_id": "g2"}, headers=headers)
        client.post("/stream", json={**BODY, "generation_id": "g2"}, headers=headers)
    assert seen["resume"] == resume


def test_migrating_worker_hands_back_buffered_generations():
    engine = fake_engine()

    async def slow(*args):
        await asyncio.sleep(5)
        return {"text": "late"}

    engine._generate = slow
    drain, app = _draining_app(engine)
    headers = {"Authorization": "Bearer private"}
    with TestClient(app) as client:
        client.post("/lease", json={"generation_id": "g1"}, headers=headers)
        drain.migrate_at = 0
        response = client.post("/generate", json=BODY, headers=headers)
    assert response.status_code == 503
    assert response.json() == {"kind": "migrate"}


def test_resume_is_refused_after_an_end_of_sequence_token(modal_app_module):
    eng = _resumed_engine(modal_app_module, [_batch([1], "x", "stop", prompt=[1])])
    eng.tokenizer.eos_token_id = 7
    with pytest.raises(ValueError, match="already end"):
        _stream(eng, {"model_id": "r1", "prompt": "hi"}, resume={"token_ids": [5, 7], "text": ""})
    assert eng.engine.prompts == []
