"""Unit tests for the serving side of intelligent routing (flash.serving.src.routing, prompt)."""

from __future__ import annotations

import asyncio
import json
import math
from typing import Any

import httpx
import pytest
from fastapi import HTTPException

from flash.routing import prompt
from flash.serving.app.authorization_response import _authorize_response
from flash.serving.src.routing.config import ModelRef, RouterConfig, is_router_model_id, router_slug
from flash.serving.src.routing.decision import decide, yes_probability
from flash.serving.src.routing.request_log import (
    MAX_BATCH_BYTES,
    MAX_BATCH_ROWS,
    MAX_STORED_PAYLOAD_BYTES,
    RouterRequestLog,
)
from flash.serving.src.routing.resolve import RouterResolver
from flash.serving.src.routing.services import build_routing_services
from flash.serving.src.routing.stream_capture import StreamCapture, relay

# --- prompt -------------------------------------------------------------------------------------


def test_scorer_messages_match_the_contract_text() -> None:
    messages = prompt.scorer_messages(
        "cheap-model", "gpt-5", {"messages": [{"role": "user", "content": "hello"}]}
    )
    assert messages == [
        {
            "role": "system",
            "content": "You decide whether a candidate model can answer a request as well as the "
            "reference model. Reply with only Y or N.",
        },
        {
            "role": "user",
            "content": "Candidate model: cheap-model\nReference model: gpt-5\n\nRequest:\nuser: hello",
        },
    ]


def test_render_request_includes_tool_names_parts_and_calls() -> None:
    rendered = prompt.render_request(
        {
            "messages": [
                {"role": "system", "content": "be brief"},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "what is this"},
                        {"type": "image_url", "image_url": {"url": "data:..."}},
                    ],
                },
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"function": {"name": "lookup", "arguments": '{"q":"x"}'}, "id": "c1"}
                    ],
                },
                {"role": "tool", "content": "result"},
                "not a message",
            ],
            "tools": [{"type": "function", "function": {"name": "lookup"}}, {"type": "other"}],
        }
    )
    assert rendered == (
        "tools: lookup\n"
        "system: be brief\n"
        "user: what is this\n[image_url]\n"
        "assistant: tool calls: lookup\n"
        "tool: result"
    )


def test_render_request_keeps_only_the_last_6000_characters() -> None:
    body = {
        "messages": [{"role": "user", "content": "a" * 7000 + "END"}],
        "tools": [{"type": "function", "function": {"name": "lookup"}}],
    }
    rendered = prompt.render_request(body)
    assert len(rendered) == prompt.MAX_REQUEST_CHARS
    assert rendered.startswith("tools: lookup\n")  # the tools line survives truncation
    assert rendered.endswith("END")


# --- ids and config -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model_id", "slug"),
    [
        ("router/support", "support"),
        ("router/final", None),
        ("router/step-42", None),
        ("router/step-01", None),
        ("router/step-two", "step-two"),
        ("router/a", None),  # slug needs at least two characters
        ("router/Upper", None),
        ("router/-x", None),
        ("Qwen/Qwen3.5-9B", None),
        ("run-1/final", None),
        (None, None),
    ],
)
def test_router_slug(model_id: Any, slug: str | None) -> None:
    assert router_slug(model_id) == slug
    assert is_router_model_id(model_id) is (slug is not None)


@pytest.mark.parametrize("checkpoint", ["run-1/final", "router/final", "router/step-32"])
def test_router_checkpoint_ids_still_require_a_generation(checkpoint: str) -> None:
    class Resp:
        status_code = 200

        def json(self) -> dict[str, Any]:
            return {"orgId": "org-A"}

    assert _authorize_response(Resp(), "router/support").principal.orgId == "org-A"
    with pytest.raises(HTTPException):
        _authorize_response(Resp(), checkpoint)


def test_model_ref_prices_and_cost() -> None:
    ref = ModelRef.from_json(
        {
            "provider": "OpenAI",
            "model": " gpt-5 ",
            "input_usd_per_mtok": 2,
            "output_usd_per_mtok": 8,
        }
    )
    assert (ref.provider, ref.model, ref.label) == ("openai", "gpt-5", "openai:gpt-5")
    assert ref.price_per_mtok == 10.0
    assert ref.cost_micro_usd(1000, 500) == 6000
    assert ref.cost_micro_usd(None, 5) is None
    unpriced = ModelRef.from_json({"provider": "freesolo", "model": "m"})
    assert unpriced.is_freesolo
    assert unpriced.price_per_mtok == math.inf
    assert unpriced.cost_micro_usd(1, 1) is None
    for bad, message in (
        ({"provider": "x"}, "model is required"),
        ({"model": "m"}, "provider is required"),
        ("nope", "must be an object"),
        ({"provider": "x", "model": "m", "input_usd_per_mtok": -1}, "non-negative"),
    ):
        with pytest.raises(ValueError, match=message):
            ModelRef.from_json(bad)


def _config(**overrides: Any) -> RouterConfig:
    body = {
        "id": "r1",
        "slug": "support",
        "current": {
            "provider": "openai",
            "model": "big",
            "input_usd_per_mtok": 5,
            "output_usd_per_mtok": 15,
        },
        "candidates": [
            {
                "provider": "freesolo",
                "model": "mid",
                "input_usd_per_mtok": 1,
                "output_usd_per_mtok": 2,
            },
            {
                "provider": "freesolo",
                "model": "cheap",
                "input_usd_per_mtok": 0.1,
                "output_usd_per_mtok": 0.2,
            },
            {"provider": "openai", "model": "unscored"},
        ],
        "enabled": True,
        "mode": "save",
        "scorer_model": "scorer/final",
        "thresholds": {"mid": 0.5, "cheap": 0.9, "bogus": "x"},
        "round_id": "round-9",
        **overrides,
    }
    return RouterConfig.from_json(body, org_id="org-A")


def test_router_config_parses_resolve_body() -> None:
    config = _config()
    assert config.org_id == "org-A"
    assert config.mode == "save"
    assert config.round_id == "round-9"
    assert [c.model for c in config.candidates] == ["mid", "cheap", "unscored"]
    assert config.thresholds == {"mid": 0.5, "cheap": 0.9}
    defaults = _config(mode=None, scorer_model="", thresholds=None, candidates=None)
    assert defaults.mode == "balanced"
    assert defaults.scorer_model is None
    assert defaults.thresholds == {}
    assert defaults.candidates == ()
    with pytest.raises(ValueError, match="router id is required"):
        RouterConfig.from_json({"slug": "x"}, org_id="o")


# --- decision -----------------------------------------------------------------------------------


def _completion(p_yes: float | None, *, tokens: tuple[str, str] = ("Y", "N")) -> dict[str, Any]:
    if p_yes is None:
        return {"choices": [{"logprobs": None}]}
    top = [
        {"token": tokens[0], "logprob": math.log(p_yes)},
        {"token": tokens[1], "logprob": math.log(1 - p_yes)},
        {"token": "maybe", "logprob": math.log(0.5)},
    ]
    return {"choices": [{"logprobs": {"content": [{"token": "Y", "top_logprobs": top}]}}]}


def test_yes_probability_normalizes_over_y_and_n() -> None:
    assert yes_probability(_completion(0.3)) == pytest.approx(0.3)
    assert yes_probability(_completion(0.3, tokens=(" Y", "N "))) == pytest.approx(0.3)
    with pytest.raises(ValueError, match="no logprobs"):
        yes_probability(_completion(None))
    with pytest.raises(ValueError, match="no probability on Y or N"):
        yes_probability(_completion(0.3, tokens=("a", "b")))
    with pytest.raises(ValueError, match="no logprobs"):
        yes_probability({"choices": []})


class Scorer:
    def __init__(self, p: dict[str, float], delay: float = 0.0, fail: bool = False) -> None:
        self.p, self.delay, self.fail = p, delay, fail
        self.asked: list[str] = []

    async def __call__(self, scorer_model: str, messages: list[dict[str, str]]) -> dict[str, Any]:
        candidate = messages[1]["content"].split("\n")[0].removeprefix("Candidate model: ")
        self.asked.append(candidate)
        await asyncio.sleep(self.delay)
        if self.fail:
            raise RuntimeError("scorer down")
        return _completion(self.p[candidate])


def test_decide_scores_cheapest_first_and_stops_at_first_acceptance() -> None:
    scorer = Scorer({"cheap": 0.95, "mid": 0.99})
    decision = asyncio.run(decide(_config(), {"messages": []}, scorer))
    assert scorer.asked == ["cheap"]  # cheapest scored candidate first; unscored one skipped
    assert decision.target.model == "cheap"
    assert decision.reason == "scorer_accepted"
    assert decision.as_json() == {
        "p": {"cheap": pytest.approx(0.95)},
        "mode": "save",
        "round_id": "round-9",
        "reason": "scorer_accepted",
    }


def test_decide_falls_through_to_next_candidate_then_current() -> None:
    scorer = Scorer({"cheap": 0.5, "mid": 0.6})
    decision = asyncio.run(decide(_config(), {"messages": []}, scorer))
    assert scorer.asked == ["cheap", "mid"]
    assert decision.target.model == "mid"

    scorer = Scorer({"cheap": 0.5, "mid": 0.4})
    decision = asyncio.run(decide(_config(), {"messages": []}, scorer))
    assert decision.target.model == "big"
    assert decision.reason == "below_threshold"
    assert set(decision.p) == {"cheap", "mid"}


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [({"enabled": False}, "routing_disabled"), ({"scorer_model": None}, "no_scorer")],
)
def test_decide_without_routing_uses_current_without_scoring(
    overrides: dict[str, Any], reason: str
) -> None:
    scorer = Scorer({})
    decision = asyncio.run(decide(_config(**overrides), {"messages": []}, scorer))
    assert decision.target.model == "big"
    assert decision.reason == reason
    assert scorer.asked == []


def test_decide_scorer_failure_and_timeout_fall_back_to_current() -> None:
    failed = asyncio.run(decide(_config(), {}, Scorer({}, fail=True)))
    assert failed.target.model == "big"
    assert failed.reason == "scorer_error"
    slow = asyncio.run(
        decide(_config(), {}, Scorer({"cheap": 1.0}, delay=1.0), timeout_seconds=0.01)
    )
    assert slow.target.model == "big"
    assert slow.reason == "scorer_timeout"


# --- resolver -----------------------------------------------------------------------------------

RESOLVE_BODY = {
    "id": "r1",
    "slug": "support",
    "current": {"provider": "openai", "model": "gpt-5"},
    "candidates": [],
    "enabled": False,
}


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_default_resolver_does_not_share_inflight_lookups() -> None:
    responses = iter([RESOLVE_BODY, {**RESOLVE_BODY, "id": "r2"}])

    async def handler(request: httpx.Request) -> httpx.Response:
        body = next(responses)
        await asyncio.sleep(0)
        return httpx.Response(200, json=body)

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            resolver = RouterResolver("https://b.test/", "key", client=client)
            first, second = await asyncio.gather(
                resolver.resolve("org-A", "support"), resolver.resolve("org-A", "support")
            )
            assert first is not None
            assert second is not None
            assert {first.id, second.id} == {"r1", "r2"}

    asyncio.run(run())


def _resolver(handler: Any, clock: Clock) -> RouterResolver:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return RouterResolver("https://b.test/", "key", client=client, ttl_seconds=30, clock=clock)


def test_opt_in_resolver_caches_for_30_seconds_and_coalesces_misses() -> None:
    calls: list[dict[str, Any]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content))
        assert str(request.url) == "https://b.test/api/routing/internal/resolve"
        assert request.headers["authorization"] == "Bearer key"
        await asyncio.sleep(0.01)
        return httpx.Response(200, json=RESOLVE_BODY)

    clock = Clock()

    async def run() -> None:
        resolver = _resolver(handler, clock)
        first, second = await asyncio.gather(
            resolver.resolve("org-A", "support"), resolver.resolve("org-A", "support")
        )
        assert first is second
        assert first is not None
        assert first.org_id == "org-A"
        clock.now = 29.0
        await resolver.resolve("org-A", "support")
        assert len(calls) == 1
        clock.now = 31.0
        await resolver.resolve("org-A", "support")
        await resolver.resolve("org-B", "support")
        assert len(calls) == 3
        await resolver.aclose()

    asyncio.run(run())
    assert calls[0] == {"org_id": "org-A", "slug": "support"}


def test_expired_live_config_is_never_used_on_failed_refresh() -> None:
    responses: list[httpx.Response] = [
        httpx.Response(404),
        httpx.Response(200, json={**RESOLVE_BODY, "enabled": True}),
        httpx.Response(500),
        httpx.Response(200, json={"id": "r1"}),  # malformed
        httpx.Response(200, json={**RESOLVE_BODY, "slug": "wrong"}),
        httpx.Response(200, json=RESOLVE_BODY),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return responses.pop(0)

    clock = Clock()

    async def run() -> None:
        resolver = _resolver(handler, clock)
        assert await resolver.resolve("org-A", "support") is None
        clock.now = 100.0
        found = await resolver.resolve("org-A", "support")
        assert found is not None
        assert found.enabled
        clock.now = 130.0
        for _ in range(3):
            with pytest.raises(HTTPException) as exc:
                await resolver.resolve("org-A", "support")
            assert exc.value.status_code == 503
            assert exc.value.headers == {"Retry-After": "1"}
        refreshed = await resolver.resolve("org-A", "support")
        assert refreshed is not None
        assert not refreshed.enabled
        await resolver.aclose()

    asyncio.run(run())


# --- request log --------------------------------------------------------------------------------


def _log(handler: Any, **kwargs: Any) -> RouterRequestLog:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return RouterRequestLog("https://b.test", "key", client=client, **kwargs)


def test_request_log_posts_batches_of_at_most_100() -> None:
    batches: list[list[dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://b.test/api/routing/internal/requests"
        batches.append(json.loads(request.content)["requests"])
        return httpx.Response(200, json={})

    async def run() -> None:
        log = _log(handler, flush_interval_seconds=0.01)
        for i in range(250):
            log.record({"id": i})
        await asyncio.sleep(0.2)
        await log.aclose()

    asyncio.run(run())
    assert all(len(batch) <= MAX_BATCH_ROWS for batch in batches)
    assert [row["id"] for batch in batches for row in batch] == list(range(250))


def test_request_log_drops_when_full_or_failing_and_flushes_on_close() -> None:
    posted: list[int] = []
    fail = {"on": True}

    def handler(request: httpx.Request) -> httpx.Response:
        rows = json.loads(request.content)["requests"]
        if fail["on"]:
            return httpx.Response(500)
        posted.extend(row["id"] for row in rows)
        return httpx.Response(200)

    async def run() -> None:
        log = _log(handler, max_queued=3, flush_interval_seconds=60.0)
        for i in range(5):
            log.record({"id": i})  # never raises, even when full
        assert log.dropped == 2
        await log.flush()  # backend failure drops the batch, no exception
        assert log.dropped == 5
        fail["on"] = False
        log.record({"id": 9})
        await asyncio.sleep(0)
        await log.aclose()  # pending rows are flushed on shutdown

    asyncio.run(run())
    assert posted == [9]


def test_request_log_nulls_payloads_the_backend_would_not_store() -> None:
    posted: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        posted.extend(json.loads(request.content)["requests"])
        return httpx.Response(200)

    async def run() -> None:
        log = _log(handler, flush_interval_seconds=60.0)
        big = "x" * (MAX_STORED_PAYLOAD_BYTES + 1)
        log.record({"id": 1, "request_payload": {"p": big}, "response_payload": {"ok": True}})
        await log.aclose()

    asyncio.run(run())
    assert posted == [{"id": 1, "request_payload": None, "response_payload": {"ok": True}}]


def test_request_log_bounds_queued_bytes_and_batch_bytes() -> None:
    batches: list[list[int]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        batches.append([row["id"] for row in json.loads(request.content)["requests"]])
        return httpx.Response(200)

    payload = {"p": "x" * (MAX_STORED_PAYLOAD_BYTES - 64)}

    async def run() -> None:
        log = _log(handler, max_queued_bytes=4 * 1024 * 1024, flush_interval_seconds=60.0)
        for i in range(10):
            log.record({"id": i, "request_payload": payload})
        assert log.dropped == 3  # ~512 KiB rows: only 7 fit in 4 MiB
        await log.aclose()

        log = _log(handler, max_queued_bytes=1 << 40, flush_interval_seconds=60.0)
        for i in range(40):
            log.record({"id": i, "request_payload": payload})
        await log.aclose()

    asyncio.run(run())
    assert batches[0] == list(range(7))
    rest = batches[1:]
    assert [i for batch in rest for i in batch] == list(range(40))
    assert all(len(batch) * MAX_STORED_PAYLOAD_BYTES <= MAX_BATCH_BYTES for batch in rest)
    assert len(rest) > 1


def test_request_log_record_outside_event_loop_never_raises() -> None:
    log = _log(lambda request: httpx.Response(200))
    log.record({"id": 1})
    assert log.dropped == 1


def test_build_routing_services_requires_backend_wiring() -> None:
    from types import SimpleNamespace

    assert build_routing_services(SimpleNamespace(backend_url="", internal_key="k")) is None
    assert (
        build_routing_services(SimpleNamespace(backend_url="https://b", internal_key=None)) is None
    )
    services = build_routing_services(SimpleNamespace(backend_url="https://b/", internal_key="k"))
    assert services is not None
    asyncio.run(services.aclose())


# --- stream capture -----------------------------------------------------------------------------


def _sse(chunk: dict[str, Any]) -> bytes:
    return b"data: " + json.dumps(chunk).encode() + b"\n\n"


def test_stream_capture_rewrites_model_and_reassembles_split_chunks() -> None:
    raw = (
        _sse({"model": "gpt-5", "choices": [{"index": 0, "delta": {"content": "Hel"}}]})
        + _sse(
            {
                "model": "gpt-5",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "content": "lo",
                            "reasoning_content": "hmm",
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "c1",
                                    "type": "function",
                                    "function": {"name": "look", "arguments": '{"a"'},
                                }
                            ],
                        },
                    }
                ],
            }
        )
        + _sse(
            {
                "model": "gpt-5",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"tool_calls": [{"index": 0, "function": {"arguments": ":1}"}}]},
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 4, "completion_tokens": 3},
            }
        )
        + b": keepalive\n\ndata: not-json\n\ndata: [DONE]\n\n"
    )
    pieces = [raw[i : i + 7] for i in range(0, len(raw), 7)]
    done: list[Any] = []

    async def source():
        for piece in pieces:
            yield piece

    async def run() -> bytes:
        capture = StreamCapture(model="router/support")
        out = b""
        async for data in relay(source(), capture, lambda c, f: done.append((c, f))):
            out += data
        return out

    out = asyncio.run(run())
    assert b"gpt-5" not in out
    assert out.count(b'"model":"router/support"') == 3
    assert b": keepalive\n" in out
    assert b"data: not-json\n" in out
    assert out.endswith(b"data: [DONE]\n\n")
    capture, failure = done[0]
    assert failure is None
    payload = capture.response_payload()
    message = payload["choices"][0]["message"]
    assert message["content"] == "Hello"
    assert message["reasoning_content"] == "hmm"
    assert message["tool_calls"] == [
        {"id": "c1", "type": "function", "function": {"name": "look", "arguments": '{"a":1}'}}
    ]
    assert payload["choices"][0]["finish_reason"] == "tool_calls"
    assert payload["usage"] == {"prompt_tokens": 4, "completion_tokens": 3}


def test_relay_reports_failures_and_unterminated_tail() -> None:
    done: list[Any] = []

    async def failing():
        yield b'data: {"choices":[{"index":0,"delta":{"content":"x"}}],"error":{"m":1}}'
        raise RuntimeError("engine died")

    def done_hook(capture: StreamCapture, failure: BaseException | None) -> None:
        done.append(failure)

    async def run(out: list[bytes]) -> None:
        out.extend([data async for data in relay(failing(), StreamCapture(), done_hook)])

    out: list[bytes] = []
    with pytest.raises(RuntimeError, match="engine died"):
        asyncio.run(run(out))
    assert out == []  # the unterminated line is held until the stream ends
    assert isinstance(done[0], RuntimeError)

    async def tail_only():
        yield b'data: {"choices":[{"index":0,"delta":{"content":"x"}}]}'

    async def run_tail() -> tuple[bytes, StreamCapture]:
        capture = StreamCapture()
        out = b""
        async for data in relay(tail_only(), capture, lambda c, f: None):
            out += data
        return out, capture

    tail, capture = asyncio.run(run_tail())
    assert tail.startswith(b"data: ")
    assert capture.response_payload()["choices"][0]["message"]["content"] == "x"
