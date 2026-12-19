"""``model: "router/<slug>"`` on /v1/chat/completions, end to end through the serving app.

The backend (resolve, upstream forwarder, request log) is an httpx MockTransport; the GPU pool is a
fake that answers the scorer checkpoint with Y/N logprobs and everything else with plain text.
"""

from __future__ import annotations

import asyncio
import json
import math
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
from fastapi import HTTPException, status
from fastapi.testclient import TestClient

from flash.schema import parse_checkpoint_ref
from flash.serve.contract.provenance import immutable_binding_fingerprint
from flash.serving.src.accounting.usage import AuthorizedTraffic, principal_for_external_org
from flash.serving.src.http.rate_limit import allow_offline_inference
from flash.serving.src.http.routed_chat import ROUTED_MODEL_HEADER
from flash.serving.src.http.router import AdapterRouter, build_serving_app
from flash.serving.src.io.schemas import AdapterRecord
from flash.serving.src.routing.request_log import RouterRequestLog
from flash.serving.src.routing.resolve import RouterResolver
from flash.serving.src.routing.services import RoutingServices
from flash.serving.src.routing.upstream import UpstreamClient
from tests.serving.conftest import RecordingUsageStore, attest

QWEN = "Qwen/Qwen3.5-9B"
SCORER = "scorer-run/final"
INTERNAL_KEY = "fs-internal"
BACKEND = "https://backend.test"
ORG = "org-A"


def _scorer_record() -> AdapterRecord:
    values = {
        "model_id": SCORER,
        "repo_id": "org/scorer-run",
        "base_model": QWEN,
        "org_id": ORG,
        "checkpoint": SCORER,
        "status": "ready",
        "thinking": False,
        "run_id": "scorer-run",
        "checkpoint_step": None,
        "artifact_revision": "a" * 40,
        "artifact_digest": "b" * 64,
        "lora_rank": 16,
        "deployment_generation": "generation-a",
    }
    values["artifact_fingerprint"] = immutable_binding_fingerprint(values)
    return AdapterRecord.model_validate(values)


def _base_record() -> AdapterRecord:
    return AdapterRecord(
        model_id=QWEN,
        repo_id=QWEN,
        base_model=QWEN,
        serve_base_model=True,
        thinking=False,
        org_id=None,
        status="ready",
    )


class FakePool:
    def __init__(self, p_yes: float = 0.8, scorer_delay: float = 0.0) -> None:
        self.p_yes = p_yes
        self.scorer_delay = scorer_delay
        self.calls: list[tuple[str, Any]] = []

    async def generate(self, base_model, payload, record, *, expected_checkpoint=None):
        self.calls.append((record.model_id, payload))
        if record.model_id == SCORER:
            await asyncio.sleep(self.scorer_delay)
            top = [
                {"token": "Y", "logprob": math.log(self.p_yes), "bytes": [89]},
                {"token": "N", "logprob": math.log(1 - self.p_yes), "bytes": [78]},
            ]
            choice = {
                "index": 0,
                "text": "Y",
                "finish_reason": "length",
                "logprobs": [{**top[0], "top_logprobs": top}],
            }
            return attest(
                record,
                {
                    "text": "Y",
                    "choices": [choice],
                    "thinking": False,
                    "reasoning_tokens": 0,
                    "finish_reason": "length",
                    "prompt_tokens": 40,
                    "completion_tokens": 1,
                    "request_id": payload.generation_id,
                    "checkpoint": record.model_id,
                },
            )
        return attest(
            record,
            {
                "text": "local answer",
                "thinking": False,
                "reasoning_tokens": 0,
                "finish_reason": "stop",
                "prompt_tokens": 3,
                "completion_tokens": 2,
                "request_id": payload.generation_id,
                "checkpoint": "",
            },
        )

    async def stream_generate(self, base_model, payload, record, *, expected_checkpoint=None):
        self.calls.append((record.model_id, payload))
        yield attest(
            record,
            {
                "type": "ready",
                "checkpoint": "",
                "thinking": False,
                "prompt_tokens": 3,
                "completion_tokens": 0,
                "request_id": payload.generation_id,
            },
        )
        yield {"type": "delta", "text": "local "}
        yield {"type": "delta", "text": "stream"}
        yield {
            "type": "final",
            "finish_reason": "stop",
            "prompt_tokens": 3,
            "completion_tokens": 2,
            "reasoning_tokens": 0,
            "request_id": payload.generation_id,
            "checkpoint": "",
        }

    async def register(self, base_model, record) -> None:  # pragma: no cover
        pass

    async def unregister(self, *a, **k) -> None:  # pragma: no cover
        pass


class FakeAuthorizer:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.api_key_id: str | None = None
        self.local_org = ORG

    async def __call__(self, token, model_id, scope=None):
        self.calls.append(model_id)
        org = ORG if model_id == "router/support" else self.local_org
        generation = "generation-a" if parse_checkpoint_ref(model_id) is not None else None
        return AuthorizedTraffic(principal_for_external_org(org), generation, self.api_key_id)


class RecordingLog(RouterRequestLog):
    def __init__(self) -> None:
        super().__init__(BACKEND, INTERNAL_KEY)
        self.rows: list[dict[str, Any]] = []

    def record(self, row: dict[str, Any]) -> None:
        self.rows.append(row)


class Backend:
    """MockTransport handler for resolve + upstream."""

    def __init__(self, config: dict[str, Any] | None) -> None:
        self.config = config
        self.resolves: list[dict[str, Any]] = []
        self.upstream: list[tuple[dict[str, Any], httpx.Headers]] = []
        self.upstream_status = 200
        self.upstream_stream_body = (
            'data: {"id":"x","model":"gpt-5","choices":[{"index":0,"delta":{"content":"ext"}}]}\n\n'
            'data: {"id":"x","model":"gpt-5","choices":[{"index":0,"delta":{"content":" ans"},'
            '"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":2}}\n\n'
            "data: [DONE]\n\n"
        )

    def __call__(self, request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == f"Bearer {INTERNAL_KEY}"
        body = json.loads(request.content)
        if request.url.path == "/api/routing/internal/resolve":
            self.resolves.append(body)
            if self.config is None:
                return httpx.Response(404, json={"detail": "not found"})
            return httpx.Response(200, json=self.config)
        assert request.url.path == "/api/routing/internal/upstream"
        self.upstream.append((body, request.headers))
        if self.upstream_status != 200:
            return httpx.Response(self.upstream_status, json={"error": {"message": "bad key"}})
        if body["stream"]:
            return httpx.Response(
                200,
                content=self.upstream_stream_body.encode(),
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-ext",
                "object": "chat.completion",
                "model": body["body"]["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "external answer"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 4},
            },
        )


def _config(*, enabled: bool = True, scorer: str | None = SCORER, tau: float = 0.5):
    return {
        "id": "router-1",
        "slug": "support",
        "current": {
            "provider": "openai",
            "model": "gpt-5",
            "input_usd_per_mtok": 1.25,
            "output_usd_per_mtok": 10.0,
        },
        "candidates": [
            {
                "provider": "freesolo",
                "model": QWEN,
                "input_usd_per_mtok": 0.1,
                "output_usd_per_mtok": 0.4,
            }
        ],
        "enabled": enabled,
        "mode": "balanced",
        "scorer_model": scorer,
        "thresholds": {QWEN: tau},
        "round_id": "round-1",
    }


def _client(
    backend: Backend,
    pool: FakePool | None = None,
    *,
    routing: bool = True,
    rate_limiter: Any = allow_offline_inference,
):
    pool = pool or FakePool()
    transport = httpx.MockTransport(backend)
    log = RecordingLog()
    services = RoutingServices(
        resolver=RouterResolver(
            BACKEND, INTERNAL_KEY, client=httpx.AsyncClient(transport=transport)
        ),
        upstream=UpstreamClient(
            BACKEND, INTERNAL_KEY, client=httpx.AsyncClient(transport=transport)
        ),
        request_log=log,
    )
    store = RecordingUsageStore()
    authorizer = FakeAuthorizer()
    app = build_serving_app(
        pool,
        AdapterRouter([_base_record(), _scorer_record()]),
        internal_key=INTERNAL_KEY,
        chat_authorizer=authorizer,
        usage_store=store,
        rate_limiter=rate_limiter,
        routing=services if routing else None,
    )
    return TestClient(app), log, store, authorizer, pool


def _chat(
    client: TestClient, *, stream: bool = False, headers: dict[str, str] | None = None
) -> httpx.Response:
    return client.post(
        "/v1/chat/completions",
        json={
            "model": "router/support",
            "messages": [{"role": "user", "content": "reset my password"}],
            "stream": stream,
        },
        headers={"Authorization": "Bearer fslo_key", **(headers or {})},
    )


def test_disabled_router_forwards_to_current_external_model() -> None:
    backend = Backend(_config(enabled=False))
    client, log, _, authorizer, pool = _client(backend)

    response = _chat(client, headers={"X-Freesolo-Provider-Key": "sk-caller"})

    assert response.status_code == 200
    assert response.json()["model"] == "router/support"
    assert response.json()["choices"][0]["message"]["content"] == "external answer"
    assert response.headers[ROUTED_MODEL_HEADER] == "openai:gpt-5"
    body, headers = backend.upstream[0]
    assert body["org_id"] == ORG
    assert body["provider"] == "openai"
    assert body["stream"] is False
    assert body["body"]["model"] == "gpt-5"
    assert headers["x-freesolo-provider-key"] == "sk-caller"
    assert backend.resolves == [{"org_id": ORG, "slug": "support"}]
    assert authorizer.calls == ["router/support"]
    assert pool.calls == []  # no scorer call when routing is off
    (row,) = log.rows
    assert row["router_id"] == "router-1"
    assert row["org_id"] == ORG
    assert (row["routed_provider"], row["routed_model"]) == ("openai", "gpt-5")
    assert row["decision"] == {
        "p": {},
        "mode": "balanced",
        "round_id": "round-1",
        "reason": "routing_disabled",
    }
    assert row["prompt_tokens"] == 10
    assert row["completion_tokens"] == 4
    assert row["cost_micro_usd"] == round(10 * 1.25 + 4 * 10.0)
    assert row["status_code"] == 200
    assert row["error"] is None
    assert row["request_payload"]["messages"][0]["content"] == "reset my password"
    assert row["response_payload"]["choices"][0]["message"]["content"] == "external answer"


@pytest.mark.parametrize("enabled", [True, False])
def test_images_stay_with_current_model_and_are_not_scored(enabled: bool) -> None:
    backend = Backend(_config(enabled=enabled))
    client, log, _, _, pool = _client(backend)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe this."},
                {"type": "image_url", "image_url": {"url": "https://image.invalid/1"}},
            ],
        }
    ]
    response = client.post(
        "/v1/chat/completions",
        json={"model": "router/support", "messages": messages},
        headers={"Authorization": "Bearer fslo_key"},
    )
    assert response.status_code == 200
    assert response.headers[ROUTED_MODEL_HEADER] == "openai:gpt-5"
    assert backend.upstream[0][0]["body"]["messages"] == messages
    assert pool.calls == []
    assert log.rows[0]["decision"]["reason"] == "unsupported_content"


def test_accepted_candidate_is_served_locally_and_scorer_bills_zero() -> None:
    backend = Backend(_config(tau=0.5))
    client, log, store, authorizer, pool = _client(backend, FakePool(p_yes=0.8))

    response = _chat(client)

    assert response.status_code == 200
    assert response.json()["model"] == "router/support"
    assert response.json()["choices"][0]["message"]["content"] == "local answer"
    assert response.headers[ROUTED_MODEL_HEADER] == f"freesolo:{QWEN}"
    assert backend.upstream == []
    # the router id authorizes the request; the answering model is authorized like a direct call.
    assert authorizer.calls == ["router/support", QWEN]
    scorer_payload = pool.calls[0][1]
    assert pool.calls[0][0] == SCORER
    assert scorer_payload.max_tokens == 1
    assert scorer_payload.top_logprobs == 20
    assert scorer_payload.messages[1]["content"].startswith(
        "Candidate model: Qwen/Qwen3.5-9B\nReference model: gpt-5\n\nRequest:\nuser: reset"
    )
    assert [event.traffic_source for event in store.finalized] == ["training_agent", "freesolo"]
    assert store.finalized[0].principal.kind == "trusted_internal"
    assert store.finalized[1].principal.orgId == ORG
    (row,) = log.rows
    assert row["decision"]["reason"] == "scorer_accepted"
    assert row["decision"]["p"][QWEN] == pytest.approx(0.8)
    assert row["routed_provider"] == "freesolo"
    assert row["routed_model"] == QWEN
    assert row["cost_micro_usd"] == round(3 * 0.1 + 2 * 0.4)


def test_rejected_candidate_falls_back_to_current() -> None:
    backend = Backend(_config(tau=0.9))
    client, log, _, _, _ = _client(backend, FakePool(p_yes=0.8))

    response = _chat(client)

    assert response.headers[ROUTED_MODEL_HEADER] == "openai:gpt-5"
    assert log.rows[0]["decision"]["reason"] == "below_threshold"
    assert log.rows[0]["decision"]["p"][QWEN] == pytest.approx(0.8)


def test_missing_scorer_checkpoint_never_fails_the_request() -> None:
    backend = Backend(_config(scorer="missing-run/final"))
    client, log, _, _, _ = _client(backend)

    response = _chat(client)

    assert response.status_code == 200
    assert response.headers[ROUTED_MODEL_HEADER] == "openai:gpt-5"
    assert log.rows[0]["decision"]["reason"] == "scorer_error"


def test_slow_scorer_times_out_to_current(monkeypatch: pytest.MonkeyPatch) -> None:
    from flash.serving.src.routing import decision

    monkeypatch.setattr(decision, "SCORER_TIMEOUT_SECONDS", 0.05)
    backend = Backend(_config())
    client, log, _, _, _ = _client(backend, FakePool(scorer_delay=1.0))

    response = _chat(client)

    assert response.status_code == 200
    assert response.headers[ROUTED_MODEL_HEADER] == "openai:gpt-5"
    assert log.rows[0]["decision"]["reason"] == "scorer_timeout"


def test_local_stream_keeps_router_model_and_logs_the_answer() -> None:
    backend = Backend(_config())
    client, log, _, _, _ = _client(backend)

    response = _chat(client, stream=True)

    assert response.status_code == 200
    assert response.headers[ROUTED_MODEL_HEADER] == f"freesolo:{QWEN}"
    chunks = [
        json.loads(line[len("data: ") :])
        for line in response.text.splitlines()
        if line.startswith("data: {")
    ]
    assert chunks
    assert {chunk["model"] for chunk in chunks} == {"router/support"}
    (row,) = log.rows
    assert row["status_code"] == 200
    assert row["response_payload"]["choices"][0]["message"]["content"] == "local stream"
    assert (row["prompt_tokens"], row["completion_tokens"]) == (3, 2)
    assert row["cost_micro_usd"] == round(3 * 0.1 + 2 * 0.4)
    assert not any(chunk.get("usage") for chunk in chunks)


def test_local_stream_preserves_explicit_usage() -> None:
    client, log, _, _, _ = _client(Backend(_config()))
    response = client.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer fslo_key"},
        json={
            "model": "router/support",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    )
    assert response.status_code == 200
    usage = [
        json.loads(line[6:])["usage"] for line in response.text.splitlines() if '"usage":{' in line
    ]
    assert usage == [log.rows[0]["response_payload"]["usage"]]
    assert usage[0]["completion_tokens"] == 2


def test_external_stream_rewrites_model_and_logs_usage() -> None:
    backend = Backend(_config(enabled=False))
    client, log, _, _, _ = _client(backend)

    response = _chat(client, stream=True)

    assert response.status_code == 200
    assert response.headers[ROUTED_MODEL_HEADER] == "openai:gpt-5"
    assert response.headers["content-type"].startswith("text/event-stream")
    assert '"model":"router/support"' in response.text
    assert "gpt-5" not in response.text
    assert response.text.rstrip().endswith("data: [DONE]")
    assert backend.upstream[0][0]["stream"] is True
    assert backend.upstream[0][0]["body"]["stream_options"] == {"include_usage": True}
    assert '"usage"' not in response.text
    (row,) = log.rows
    assert "stream_options" not in row["request_payload"]
    assert row["response_payload"]["choices"][0]["message"]["content"] == "ext ans"
    assert row["response_payload"]["choices"][0]["finish_reason"] == "stop"
    assert (row["prompt_tokens"], row["completion_tokens"]) == (5, 2)


@pytest.mark.parametrize("requested", [True, False])
def test_openai_usage_only_chunk_follows_original_request(requested: bool) -> None:
    backend = Backend(_config(enabled=False))
    backend.upstream_stream_body = (
        'data: {"choices":[{"delta":{"content":"hi"},"finish_reason":"stop"}],"usage":null}\n\n'
        'data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":1}}\n\n'
        "data: [DONE]\n\n"
    )
    client, log, _, _, _ = _client(backend)
    response = client.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer fslo_key"},
        json={
            "model": "router/support",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
            "stream_options": {"include_usage": requested, "include_obfuscation": False},
        },
    )
    assert response.status_code == 200
    assert ('"usage"' in response.text) is requested
    assert response.text.count("data: ") == (3 if requested else 2)
    assert backend.upstream[0][0]["body"]["stream_options"] == {
        "include_usage": True,
        "include_obfuscation": False,
    }
    (row,) = log.rows
    assert row["request_payload"]["stream_options"]["include_usage"] is requested
    assert (row["prompt_tokens"], row["completion_tokens"]) == (10, 1)
    assert row["cost_micro_usd"] == round(10 * 1.25 + 10)


@pytest.mark.parametrize("stream", [False, True])
def test_upstream_error_status_is_passed_through_and_logged(stream: bool) -> None:
    backend = Backend(_config(enabled=False))
    backend.upstream_status = 401
    client, log, _, _, _ = _client(backend)

    response = _chat(client, stream=stream)

    assert response.status_code == 401
    assert response.json() == {"error": {"message": "bad key"}}
    assert response.headers[ROUTED_MODEL_HEADER] == "openai:gpt-5"
    assert log.rows[0]["status_code"] == 401
    assert log.rows[0]["error"] == "upstream_error"


def test_recreated_slug_sends_per_call_key_only_to_new_provider() -> None:
    backend = Backend(_config(enabled=False))
    client, log, _, _, _ = _client(backend)

    assert _chat(client).headers[ROUTED_MODEL_HEADER] == "openai:gpt-5"
    backend.config = {
        **_config(enabled=False),
        "id": "router-2",
        "current": {"provider": "google", "model": "gemini"},
    }
    response = _chat(client, headers={"X-Freesolo-Provider-Key": "new-key"})

    assert response.headers[ROUTED_MODEL_HEADER] == "google:gemini"
    assert backend.resolves == [{"org_id": ORG, "slug": "support"}] * 2
    forwarded = [
        (body["provider"], headers.get("x-freesolo-provider-key"))
        for body, headers in backend.upstream
    ]
    assert forwarded == [("openai", None), ("google", "new-key")]
    assert [row["router_id"] for row in log.rows] == ["router-1", "router-2"]


def test_disabling_routing_skips_scorer_on_next_request() -> None:
    backend = Backend(_config())
    client, log, _, _, pool = _client(backend)

    assert _chat(client).headers[ROUTED_MODEL_HEADER] == f"freesolo:{QWEN}"
    backend.config = _config(enabled=False)
    assert _chat(client).headers[ROUTED_MODEL_HEADER] == "openai:gpt-5"
    assert log.rows[-1]["decision"]["reason"] == "routing_disabled"
    assert [model for model, _ in pool.calls] == [SCORER, QWEN]


def test_missing_or_invalid_resolution_never_reuses_last_provider() -> None:
    backend = Backend(_config(enabled=False))
    client, log, _, _, _ = _client(backend)

    assert _chat(client).status_code == 200
    backend.config = {}
    assert _chat(client).status_code == 503
    backend.config = None
    assert _chat(client).status_code == 404
    assert len(backend.upstream) == len(log.rows) == 1
    backend.config = _config(enabled=False)
    assert _chat(client).status_code == 200


def test_router_requires_routing_services() -> None:
    client, _, _, _, _ = _client(Backend(_config()), routing=False)
    assert _chat(client).status_code == 503


def test_router_requires_an_api_key() -> None:
    client, _, _, _, _ = _client(Backend(_config()))
    response = client.post(
        "/v1/chat/completions",
        json={"model": "router/support", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert response.status_code == 401


def test_internal_caller_without_org_is_rejected() -> None:
    client, _, _, _, _ = _client(Backend(_config()))
    response = client.post(
        "/v1/chat/completions",
        json={"model": "router/support", "messages": [{"role": "user", "content": "hi"}]},
        headers={"X-Freesolo-Internal-Key": INTERNAL_KEY},
    )
    assert response.status_code == 400


def test_failing_request_log_never_breaks_the_request() -> None:
    backend = Backend(_config(enabled=False))
    client, log, _, _, _ = _client(backend)

    def explode(row: dict[str, Any]) -> None:
        raise RuntimeError("log down")

    log.record = explode  # type: ignore[method-assign]
    assert _chat(client).status_code == 200


def test_logged_error_text_is_bounded() -> None:
    from flash.serving.src.http.routed_chat import RoutedRequest
    from flash.serving.src.routing.config import RouterConfig
    from flash.serving.src.routing.decision import RoutingDecision

    config = RouterConfig.from_json(_config(), org_id=ORG)
    log = RecordingLog()
    decision = RoutingDecision(config.current, "routing_disabled", "balanced", None)
    routed = RoutedRequest(log, config, decision, {}, 0.0, datetime.now(UTC))
    routed.record(500, None, "x" * 5000)
    routed.record(200, None, None)  # a request is logged once
    assert len(log.rows) == 1
    assert len(log.rows[0]["error"]) == 4000


def test_local_dispatch_failure_is_logged_with_its_status() -> None:
    config = _config(enabled=False)
    config["current"] = {"provider": "freesolo", "model": "gone-run/final"}
    backend = Backend(config)
    client, log, _, _, _ = _client(backend)

    response = _chat(client)

    assert response.status_code == 404
    (row,) = log.rows
    assert row["status_code"] == 404
    assert row["routed_model"] == "gone-run/final"
    assert row["cost_micro_usd"] is None


class RecordingRateLimiter:
    def __init__(self, *, deny: bool = False) -> None:
        self.deny = deny
        self.calls: list[tuple[str, str | None]] = []

    async def __call__(self, org_id: str, *, api_key_id: str | None = None) -> None:
        self.calls.append((org_id, api_key_id))
        if self.deny:
            raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "rate limited")


def test_external_dispatch_applies_the_callers_rate_limit() -> None:
    backend = Backend(_config(enabled=False))
    limiter = RecordingRateLimiter()
    client, _, _, _, _ = _client(backend, rate_limiter=limiter)

    assert _chat(client).status_code == 200
    assert limiter.calls == [(ORG, None)]


def test_rate_limited_external_request_is_rejected_before_forwarding() -> None:
    backend = Backend(_config(enabled=False))
    client, log, _, _, _ = _client(backend, rate_limiter=RecordingRateLimiter(deny=True))

    response = _chat(client)

    assert response.status_code == 429
    assert backend.upstream == []
    (row,) = log.rows
    assert row["status_code"] == 429


def test_local_dispatch_is_admitted_once() -> None:
    config = _config(scorer=None)
    config["current"] = {"provider": "freesolo", "model": QWEN}
    backend = Backend(config)
    limiter = RecordingRateLimiter()
    client, _, _, _, _ = _client(backend, rate_limiter=limiter)

    assert _chat(client).status_code == 200
    assert limiter.calls == [(ORG, None)]


def test_cancelled_dispatch_is_logged_as_client_disconnect() -> None:
    from types import SimpleNamespace

    from flash.serving.src.http.routed_chat import routed_chat_completion

    config = _config(enabled=False)
    config["current"] = {"provider": "freesolo", "model": QWEN}
    backend = Backend(config)
    log = RecordingLog()
    transport = httpx.MockTransport(backend)

    async def authorize(request: Any, model_id: str) -> AuthorizedTraffic:
        return AuthorizedTraffic(principal_for_external_org(ORG))

    async def local_chat(*args: Any, **kwargs: Any) -> Any:
        raise asyncio.CancelledError

    async def run() -> None:
        context = SimpleNamespace(
            routing=RoutingServices(
                resolver=RouterResolver(
                    BACKEND, INTERNAL_KEY, client=httpx.AsyncClient(transport=transport)
                ),
                upstream=UpstreamClient(BACKEND, INTERNAL_KEY),
                request_log=log,
            ),
            authorize_inference=authorize,
            rate_limiter=allow_offline_inference,
        )
        payload = {"model": "router/support", "messages": [{"role": "user", "content": "hi"}]}
        with pytest.raises(asyncio.CancelledError):
            await routed_chat_completion(
                context,  # type: ignore[arg-type]
                SimpleNamespace(headers={}, receive=asyncio.Queue().get),  # type: ignore[arg-type]
                payload,
                "router/support",
                local_chat=local_chat,
            )

    asyncio.run(run())
    (row,) = log.rows
    assert (row["status_code"], row["error"]) == (499, "client_disconnected")


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("provider", ["openai", "google"])
def test_provider_key_is_bound_to_current_provider(provider: str, stream: bool) -> None:
    config = _config()
    config["candidates"] = [{"provider": provider, "model": "cheap"}]
    config["thresholds"] = {"cheap": 0.6}
    backend = Backend(config)
    backend.upstream_stream_body = (
        'data: {"model":"cheap","choices":[{"delta":{"content":"sk-caller fslo_key"}}]}\n\n'
        "data: [DONE]\n\n"
    )
    client, log, store, _, _ = _client(backend)
    response = client.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer fslo_key", "X-Freesolo-Provider-Key": "sk-caller"},
        json={
            "model": "router/support",
            "messages": [{"role": "user", "content": "secret: sk-caller fslo_key"}],
            "stream": stream,
        },
    )
    assert response.status_code == 200
    assert response.headers[ROUTED_MODEL_HEADER] == f"{provider}:cheap"
    ((body, headers),) = backend.upstream
    assert headers.get("X-Freesolo-Provider-Key") == ("sk-caller" if provider == "openai" else None)
    assert body["provider"] == provider
    for secret in ("sk-caller", "fslo_key"):
        assert secret not in json.dumps(body)
        assert secret not in json.dumps(log.rows)
    assert [event.traffic_source for event in store.finalized] == ["training_agent"]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("local", [False, True])
def test_record_opt_out_preserves_response_and_billing(local: bool, stream: bool) -> None:
    client, log, store, _, _ = _client(Backend(_config(enabled=local)))
    response = _chat(client, stream=stream, headers={"X-Freesolo-Record": "FaLsE"})
    assert response.status_code == 200
    assert "router/support" in response.text
    assert log.rows == []
    assert [event.traffic_source for event in store.finalized] == (
        ["training_agent", "freesolo"] if local else []
    )


@pytest.mark.parametrize("stream", [False, True])
def test_routed_header_is_safe_without_changing_upstream_model(stream: bool) -> None:
    config = _config(enabled=False)
    config["current"]["model"] = "org/测试\r\nBad: header"
    backend = Backend(config)
    client, _, _, _, _ = _client(backend)
    response = _chat(client, stream=stream)
    assert response.status_code == 200
    assert (
        response.headers[ROUTED_MODEL_HEADER] == "openai:org/%E6%B5%8B%E8%AF%95%0D%0ABad:%20header"
    )
    assert backend.upstream[0][0]["body"]["model"] == config["current"]["model"]


def test_unfinished_external_stream_is_not_a_training_success() -> None:
    backend = Backend(_config(enabled=False))
    backend.upstream_stream_body = 'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'
    client, log, _, _, _ = _client(backend)
    assert "partial" in _chat(client, stream=True).text
    assert log.rows[0]["error"] == "incomplete_stream"


@pytest.mark.parametrize("deny", [False, True])
def test_caller_key_is_admitted_once_before_scoring(deny: bool) -> None:
    limiter = RecordingRateLimiter(deny=deny)
    backend = Backend(_config())
    client, _, _, authorizer, pool = _client(backend, rate_limiter=limiter)
    authorizer.api_key_id = "00000000-0000-0000-0000-000000000001"
    assert _chat(client).status_code == (429 if deny else 200)
    assert limiter.calls == [(ORG, authorizer.api_key_id)]
    assert [name for name, _ in pool.calls] == ([] if deny else [SCORER, QWEN])
    assert backend.upstream == []


def test_reauthorization_cannot_bill_or_dispatch_to_another_tenant() -> None:
    client, log, store, authorizer, pool = _client(Backend(_config()))
    authorizer.local_org = "org-B"
    assert _chat(client).status_code == 403
    assert [name for name, _ in pool.calls] == [SCORER]
    assert [event.traffic_source for event in store.finalized] == ["training_agent"]
    assert log.rows[0]["status_code"] == 403


@pytest.mark.parametrize("stream", [False, True])
def test_disconnect_cancels_pending_external_request(stream: bool) -> None:
    from fastapi import Request

    from flash.serving.src.http.inference_routes import chat_completions

    async def run() -> None:
        entered, cancelled = asyncio.Event(), asyncio.Event()

        async def send(**kwargs: Any) -> None:
            entered.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise

        async def receive() -> dict[str, str]:
            await entered.wait()
            return {"type": "http.disconnect"}

        client, log, _, _, _ = _client(Backend(_config(enabled=False)))
        app: Any = client.app
        app.state.serving_context.routing.upstream.send = send
        request = Request(
            {"type": "http", "app": app, "headers": [(b"authorization", b"Bearer fslo_key")]},
            receive=receive,
        )
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(
                chat_completions({"model": "router/support", "stream": stream}, request), 2.0
            )
        assert cancelled.is_set()
        (row,) = log.rows
        assert (row["status_code"], row["error"]) == (499, "client_disconnected")

    asyncio.run(run())
