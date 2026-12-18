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

    async def __call__(self, token, model_id, scope=None):
        self.calls.append(model_id)
        if parse_checkpoint_ref(model_id) is not None:
            return AuthorizedTraffic(principal_for_external_org(ORG), "generation-a")
        return ORG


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


def _client(backend: Backend, pool: FakePool | None = None, *, routing: bool = True):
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
        rate_limiter=allow_offline_inference,
        routing=services if routing else None,
    )
    return TestClient(app), log, store, authorizer, pool


def _chat(client: TestClient, *, stream: bool = False, **headers: str) -> httpx.Response:
    return client.post(
        "/v1/chat/completions",
        json={
            "model": "router/support",
            "messages": [{"role": "user", "content": "reset my password"}],
            "stream": stream,
        },
        headers={"Authorization": "Bearer fslo_key", **headers},
    )


def test_disabled_router_forwards_to_current_external_model() -> None:
    backend = Backend(_config(enabled=False))
    client, log, _, authorizer, pool = _client(backend)

    response = _chat(client, **{"X-Freesolo-Provider-Key": "sk-caller"})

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
    (row,) = log.rows
    assert row["response_payload"]["choices"][0]["message"]["content"] == "ext ans"
    assert row["response_payload"]["choices"][0]["finish_reason"] == "stop"
    assert (row["prompt_tokens"], row["completion_tokens"]) == (5, 2)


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


def test_unknown_router_is_404_and_resolution_is_cached() -> None:
    backend = Backend(None)
    client, log, _, _, _ = _client(backend)

    assert _chat(client).status_code == 404
    assert _chat(client).status_code == 404
    assert len(backend.resolves) == 1
    assert log.rows == []


def test_resolution_is_cached_across_requests() -> None:
    backend = Backend(_config(enabled=False))
    client, log, _, _, _ = _client(backend)

    for _ in range(3):
        assert _chat(client).status_code == 200
    assert len(backend.resolves) == 1
    assert len(log.rows) == 3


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
