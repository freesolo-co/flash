"""Chunked managed/base chat forwarding: same per-item fields as the one-by-one path."""

from __future__ import annotations

import httpx
import pytest
from fastapi import HTTPException

import flash.serve.deployment.deploy as serving_deploy
from flash.serve.request import transport
from flash.server.routes import serving_chat
from tests._helpers.chat_provenance import managed_chat_result
from tests._helpers.managed_chat import _deployed_chat_run

pytest_plugins = ("tests._helpers.server_api_plugin",)

KEY = {"id": 1, "auth_kind": "internal"}


def _status_of_run(monkeypatch, run_id):
    import flash.runner.lifecycle.status as runner_status

    monkeypatch.setattr(
        serving_chat, "require_manageable_run", lambda *_a, **_k: runner_status.get_status(run_id)
    )


def _payload(checkpoint, text="hi", **extra):
    return {
        "checkpoint_id": checkpoint,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": 1,
        "logprobs": True,
        "top_logprobs": 5,
        **extra,
    }


def test_managed_chat_batch_forwards_what_managed_chat_forwards(api, monkeypatch):
    _key, run_id = _deployed_chat_run(api)
    checkpoint = f"{run_id}/final"
    _status_of_run(monkeypatch, run_id)
    single: list[dict] = []

    def fake_chat(**kwargs):
        single.append(kwargs)
        return managed_chat_result(kwargs["run_id"])

    monkeypatch.setattr(serving_deploy, "chat", fake_chat)
    serving_chat.managed_chat(run_id, _payload(checkpoint), KEY, None, None, timeout_s=5)
    batched: list[tuple] = []

    def fake_batch(model, items, *, org_id, timeout_s, **_):
        batched.append((model, items, org_id))
        return [
            managed_chat_result(model, "a"),
            httpx.HTTPStatusError(
                "busy",
                request=httpx.Request("POST", "http://serve"),
                response=httpx.Response(
                    429,
                    json={"detail": "slow down"},
                    headers={"Retry-After": "3"},
                    request=httpx.Request("POST", "http://serve"),
                ),
            ),
            {"choices": []},  # no provenance: refused like a single response would be
        ]

    monkeypatch.setattr(serving_deploy, "chat_batch", fake_batch)
    outcomes = serving_chat.managed_chat_batch(
        run_id,
        checkpoint,
        [
            _payload(checkpoint),
            _payload(checkpoint, stream=True),
            _payload(checkpoint, "b"),
            _payload(checkpoint, "c"),
        ],
        KEY,
        None,
        None,
        timeout_s=5,
    )
    ((model, items, org_id),) = batched
    expected = {
        k: v
        for k, v in single[0].items()
        if k not in {"run_id", "org_id", "timeout_s", "traffic_source"}
    }
    assert model == checkpoint
    assert org_id == single[0]["org_id"]
    assert items[0] == expected
    assert len(items) == 3
    assert outcomes[0]["choices"][0]["message"]["content"] == "a"
    assert isinstance(outcomes[1], HTTPException)
    assert outcomes[1].status_code == 400
    assert isinstance(outcomes[2], HTTPException)
    assert outcomes[2].status_code == 429
    assert isinstance(outcomes[3], HTTPException)
    assert outcomes[3].status_code == 502


def test_managed_chat_batch_raises_unsupported_for_the_caller_to_fall_back(api, monkeypatch):
    _key, run_id = _deployed_chat_run(api)
    _status_of_run(monkeypatch, run_id)

    def unsupported(*_a, **_k):
        raise serving_deploy.ChatBatchUnsupported("old serving")

    monkeypatch.setattr(serving_deploy, "chat_batch", unsupported)
    with pytest.raises(serving_deploy.ChatBatchUnsupported):
        serving_chat.managed_chat_batch(
            run_id, f"{run_id}/final", [_payload(f"{run_id}/final")], KEY, None, None, timeout_s=5
        )


def _client(monkeypatch, handler):
    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(transport, "_chat_http_client", lambda: client)
    monkeypatch.setattr(transport, "serving_openai_base_url", lambda: "http://serve/v1")
    return client


def _item(text="hi", **extra):
    return {
        "messages": [{"role": "user", "content": text}],
        "temperature": 0.0,
        "max_tokens": 1,
        "thinking": False,
        "top_p": 1.0,
        "n": 1,
        "seed": None,
        "frequency_penalty": 0.0,
        "presence_penalty": 0.0,
        "logprobs": True,
        "top_logprobs": 2,
        "stop": None,
        "chat_template_kwargs": {"enable_thinking": False},
        "structured_outputs": None,
        **extra,
    }


def test_chat_batch_posts_one_chunk_and_maps_each_outcome(monkeypatch):
    seen = []

    def handler(request):
        seen.append(request)
        body = __import__("json").loads(request.content)
        assert request.url.path == "/v1/chat/completions/batch"
        assert body["model"] == "Qwen/Qwen3.5-9B-Base"
        assert [r["messages"][0]["content"] for r in body["requests"]] == ["a", "b"]
        assert all(r["model"] == "Qwen/Qwen3.5-9B-Base" for r in body["requests"])
        return httpx.Response(
            200,
            headers={"X-Freesolo-Chat-Batch": "1"},
            json={
                "results": [
                    {"status_code": 200, "body": {"choices": [{"message": {"content": "A"}}]}},
                    {"status_code": 503, "detail": "busy", "headers": {"Retry-After": "5"}},
                ]
            },
        )

    _client(monkeypatch, handler)
    outcomes = serving_deploy.chat_batch(
        "Qwen/Qwen3.5-9B-Base",
        [_item("a"), _item("b"), _item("c", not_a_chat_field=1)],
        org_id="org-1",
        timeout_s=5,
        api_key_id="key-1",
    )
    assert len(seen) == 1
    assert seen[0].headers["X-Freesolo-Org-Id"] == "org-1"
    assert outcomes[0]["choices"][0]["message"]["content"] == "A"
    assert isinstance(outcomes[1], httpx.HTTPStatusError)
    assert outcomes[1].response.status_code == 503
    assert outcomes[1].response.headers["Retry-After"] == "5"
    assert outcomes[1].response.json()["detail"] == "busy"
    assert isinstance(outcomes[2], Exception)


def test_chat_batch_tells_an_old_release_from_its_own_404(monkeypatch):
    _client(monkeypatch, lambda request: httpx.Response(404, json={"detail": "Not Found"}))
    with pytest.raises(serving_deploy.ChatBatchUnsupported):
        serving_deploy.chat_batch("m", [_item()], org_id="org-1", timeout_s=5)
    _client(
        monkeypatch,
        lambda request: httpx.Response(
            404, json={"detail": "unknown"}, headers={"X-Freesolo-Chat-Batch": "1"}
        ),
    )
    with pytest.raises(httpx.HTTPStatusError):
        serving_deploy.chat_batch("m", [_item()], org_id="org-1", timeout_s=5)
