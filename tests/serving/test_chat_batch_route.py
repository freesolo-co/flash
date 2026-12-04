"""POST /v1/chat/completions/batch: one auth/resolve per chunk, one generation and usage per item."""

from __future__ import annotations

from fastapi import HTTPException
from fastapi.testclient import TestClient

from flash.serving.src.http.batch_routes import BATCH_HEADER, MAX_BATCH_REQUESTS
from flash.serving.src.http.rate_limit import allow_offline_inference
from flash.serving.src.http.router import AdapterRouter, build_serving_app
from tests.serving.conftest import RecordingUsageStore
from tests.serving.test_router import QWEN, _allow, _rec, _revision_id
from tests.serving.test_router import FakePool as _RoutingPool

URL = "/v1/chat/completions/batch"


class FakePool(_RoutingPool):
    """Echoes the generation id like a real engine, so metered usage can settle."""

    async def generate(self, base_model, payload, record, *, expected_checkpoint=None):
        result = await super().generate(
            base_model, payload, record, expected_checkpoint=expected_checkpoint
        )
        # per-item token counts differ, so billing can be checked item by item
        completion = 1 + len(payload.messages[0]["content"])
        return {
            **result,
            "prompt_tokens": 3,
            "completion_tokens": completion,
            "completion_token_ids": list(range(completion)),
            "token_ids": list(range(completion)),
            "cached_tokens_reported": False,
            "reasoning_tokens": 0,
            "request_id": payload.generation_id,
        }


def _client(pool, store, *, authorizer=_allow, rate_limiter=allow_offline_inference):
    calls = {"auth": 0}

    async def counting(token, model_id, scope=None):
        calls["auth"] += 1
        return await authorizer(token, model_id, scope)

    app = build_serving_app(
        pool,
        AdapterRouter([_rec("qa", QWEN)]),
        usage_store=store,
        rate_limiter=rate_limiter,
        chat_authorizer=counting,
    )
    client = TestClient(app, headers={"Authorization": "Bearer t", "X-Freesolo-Org-Id": "org-1"})
    return client, calls


def _item(text="hi", **extra):
    return {"messages": [{"role": "user", "content": text}], "max_tokens": 1, **extra}


def test_a_chunk_authorizes_once_and_bills_every_item_once():
    pool, store = FakePool(), RecordingUsageStore()
    client, calls = _client(pool, store)
    with client:
        response = client.post(
            URL, json={"model": _revision_id("qa"), "requests": [_item(str(i)) for i in range(5)]}
        )
        uneven = client.post(
            URL, json={"model": _revision_id("qa"), "requests": [_item("a"), _item("abcd")]}
        )
    assert [r["body"]["usage"]["completion_tokens"] for r in uneven.json()["results"]] == [2, 5]
    assert sorted(e.facts.completion_tokens for e in store.finalized[5:]) == [2, 5]
    assert response.status_code == 200
    assert response.headers[BATCH_HEADER] == "1"
    results = response.json()["results"]
    assert [r["status_code"] for r in results] == [200] * 5
    assert all(r["body"]["object"] == "chat.completion" for r in results)
    assert [r["body"]["usage"]["completion_tokens"] for r in results] == [2] * 5
    assert all("X-Freesolo-LoRA-Request-Adapter" in r["headers"] for r in results)
    assert calls["auth"] == 2  # once per chunk (two chunks), not once per item
    assert len(pool.generated) == 7
    assert sorted(m[0]["content"] for m in pool.messages[:5]) == [str(i) for i in range(5)]
    # each item is its own generation with its own usage event, finalized exactly once
    ids = {event.identity.request_id for event in store.finalized}
    assert len(store.finalized) == 7
    assert len(ids) == 7
    completion_ids = {r["body"]["id"] for r in results}
    assert len(completion_ids) == 5


def test_bad_items_fail_alone_and_the_rest_still_run():
    pool, store = FakePool(), RecordingUsageStore()
    client, _ = _client(pool, store)
    with client:
        response = client.post(
            URL,
            json={
                "model": _revision_id("qa"),
                "requests": [
                    _item("a"),
                    "not an object",
                    _item("b", stream=True),
                    _item("c", model="other/final"),
                    {"messages": [{"role": "user", "content": [{"type": "video"}]}]},
                    _item("d"),
                ],
            },
        )
    assert response.status_code == 200
    statuses = [r["status_code"] for r in response.json()["results"]]
    assert statuses[0] == 200
    assert statuses[-1] == 200
    assert all(400 <= code < 500 for code in statuses[1:-1])
    assert len(pool.generated) == 2
    assert len(store.finalized) == 2


def test_rate_limited_items_report_429_with_retry_after():
    pool, store = FakePool(), RecordingUsageStore()
    admitted = {"n": 0}

    async def limiter(org_id, *, api_key_id=None):
        admitted["n"] += 1
        if admitted["n"] > 2:
            raise HTTPException(
                429, "Organization serving rate limit exceeded", {"Retry-After": "7"}
            )

    client, _ = _client(pool, store, rate_limiter=limiter)
    with client:
        response = client.post(
            URL, json={"model": _revision_id("qa"), "requests": [_item(str(i)) for i in range(4)]}
        )
    results = response.json()["results"]
    assert sorted(r["status_code"] for r in results) == [200, 200, 429, 429]
    assert all(r["headers"].get("Retry-After") == "7" for r in results if r["status_code"] == 429)
    assert len(store.finalized) == 2


def test_engine_failures_are_per_item():
    class FlakyPool(FakePool):
        async def generate(self, base_model, payload, record, *, expected_checkpoint=None):
            if payload.messages[0]["content"] == "boom":
                raise RuntimeError("engine exploded")
            return await super().generate(
                base_model, payload, record, expected_checkpoint=expected_checkpoint
            )

    pool, store = FlakyPool(), RecordingUsageStore()
    client, _ = _client(pool, store)
    with client:
        response = client.post(
            URL, json={"model": _revision_id("qa"), "requests": [_item("ok"), _item("boom")]}
        )
    assert response.status_code == 200
    codes = [r["status_code"] for r in response.json()["results"]]
    assert codes[0] == 200
    assert codes[1] >= 500
    assert len(store.finalized) == 1


def test_chunk_level_errors_fail_the_call_and_carry_the_batch_header():
    pool, store = FakePool(), RecordingUsageStore()
    client, _ = _client(pool, store)
    with client:
        unknown = client.post(URL, json={"model": "nope/final", "requests": [_item()]})
        empty = client.post(URL, json={"model": _revision_id("qa"), "requests": []})
        too_many = client.post(
            URL,
            json={"model": _revision_id("qa"), "requests": [_item()] * (MAX_BATCH_REQUESTS + 1)},
        )
        extra = client.post(
            URL, json={"model": _revision_id("qa"), "requests": [_item()], "stream": True}
        )
    assert unknown.status_code == 404
    assert unknown.headers[BATCH_HEADER] == "1"
    assert empty.status_code == 400
    assert empty.headers[BATCH_HEADER] == "1"
    assert too_many.status_code == 400
    assert extra.status_code == 400
    assert pool.generated == []
