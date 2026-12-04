"""Score batches run every request on Lambda only, wait out capacity, and return all at once."""

import json
import threading
import time

import httpx
import pytest
from fastapi import FastAPI, HTTPException

from flash.server.domain.ops import score_batches
from flash.server.platform import db
from flash.server.platform.deps import require_key

MODEL = "Qwen/Qwen3.5-9B-Base"
INTERNAL = {"id": 7, "auth_kind": "internal"}


@pytest.fixture(autouse=True)
def _store(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "server.db"))
    monkeypatch.setattr(score_batches, "PROBE_RETRY_SECONDS", 0)
    monkeypatch.setattr(score_batches, "ITEM_BACKOFF_SECONDS", 0)


def _body(count=3, **extra):
    requests = [
        {"id": f"case-{i}", "messages": [{"role": "user", "content": f"q{i}"}], "max_tokens": 8}
        for i in range(count)
    ]
    return {"model": MODEL, "requests": requests, **extra}


def _submit(body=None, key=INTERNAL, org="org-test"):
    return score_batches.submit(body or _body(), key, org, None)


def _drain(runner, timeout=10.0):
    """Run the runner until no batch is active (each batch runs on its own thread)."""
    deadline = time.monotonic() + timeout
    runner.tick()
    while time.monotonic() < deadline:
        threads = [thread for _, thread in runner.active.values()]
        for thread in threads:
            thread.join(max(0.0, deadline - time.monotonic()))
        runner.tick()
        if not runner.active:
            return
    raise AssertionError("score batch did not finish")


def _result(batch_id):
    return score_batches.public(score_batches.get_row(batch_id), include_results=True)


def _ok(request):
    return {"choices": [{"message": {"content": request["messages"][0]["content"]}}]}


def test_batch_waits_for_lambda_capacity_then_returns_every_result_together():
    calls = []
    unavailable = {"left": 3}
    lock = threading.Lock()

    def send(row, key, request):
        with lock:
            calls.append(request["messages"][0]["content"])
            if unavailable["left"]:
                unavailable["left"] -= 1
                raise HTTPException(status_code=503, detail="Lambda capacity unavailable")
        assert row["target"] == MODEL
        assert row["org_id"] == "org-test"
        return _ok(request)

    batch = _submit()
    assert batch["state"] == "queued"
    assert batch["provider"] == "lambda"
    assert "results" not in score_batches.public(
        score_batches.get_row(batch["batch_id"]), include_results=True
    )
    runner = score_batches.ScoreBatchRunner(send=send)
    _drain(runner)

    done = _result(batch["batch_id"])
    assert done["state"] == "done"
    assert done["capacity_at"] is not None
    # One request at a time while Lambda had no capacity (rotating), then the rest fanned out.
    assert calls[:4] == ["q0", "q1", "q2", "q0"]
    assert sorted(calls[4:]) == ["q1", "q2"]
    assert [r["id"] for r in done["results"]] == ["case-0", "case-1", "case-2"]
    assert [r["response"]["choices"][0]["message"]["content"] for r in done["results"]] == [
        "q0",
        "q1",
        "q2",
    ]
    assert done["succeeded"] == 3
    assert done["failed"] == 0


def test_batch_fails_every_request_when_capacity_never_arrives():
    def send(row, key, request):
        raise httpx.ConnectError("no lambda worker")

    batch = _submit()
    runner = score_batches.ScoreBatchRunner(send=send, capacity_wait=0.001)
    time.sleep(0.01)
    _drain(runner)
    done = _result(batch["batch_id"])
    assert done["state"] == "failed"
    assert "Lambda capacity was unavailable" in done["error"]
    assert all("Lambda capacity" in r["error"] for r in done["results"])


def test_a_bad_request_is_recorded_without_counting_as_a_capacity_miss():
    def send(row, key, request):
        if request["messages"][0]["content"] in {"q0", "q2"}:
            raise HTTPException(status_code=400, detail="bad schema")
        return _ok(request)

    batch = _submit()
    _drain(score_batches.ScoreBatchRunner(send=send))
    done = _result(batch["batch_id"])
    assert done["state"] == "done"
    assert done["results"][0] == {"id": "case-0", "error": "bad schema", "status_code": 400}
    assert "response" in done["results"][1]
    assert done["results"][2]["error"] == "bad schema"
    assert done["failed"] == 2


def test_retryable_failures_after_capacity_retry_then_record_the_error(monkeypatch):
    monkeypatch.setattr(score_batches, "ITEM_ATTEMPTS", 3)
    attempts = {}

    def send(row, key, request):
        content = request["messages"][0]["content"]
        attempts[content] = attempts.get(content, 0) + 1
        if content == "q1":
            raise HTTPException(status_code=502, detail="inference failure")
        if content == "q2" and attempts[content] == 1:
            raise HTTPException(status_code=503, detail="busy")
        return _ok(request)

    batch = _submit()
    _drain(score_batches.ScoreBatchRunner(send=send))
    done = _result(batch["batch_id"])
    assert attempts == {"q0": 1, "q1": 3, "q2": 2}
    assert done["results"][1]["error"] == "inference failure"
    assert "response" in done["results"][2]


def test_a_stale_batch_resumes_on_another_plane_with_only_unrecorded_requests():
    batch = _submit()
    batch_id = batch["batch_id"]
    folder = score_batches._batch_dir(batch_id)
    (folder / "results.jsonl").write_text(
        json.dumps({"index": 0, "id": "case-0", "response": {"cached": True}}) + "\n"
    )
    conn = score_batches._conn()
    with conn:
        conn.execute(
            "UPDATE score_batches SET state='running', owner='dead-plane', heartbeat_at=?,"
            " capacity_at=? WHERE batch_id=?",
            (time.time() - 3600, time.time() - 3600, batch_id),
        )
    sent = []

    def send(row, key, request):
        sent.append(request["messages"][0]["content"])
        return _ok(request)

    _drain(score_batches.ScoreBatchRunner(send=send))
    done = _result(batch_id)
    assert done["state"] == "done"
    assert sorted(sent) == ["q1", "q2"]
    assert done["results"][0]["response"] == {"cached": True}


def test_a_live_owner_keeps_its_batch():
    batch = _submit()
    conn = score_batches._conn()
    with conn:
        conn.execute(
            "UPDATE score_batches SET owner='other-plane', heartbeat_at=? WHERE batch_id=?",
            (time.time(), batch["batch_id"]),
        )
    runner = score_batches.ScoreBatchRunner(send=lambda *a: pytest.fail("must not send"))
    runner.tick()
    assert not runner.active


def test_released_batches_are_claimed_at_once_by_the_next_runner():
    gate = threading.Event()

    def slow(row, key, request):
        gate.wait(5)
        raise HTTPException(status_code=503, detail="still waiting")

    batch = _submit()
    first = score_batches.ScoreBatchRunner(send=slow)
    first.tick()
    assert batch["batch_id"] in first.active
    gate.set()
    first.release()
    assert score_batches.get_row(batch["batch_id"])["owner"] is None
    second = score_batches.ScoreBatchRunner(send=lambda row, key, request: _ok(request))
    _drain(second)
    assert _result(batch["batch_id"])["state"] == "done"


def test_deadline_marks_requests_not_yet_sent_as_unfinished():
    def send(row, key, request):
        if request["messages"][0]["content"] == "q0":
            # The probe succeeds, then the clock passes the deadline before the rest are sent.
            conn = score_batches._conn()
            with conn:
                conn.execute("UPDATE score_batches SET deadline_s=60")
            return _ok(request)
        return _ok(request)

    batch = _submit(_body(deadline_seconds=60))
    batch_id = batch["batch_id"]
    runner = score_batches.ScoreBatchRunner(send=send)
    original = score_batches._Batch._update

    def update(self, **fields):
        if "capacity_at" in fields:
            fields["capacity_at"] = time.time() - 120
        original(self, **fields)

    score_batches._Batch._update = update
    try:
        _drain(runner)
    finally:
        score_batches._Batch._update = original
    done = _result(batch_id)
    assert "response" in done["results"][0]
    assert done["results"][1]["unfinished"] is True
    assert done["results"][2]["unfinished"] is True


def test_cancel_stops_a_waiting_batch():
    entered = threading.Event()

    def send(row, key, request):
        entered.set()
        raise HTTPException(status_code=503, detail="waiting")

    batch = _submit()
    runner = score_batches.ScoreBatchRunner(send=send)
    runner.tick()
    assert entered.wait(5)
    cancelled = score_batches.cancel(batch["batch_id"], INTERNAL, "org-test")
    assert cancelled["state"] == "cancelled"
    _drain(runner)
    assert _result(batch["batch_id"])["state"] == "cancelled"


def test_client_batch_id_makes_submission_idempotent():
    first = _submit(_body(batch_id="round-1"))
    again = _submit(_body(batch_id="round-1"))
    assert first["batch_id"] == again["batch_id"]
    other = _submit(_body(batch_id="round-2"))
    assert other["batch_id"] != first["batch_id"]


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ({"model": "deepseek-ai/DeepSeek-V4", "requests": [{"messages": []}]}, "Lambda-served"),
        (
            {"model": MODEL, "checkpoint_id": "r/final", "requests": [{"messages": []}]},
            "exactly one",
        ),
        ({"model": MODEL, "requests": []}, "requests must be a list"),
        (_body(concurrency=0), "concurrency"),
        (_body(deadline_seconds=5), "deadline_seconds"),
        (
            {
                "model": MODEL,
                "requests": [{"messages": [{"role": "user", "content": "x"}], "stream": True}],
            },
            "cannot stream",
        ),
        ({"model": MODEL, "requests": [{"messages": "nope"}]}, "request 1"),
        ({"model": MODEL, "requests": [{"model": "x", "messages": []}]}, "whole batch"),
        ({**_body(), "surprise": 1}, "unsupported"),
    ],
)
def test_invalid_batches_are_rejected_before_anything_is_stored(body, message):
    with pytest.raises(HTTPException) as exc:
        _submit(body)
    assert exc.value.status_code == 400
    assert message in exc.value.detail
    assert not score_batches.batches_dir().exists() or not any(
        score_batches.batches_dir().iterdir()
    )


def test_base_model_batches_need_an_org_to_bill():
    with pytest.raises(HTTPException) as exc:
        score_batches.submit(_body(), {"id": 3, "auth_kind": "freesolo_api_key"}, None, None)
    assert "organization" in exc.value.detail
    batch = score_batches.submit(
        _body(), {"id": 3, "auth_kind": "freesolo_api_key", "org_id": "org-9"}, None, None
    )
    assert score_batches.get_row(batch["batch_id"])["org_id"] == "org-9"


def test_checkpoint_batches_validate_each_request_through_managed_chat(monkeypatch):
    from flash.server.routes import serving_chat

    seen = []

    def resolve(run_id, payload, key, org, project):
        from types import SimpleNamespace

        from flash.serve.request.openai import parse_chat_request

        seen.append((run_id, payload["checkpoint_id"]))
        if payload["messages"][0]["content"] == "q1":
            raise HTTPException(status_code=400, detail="tools need thinking off")
        request = parse_chat_request(payload, require_model=False, allow_managed_selectors=True)
        spec = SimpleNamespace(model=MODEL, train=SimpleNamespace(stop_sequences=()))
        return request, [], spec, payload["checkpoint_id"], "org"

    monkeypatch.setattr(serving_chat, "_resolve_chat_request", resolve)
    body = {k: v for k, v in _body().items() if k != "model"}
    with pytest.raises(HTTPException) as exc:
        _submit({**body, "checkpoint_id": "flash-1-abc/final"})
    assert "request 2: tools need thinking off" in exc.value.detail
    assert seen[0] == ("flash-1-abc", "flash-1-abc/final")


def test_checkpoint_requests_forward_through_managed_chat(monkeypatch):
    from flash.server.routes import serving_chat

    captured = {}

    def managed_chat(run_id, payload, key, org, project, *, timeout_s):
        captured.update(run_id=run_id, payload=payload, key=key, timeout_s=timeout_s)
        return {"ok": True}

    monkeypatch.setattr(serving_chat, "managed_chat", managed_chat)
    row = {
        "run_id": "flash-1-abc",
        "target": "flash-1-abc/step-4",
        "org_id": "org-test",
        "project_id": "proj",
    }
    assert score_batches._send_request(row, INTERNAL, {"messages": []}) == {"ok": True}
    assert captured["payload"]["checkpoint_id"] == "flash-1-abc/step-4"
    assert captured["timeout_s"] == score_batches.REQUEST_TIMEOUT_SECONDS


def test_base_requests_forward_to_serving_billed_to_the_org(monkeypatch):
    from flash.serve.request import transport

    captured = {}

    def request_chat_json(_client, **kwargs):
        captured.update(kwargs)
        return {"ok": True}

    monkeypatch.setenv("FREESOLO_INTERNAL_KEY", "internal-secret")
    monkeypatch.setattr(transport, "request_chat_json", request_chat_json)
    monkeypatch.setattr(transport, "serving_openai_base_url", lambda: "https://serving/v1")
    row = {"run_id": None, "target": MODEL, "org_id": "org-test", "thinking": 1}
    result = score_batches._send_request(
        row, INTERNAL, {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 5}
    )
    assert result == {"ok": True}
    assert captured["headers"]["X-Freesolo-Org-Id"] == "org-test"
    assert captured["run_id"] == MODEL
    assert captured["chat_template_kwargs"]["enable_thinking"] is True
    assert captured["thinking"] is True
    assert captured["max_tokens"] == 5


def test_routes_submit_poll_and_cancel():
    from flash.server.routes import score_batches as routes

    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[require_key] = lambda: INTERNAL

    async def exercise():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://test"
        ) as client:
            created = await client.post(
                "/v1/score-batches", json=_body(), headers={"X-Freesolo-Org-Id": "org-test"}
            )
            assert created.status_code == 202, created.text
            batch_id = created.json()["batch_id"]
            polled = await client.get(
                f"/v1/score-batches/{batch_id}", headers={"X-Freesolo-Org-Id": "org-test"}
            )
            assert polled.json()["state"] == "queued"
            assert "results" not in polled.json()
            cancelled = await client.delete(
                f"/v1/score-batches/{batch_id}", headers={"X-Freesolo-Org-Id": "org-test"}
            )
            assert cancelled.json()["state"] == "cancelled"
            assert len(cancelled.json()["results"]) == 3
            missing = await client.get(
                "/v1/score-batches/sb-unknown", headers={"X-Freesolo-Org-Id": "org-test"}
            )
            assert missing.status_code == 404

    import asyncio

    asyncio.run(exercise())


def test_other_keys_cannot_read_a_batch():
    batch = _submit()
    with pytest.raises(HTTPException) as exc:
        score_batches.owned_row(batch["batch_id"], {"id": 999})
    assert exc.value.status_code == 404


def test_a_cancel_that_races_the_claim_is_not_overwritten():
    batch = _submit()
    runner = score_batches.ScoreBatchRunner(send=lambda row, key, request: _ok(request))
    row = runner._claim(time.time())
    score_batches.cancel(batch["batch_id"], INTERNAL, "org-test")
    score_batches._Batch(runner, row).run()
    assert score_batches.get_row(batch["batch_id"])["state"] == "cancelled"


def test_a_batch_can_be_polled_and_cancelled_by_the_callers_own_batch_id():
    # A caller whose submit reply was lost knows only its idempotency key.
    batch = _submit(_body(batch_id="ptp-lost-reply"))
    row = score_batches.owned_row("ptp-lost-reply", INTERNAL, "org-test")
    assert row["batch_id"] == batch["batch_id"]
    cancelled = score_batches.cancel("ptp-lost-reply", INTERNAL, "org-test")
    assert cancelled["state"] == "cancelled"
    assert cancelled["batch_id"] == batch["batch_id"]
    with pytest.raises(HTTPException):
        score_batches.owned_row("ptp-lost-reply", {"id": 999})


def test_a_request_whose_slot_opens_after_the_deadline_is_unfinished_not_sent():
    batch = _submit()
    runner = score_batches.ScoreBatchRunner(send=lambda *a: pytest.fail("must not send"))
    work = score_batches._Batch(runner, runner._claim(time.time()))
    work.stop_at = time.time() - 1
    with pytest.raises(score_batches._DeadlineReached):
        work.send({"messages": []})
    assert score_batches.get_row(batch["batch_id"])["state"] == "queued"


def test_checkpoint_batches_reject_trained_stops_that_break_tool_calls(monkeypatch):
    from types import SimpleNamespace

    from flash.serve.request.openai import parse_chat_request
    from flash.server.routes import serving_chat

    spec = SimpleNamespace(model=MODEL, train=SimpleNamespace(stop_sequences=("<tool_call>",)))

    def resolve(run_id, payload, key, org, project):
        request = parse_chat_request(payload, require_model=False, allow_managed_selectors=True)
        return request, [], spec, payload["checkpoint_id"], "org"

    monkeypatch.setattr(serving_chat, "_resolve_chat_request", resolve)
    tool = {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}
    body = {k: v for k, v in _body(2).items() if k != "model"}
    body["requests"][1]["tools"] = [tool]
    body["requests"][1]["tool_choice"] = "auto"
    with pytest.raises(HTTPException) as exc:
        _submit({**body, "checkpoint_id": "flash-1-abc/final"})
    assert exc.value.status_code == 400
    assert "request 2" in exc.value.detail


def test_base_batches_keep_the_external_keys_identity_for_serving_admission(monkeypatch):
    from flash.serve.request import transport

    external = {"id": 3, "auth_kind": "freesolo_api_key", "org_id": "org-9", "api_key_id": "k-1"}
    batch = score_batches.submit(_body(), external, None, None)
    row = score_batches.get_row(batch["batch_id"])
    assert row["api_key_id"] == "k-1"
    assert score_batches.get_row(_submit()["batch_id"])["api_key_id"] is None
    captured = {}
    monkeypatch.setenv("FREESOLO_INTERNAL_KEY", "internal-secret")
    monkeypatch.setattr(
        transport, "request_chat_json", lambda _c, **kwargs: captured.update(kwargs) or {}
    )
    monkeypatch.setattr(transport, "serving_openai_base_url", lambda: "https://serving/v1")
    score_batches._send_request(row, external, {"messages": [{"role": "user", "content": "x"}]})
    assert captured["headers"]["X-Freesolo-Acting-Api-Key-Id"] == "k-1"


def test_serving_applies_the_acting_keys_limits_to_trusted_internal_traffic():
    from flash.serving.src.accounting.usage import TrustedInternalAuthorization
    from flash.serving.src.http.context import require_attributed_traffic

    target = type("Target", (), {"is_checkpoint": False, "org_id": None})()
    traffic = require_attributed_traffic(
        TrustedInternalAuthorization(org_id="org-9", api_key_id="k-1"), target
    )
    assert traffic.api_key_id == "k-1"
    assert traffic.principal.orgId == "org-9"
    plain = require_attributed_traffic(TrustedInternalAuthorization(org_id="org-9"), target)
    assert plain.api_key_id is None


def test_internal_callers_batches_are_scoped_to_the_tenant_they_name():
    # Every caller of the shared internal key has one key id; org and project separate tenants.
    first = score_batches.submit(_body(batch_id="round-1"), INTERNAL, "org-a", "proj-a")
    second = score_batches.submit(_body(batch_id="round-1"), INTERNAL, "org-b", "proj-b")
    assert first["batch_id"] != second["batch_id"]
    again = score_batches.submit(_body(batch_id="round-1"), INTERNAL, "org-a", "proj-a")
    assert again["batch_id"] == first["batch_id"]
    assert (
        score_batches.owned_row("round-1", INTERNAL, "org-b", "proj-b")["batch_id"]
        == (second["batch_id"])
    )
    for ident in (first["batch_id"], "round-1"):
        with pytest.raises(HTTPException) as exc:
            score_batches.owned_row(ident, INTERNAL, "org-b", "proj-other")
        assert exc.value.status_code == 404
    with pytest.raises(HTTPException):
        score_batches.cancel(first["batch_id"], INTERNAL, "org-b", "proj-b")
    assert score_batches.get_row(first["batch_id"])["state"] == "queued"
    assert score_batches.cancel(first["batch_id"], INTERNAL, "org-a", "proj-a")["state"] == (
        "cancelled"
    )


def test_images_for_a_model_without_image_input_are_rejected_at_submit():
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}
    body = {
        "model": "Qwen/Qwen3.5-0.8B",
        "requests": [
            {"messages": [{"role": "user", "content": "plain"}]},
            {"messages": [{"role": "user", "content": [{"type": "text", "text": "x"}, image]}]},
        ],
    }
    with pytest.raises(HTTPException) as exc:
        _submit(body)
    assert exc.value.status_code == 400
    assert "request 2" in exc.value.detail
    assert "image" in exc.value.detail


def test_null_concurrency_is_a_bad_request_not_a_server_error():
    with pytest.raises(HTTPException) as exc:
        _submit(_body(concurrency=None))
    assert exc.value.status_code == 400
    assert "concurrency" in exc.value.detail
    # An explicit null deadline still means "no deadline".
    assert _submit(_body(deadline_seconds=None))["deadline_seconds"] is None


def test_thinking_base_batches_reject_logprobs_before_anything_runs():
    body = _body(thinking=True)
    body["requests"][1]["logprobs"] = True
    with pytest.raises(HTTPException) as exc:
        _submit(body)
    assert "request 2" in exc.value.detail
    assert "thinking" in exc.value.detail
    body["thinking"] = False
    assert _submit(body)["state"] == "queued"


def test_a_request_waiting_for_a_slot_does_not_start_after_cancel():
    batch = _submit()
    runner = score_batches.ScoreBatchRunner(send=lambda *a: pytest.fail("must not send"))
    row = runner._claim(time.time())
    work = score_batches._Batch(runner, row)
    score_batches.cancel(batch["batch_id"], INTERNAL, "org-test")
    with pytest.raises(score_batches._Cancelled):
        work.send({"messages": []})


def test_a_plane_that_lost_the_batch_cannot_publish_or_replace_results():
    batch = _submit()
    batch_id = batch["batch_id"]
    old = score_batches.ScoreBatchRunner(send=lambda row, key, request: _ok(request))
    old_work = score_batches._Batch(old, old._claim(time.time()))
    old.release()
    new = score_batches.ScoreBatchRunner(send=lambda row, key, request: _ok(request))
    _drain(new)
    first = _result(batch_id)["results"]
    with pytest.raises(score_batches._Cancelled):
        old_work._record(0, "case-0", response={"late": True})
    # Even a record that slipped in is ignored: the first record per request wins.
    with (score_batches._batch_dir(batch_id) / "results.jsonl").open("a") as handle:
        handle.write(json.dumps({"index": 0, "response": {"late": True}}) + "\n")
    assert _result(batch_id)["results"] == first
    assert "owner" not in first[0]


def test_a_torn_final_line_is_trimmed_before_a_resumed_batch_appends():
    batch = _submit()
    batch_id = batch["batch_id"]
    path = score_batches._batch_dir(batch_id) / "results.jsonl"
    path.write_text(
        json.dumps({"index": 0, "id": "case-0", "response": {"kept": True}}) + '\n{"index": 1, "res'
    )
    _drain(score_batches.ScoreBatchRunner(send=lambda row, key, request: _ok(request)))
    done = _result(batch_id)
    assert done["results"][0]["response"] == {"kept": True}
    assert "response" in done["results"][1]
    assert "response" in done["results"][2]
    assert all(json.loads(line) for line in path.read_text().splitlines())


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(None, 96), ("", 96), ("128", 128), ("0", 96), ("-4", 96), ("many", 96)],
)
def test_active_batch_limit_defaults_to_96_and_reads_a_positive_override(
    monkeypatch, raw, expected
):
    if raw is None:
        monkeypatch.delenv(score_batches.MAX_ACTIVE_ENV, raising=False)
    else:
        monkeypatch.setenv(score_batches.MAX_ACTIVE_ENV, raw)
    assert score_batches._max_active() == expected


def test_inflight_limit_defaults_to_240_and_reads_a_positive_override(monkeypatch):
    monkeypatch.delenv(score_batches.MAX_INFLIGHT_ENV, raising=False)
    assert score_batches._max_inflight() == 240
    monkeypatch.setenv(score_batches.MAX_INFLIGHT_ENV, "512")
    assert score_batches._max_inflight() == 512
    monkeypatch.setenv(score_batches.MAX_INFLIGHT_ENV, "0")
    assert score_batches._max_inflight() == 240


def test_runner_reads_its_environment_settings_once_at_start(monkeypatch):
    monkeypatch.setenv(score_batches.MAX_ACTIVE_ENV, "7")
    monkeypatch.setenv(score_batches.MAX_INFLIGHT_ENV, "11")
    monkeypatch.setenv(score_batches.CAPACITY_WAIT_ENV, "90")
    runner = score_batches.ScoreBatchRunner(send=lambda row, key, request: _ok(request))
    monkeypatch.setenv(score_batches.MAX_ACTIVE_ENV, "1")
    monkeypatch.setenv(score_batches.CAPACITY_WAIT_ENV, "5")
    assert runner.max_active == 7
    assert runner.capacity_wait == 90.0
    long_units = score_batches.SHORT_ITEMS_PER_SLOT
    for _ in range(11):
        assert runner.inflight.acquire(long_units, blocking=False)
    assert not runner.inflight.acquire(1, blocking=False)


def _req(max_tokens=None, **extra):
    request = {"messages": [{"role": "user", "content": "q"}], **extra}
    if max_tokens is not None:
        request["max_tokens"] = max_tokens
    return request


def test_inflight_default_is_48_per_reserved_9b_base_worker():
    from flash.serving.lambda_cloud import reserved

    assert score_batches.DEFAULT_MAX_INFLIGHT == 48 * reserved.SLOT_COUNT


@pytest.mark.parametrize(
    ("request_", "short"),
    [
        (_req(1), True),
        (_req(16), True),
        (_req(17), False),
        (_req(), False),
        (_req(max_completion_tokens=4), True),
        (_req(4, max_completion_tokens=64), True),
        (_req(4, n=4), True),
        (_req(4, n=5), False),
        ({"messages": [{"role": "user", "content": "x" * 40_000}], "max_tokens": 1}, False),
    ],
)
def test_short_requests_are_few_tokens_from_a_small_prompt(request_, short):
    assert score_batches.is_short_request(request_) is short
    expected = 1 if short else score_batches.SHORT_ITEMS_PER_SLOT
    assert score_batches.request_units(request_) == expected


def test_weighted_semaphore_counts_units_and_clamps_oversized_weights():
    sem = score_batches.WeightedSemaphore(8)
    assert sem.acquire(8, blocking=False)
    assert not sem.acquire(1, blocking=False)
    sem.release(8)
    for _ in range(8):
        assert sem.acquire(1, blocking=False)
    assert not sem.acquire(1, blocking=False)
    for _ in range(8):
        sem.release(1)
    assert sem.acquire(100, blocking=False)  # clamped to the capacity, never stuck forever
    sem.release(100)
    with pytest.raises(ValueError, match="too many"):
        sem.release(1)
    assert sem.available == 8


def test_weighted_semaphore_serves_a_heavy_waiter_before_later_light_ones():
    sem = score_batches.WeightedSemaphore(8)
    assert sem.acquire(4, blocking=False)
    order: list[str] = []
    heavy_waiting = threading.Event()

    def heavy():
        heavy_waiting.set()
        sem.acquire(8)
        order.append("heavy")
        sem.release(8)

    thread = threading.Thread(target=heavy)
    thread.start()
    heavy_waiting.wait(2)
    deadline = time.monotonic() + 2
    while not sem._queue and time.monotonic() < deadline:
        time.sleep(0.01)
    # Four units are free, but the heavy waiter is ahead: a light request must queue behind it.
    assert not sem.acquire(1, blocking=False)
    assert not sem.acquire(1, timeout=0.05)
    sem.release(4)
    thread.join(2)
    assert order == ["heavy"]
    assert sem.acquire(1, blocking=False)


def test_short_requests_run_eight_to_a_slot_and_long_ones_one(monkeypatch):
    peak = {"short": 0, "long": 0}
    live = {"short": 0, "long": 0}
    lock = threading.Lock()
    gate = threading.Event()

    def send(row, key, request):
        kind = "short" if request["max_tokens"] == 1 else "long"
        with lock:
            live[kind] += 1
            peak[kind] = max(peak[kind], live[kind])
        gate.wait(0.05)
        with lock:
            live[kind] -= 1
        return _ok(request)

    short = _body(40, concurrency=2)
    for request in short["requests"]:
        request["max_tokens"] = 1
    long = _body(12, concurrency=2)
    for request in long["requests"]:
        request["max_tokens"] = 4096
    monkeypatch.setenv(score_batches.MAX_INFLIGHT_ENV, "64")
    runner = score_batches.ScoreBatchRunner(send=send)
    short_id = _submit(short)["batch_id"]
    long_id = _submit(long)["batch_id"]
    _drain(runner)
    assert _result(short_id)["state"] == "done"
    assert _result(long_id)["state"] == "done"
    # concurrency=2 slots: up to 16 short requests at once, but never more than 2 long ones.
    assert 2 < peak["short"] <= 16
    assert peak["long"] <= 2


def test_long_requests_never_exceed_the_plane_wide_slot_budget(monkeypatch):
    live, peak, lock = [0], [0], threading.Lock()

    def send(row, key, request):
        with lock:
            live[0] += 1
            peak[0] = max(peak[0], live[0])
        time.sleep(0.02)
        with lock:
            live[0] -= 1
        return _ok(request)

    monkeypatch.setenv(score_batches.MAX_INFLIGHT_ENV, "3")
    runner = score_batches.ScoreBatchRunner(send=send)
    ids = []
    for _ in range(3):
        body = _body(6, concurrency=4)
        for request in body["requests"]:
            request["max_tokens"] = 2048
        ids.append(_submit(body)["batch_id"])
    _drain(runner)
    assert all(_result(batch_id)["state"] == "done" for batch_id in ids)
    assert peak[0] <= 3


# chunked sending ---------------------------------------------------------------------------


def _short_body(count, **extra):
    body = _body(count, **extra)
    for request in body["requests"]:
        request["max_tokens"] = 1
    return body


def test_chunked_sending_is_off_unless_enabled(monkeypatch):
    monkeypatch.delenv(score_batches.CHUNKED_ENV, raising=False)
    assert score_batches.ScoreBatchRunner(send=_ok).chunked is False
    monkeypatch.setenv(score_batches.CHUNKED_ENV, "1")
    assert score_batches.ScoreBatchRunner(send=_ok).chunked is True


def test_chunks_carry_short_requests_and_long_ones_go_alone(monkeypatch):
    monkeypatch.setenv(score_batches.CHUNK_SIZE_ENV, "4")
    chunks, singles = [], []
    lock = threading.Lock()

    def send_chunk(row, key, requests):
        with lock:
            chunks.append([r["messages"][0]["content"] for r in requests])
        return [_ok(r) for r in requests]

    def send(row, key, request):
        with lock:
            singles.append(request["messages"][0]["content"])
        return _ok(request)

    body = _short_body(10)
    body["requests"][3]["max_tokens"] = 4096
    batch = _submit(body)
    runner = score_batches.ScoreBatchRunner(send=send, send_chunk=send_chunk, chunked=True)
    _drain(runner)
    done = _result(batch["batch_id"])
    assert done["state"] == "done"
    assert [r["response"]["choices"][0]["message"]["content"] for r in done["results"]] == [
        f"q{i}" for i in range(10)
    ]
    # the capacity probe goes alone, as does the long request; the rest travel in chunks of <=4
    assert sorted(singles) == ["q0", "q3"]
    assert all(len(chunk) <= 4 for chunk in chunks)
    assert sorted(c for chunk in chunks for c in chunk) == sorted(
        f"q{i}" for i in range(10) if i not in (0, 3)
    )


def test_only_failed_items_of_a_chunk_are_retried(monkeypatch):
    sent: list[list[str]] = []
    failed_once: set[str] = set()

    def send_chunk(row, key, requests):
        sent.append([r["messages"][0]["content"] for r in requests])
        out = []
        for r in requests:
            text = r["messages"][0]["content"]
            if text == "q2" and text not in failed_once:
                failed_once.add(text)
                out.append(HTTPException(429, "slow down"))
            elif text == "q3":
                out.append(HTTPException(400, "bad request"))
            else:
                out.append(_ok(r))
        return out

    batch = _submit(_short_body(5))
    runner = score_batches.ScoreBatchRunner(send=_ok_send, send_chunk=send_chunk, chunked=True)
    _drain(runner)
    results = _result(batch["batch_id"])["results"]
    assert sent == [["q1", "q2", "q3", "q4"], ["q2"]]
    assert "response" in results[2]
    assert results[3]["status_code"] == 400
    assert "response" in results[4]


def test_a_retryable_chunk_failure_retries_the_chunk_then_records_each_error(monkeypatch):
    calls = []

    def send_chunk(row, key, requests):
        calls.append(len(requests))
        raise httpx.ConnectError("down")

    batch = _submit(_short_body(3))
    runner = score_batches.ScoreBatchRunner(send=_ok_send, send_chunk=send_chunk, chunked=True)
    _drain(runner)
    results = _result(batch["batch_id"])["results"]
    assert calls == [2] * score_batches.ITEM_ATTEMPTS
    assert "response" in results[0]
    assert all("down" in results[i]["error"] for i in (1, 2))


def test_serving_without_the_chunk_route_falls_back_to_one_request_each():
    import flash.serve.deployment.deploy as serving_deploy

    chunk_calls, singles = [], []

    def send_chunk(row, key, requests):
        chunk_calls.append(len(requests))
        raise serving_deploy.ChatBatchUnsupported("old serving")

    def send(row, key, request):
        singles.append(request["messages"][0]["content"])
        return _ok(request)

    first = _submit(_short_body(6))
    runner = score_batches.ScoreBatchRunner(send=send, send_chunk=send_chunk, chunked=True)
    _drain(runner)
    assert _result(first["batch_id"])["state"] == "done"
    assert all("response" in r for r in _result(first["batch_id"])["results"])
    assert sorted(singles) == [f"q{i}" for i in range(6)]
    assert runner.chunks_unsupported.is_set()
    calls_before = len(chunk_calls)
    _submit(_short_body(3, batch_id="second"))
    _drain(runner)
    assert len(chunk_calls) == calls_before  # later batches do not try chunks again


def test_a_chunk_past_the_deadline_marks_its_items_unfinished():
    batch = _submit(_short_body(4))
    runner = score_batches.ScoreBatchRunner(
        send=_ok_send, send_chunk=lambda *a: pytest.fail("must not send"), chunked=True
    )
    work = score_batches._Batch(runner, runner._claim(time.time()))
    work.stop_at = time.time() - 1
    requests = json.loads((work.folder / "requests.json").read_text())
    work._run_chunk([1, 2, 3], requests, lambda indices: pytest.fail("no requeue"))
    results = score_batches._results(batch["batch_id"])
    assert all(results[i]["unfinished"] for i in (1, 2, 3))


def test_base_chunks_forward_the_same_fields_as_single_requests(monkeypatch):
    import flash.serve.deployment.deploy as serving_deploy

    single, batched = {}, {}
    monkeypatch.setattr(
        serving_deploy, "base_chat", lambda model, **kw: single.update(model=model, **kw) or {}
    )

    def chat_batch(model, items, **kw):
        batched.update(model=model, items=items, **kw)
        return [{} for _ in items]

    monkeypatch.setattr(serving_deploy, "chat_batch", chat_batch)
    row = {
        "run_id": None,
        "target": MODEL,
        "thinking": None,
        "org_id": "org-test",
        "api_key_id": "key-9",
    }
    request = {"messages": [{"role": "user", "content": "x"}], "max_tokens": 1, "logprobs": True}
    score_batches._send_request(row, INTERNAL, request)
    outcomes = score_batches._send_chunk(row, INTERNAL, [request, {"messages": "bad"}])
    assert batched["items"] == [
        {k: v for k, v in single.items() if k not in {"model", "org_id", "timeout_s", "api_key_id"}}
    ]
    assert batched["api_key_id"] == single["api_key_id"] == "key-9"
    assert batched["org_id"] == "org-test"
    assert outcomes[0] == {}
    assert isinstance(outcomes[1], Exception)


def _ok_send(row, key, request):
    return _ok(request)
