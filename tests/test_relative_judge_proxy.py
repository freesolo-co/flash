"""The plane's relative-judge proxy: the River key stays on the plane, tokens are run-scoped."""

from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from flash.server.domain.ops import judge
from flash.server.routes import judge as judge_route

RIVER_KEY = "river-platform-key-never-on-workers"
MESSAGES = [{"role": "system", "content": "rank"}, {"role": "user", "content": "trajectories"}]
RIVER_ANSWER = {
    "choices": [{"message": {"content": '{"scores": []}'}}],
    "usage": {"prompt_tokens": 120, "completion_tokens": 30},
}


@pytest.fixture
def plane(monkeypatch, tmp_path):
    """A plane offering the judge, with run-a running and run-done finished."""
    from flash.runner.lifecycle import state, status

    monkeypatch.setenv("RIVER_API_KEY", RIVER_KEY)
    monkeypatch.setenv("FLASH_PUBLIC_URL", "https://flash.example/")
    monkeypatch.setenv("FREESOLO_INTERNAL_KEY", "controller-signing-key")
    monkeypatch.setattr(state, "RUNS_DIR", str(tmp_path))
    states = {"run-a": "running", "run-b": "running", "run-done": "done"}

    def get_status(run_id):
        if run_id not in states:
            raise FileNotFoundError(run_id)
        return SimpleNamespace(state=states[run_id])

    monkeypatch.setattr(status, "get_status", get_status)
    monkeypatch.setattr(judge, "_limits", {})
    return tmp_path


def _river(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def _bearer(run_id):
    return f"Bearer {judge.run_token(run_id)}"


def test_worker_gets_a_run_token_and_never_the_river_key(plane):
    from flash.providers._lifecycle.instances.instance import build_payload
    from flash.schema import spec_from_dict
    from tests._helpers.source_snapshot import valid_source_snapshot

    spec = spec_from_dict(
        {
            "model": "Qwen/Qwen3.5-9B-Base",
            "algorithm": "grpo",
            "environment": {"id": "acme/support/answers", "secrets": ["RIVER_API_KEY"]},
        }
    )
    payload = build_payload(
        spec,
        0,
        arm="spot",
        runtime_secrets={"RIVER_API_KEY": "customer-own-key"},
        source_snapshot=valid_source_snapshot(),
        deadline_at=time.time() + 3600,
    )
    env = payload["env"]
    assert env["FLASH_JUDGE_URL"] == f"https://flash.example/v1/runs/{spec.run_id}/judge"
    assert env["FLASH_JUDGE_TOKEN"] == judge.run_token(spec.run_id)
    assert RIVER_KEY not in json.dumps(payload)
    assert "controller-signing-key" not in json.dumps(payload)
    assert env.get("RIVER_API_KEY") == "customer-own-key"  # only what the customer sent


def test_proxy_calls_river_with_the_platform_key_and_logs_usage(plane):
    seen = []

    def river(request):
        seen.append(request)
        return httpx.Response(200, json=RIVER_ANSWER)

    payload = {"model": "moonshotai/Kimi-K3.1-Pro", "messages": MESSAGES}
    out = judge.complete("run-a", _bearer("run-a"), payload, client=_river(river))
    assert out == {"content": '{"scores": []}'}
    assert str(seen[0].url) == "https://api.river.ai/v1/chat/completions"
    assert seen[0].headers["authorization"] == f"Bearer {RIVER_KEY}"
    assert json.loads(seen[0].content)["response_format"] == {"type": "json_object"}
    usage = [
        json.loads(line) for line in (plane / "run-a.judge-usage.jsonl").read_text().splitlines()
    ]
    assert usage[0]["input_tokens"] == 120
    assert usage[0]["output_tokens"] == 30


def test_proxy_rejects_other_runs_finished_runs_and_bad_requests(plane):
    ok = _river(lambda r: httpx.Response(200, json=RIVER_ANSWER))
    payload = {"model": "m", "messages": MESSAGES}
    cases = [
        ("run-a", _bearer("run-b"), payload, 401),  # another run's token
        ("run-a", None, payload, 401),
        ("run-done", _bearer("run-done"), payload, 409),
        ("run-gone", _bearer("run-gone"), payload, 404),
        ("run-a", _bearer("run-a"), {"model": "m", "messages": [{"role": "tool"}]}, 400),
    ]
    for run_id, auth, body, status in cases:
        with pytest.raises(judge.JudgeError) as caught:
            judge.complete(run_id, auth, body, client=ok)
        assert caught.value.status == status, (run_id, status)


def test_proxy_backs_off_on_river_rate_limits_then_reports_failure(plane):
    replies = [
        httpx.Response(429, headers={"retry-after": "2"}),
        httpx.Response(200, json=RIVER_ANSWER),
    ]
    sleeps: list[float] = []
    payload = {"model": "m", "messages": MESSAGES}
    river = _river(lambda r: replies.pop(0))
    judge.complete("run-a", _bearer("run-a"), payload, client=river, sleep=sleeps.append)
    assert sleeps == [2.0]
    always = _river(lambda r: httpx.Response(429))
    with pytest.raises(judge.JudgeError) as caught:
        judge.complete("run-a", _bearer("run-a"), payload, client=always, sleep=lambda _: None)
    assert caught.value.status == 502


def test_proxy_caps_concurrency_and_rate_per_run(plane, monkeypatch):
    release = threading.Event()
    entered = threading.Semaphore(0)

    def slow(request):
        entered.release()
        release.wait(5)
        return httpx.Response(200, json=RIVER_ANSWER)

    payload = {"model": "m", "messages": MESSAGES}
    threads = [
        threading.Thread(
            target=judge.complete,
            args=("run-a", _bearer("run-a"), payload),
            kwargs={"client": _river(slow)},
        )
        for _ in range(judge.MAX_CONCURRENT_PER_RUN)
    ]
    for thread in threads:
        thread.start()
    for _ in threads:
        assert entered.acquire(timeout=5)
    ok = _river(lambda r: httpx.Response(200, json=RIVER_ANSWER))
    with pytest.raises(judge.JudgeError, match="concurrency") as caught:
        judge.complete("run-a", _bearer("run-a"), payload, client=ok)
    assert caught.value.status == 429
    judge.complete("run-b", _bearer("run-b"), payload, client=ok)  # other runs unaffected
    release.set()
    for thread in threads:
        thread.join(5)

    monkeypatch.setattr(judge, "MAX_CALLS_PER_MINUTE", 7)  # 4 above + 3 more
    for _ in range(3):
        judge.complete("run-a", _bearer("run-a"), payload, client=ok)
    with pytest.raises(judge.JudgeError, match="rate"):
        judge.complete("run-a", _bearer("run-a"), payload, client=ok)


def test_route_maps_errors_and_limits_body_size(plane, monkeypatch):
    app = FastAPI()
    app.include_router(judge_route.router)
    client = TestClient(app)
    monkeypatch.setattr(
        judge, "_river_client", lambda: _river(lambda r: httpx.Response(200, json=RIVER_ANSWER))
    )
    url = "/v1/runs/run-a/judge"
    body = {"model": "m", "messages": MESSAGES}
    assert client.post(url, json=body, headers={"Authorization": _bearer("run-a")}).json() == {
        "content": '{"scores": []}'
    }
    assert (
        client.post(url, json=body, headers={"Authorization": _bearer("run-b")}).status_code == 401
    )
    huge = {"model": "m", "messages": [{"role": "user", "content": "x" * judge.MAX_BODY_BYTES}]}
    assert (
        client.post(url, json=huge, headers={"Authorization": _bearer("run-a")}).status_code == 413
    )
    monkeypatch.delenv("RIVER_API_KEY")
    assert (
        client.post(url, json=body, headers={"Authorization": _bearer("run-a")}).status_code == 503
    )
