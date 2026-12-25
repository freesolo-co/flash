"""Routing training rounds: the internal endpoint, the runner, resume, caps and callbacks."""

import json
import math
import threading
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from flash.server.domain.ops import routing_pipeline, routing_rounds
from flash.server.domain.ops.routing_pipeline import RoundAborted, RoundStopped
from flash.server.platform import db
from flash.server.platform.deps import require_key

INTERNAL = {"id": 7, "auth_kind": "internal"}
CURRENT = {
    "provider": "openai",
    "model": "gpt-x",
    "input_usd_per_mtok": 10.0,
    "output_usd_per_mtok": 30.0,
}
SMALL = {
    "provider": "freesolo",
    "model": "Qwen/Qwen3.5-9B",
    "input_usd_per_mtok": None,
    "output_usd_per_mtok": None,
}
MID = {
    "provider": "anthropic",
    "model": "claude-mid",
    "input_usd_per_mtok": 1.0,
    "output_usd_per_mtok": 5.0,
}


@pytest.fixture(autouse=True)
def _store(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "server.db"))
    monkeypatch.setenv("FLASH_DATA_DIR", str(tmp_path / "data"))


def _line(index):
    return json.dumps(
        {
            "id": f"r{index}",
            "created_at": 1_000 + index,
            "routed_model": "gpt-x",
            "request_payload": {
                "messages": [{"role": "user", "content": f"q{index}"}],
                "stream": False,
            },
            "response_payload": {"choices": [{"message": {"content": f"ref{index}"}}]},
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "status_code": 200,
        }
    )


def _lines(count=150):
    return [_line(index) for index in range(count)]


def _body(round_id="round-1", **extra):
    body = {
        "round_id": round_id,
        "org_id": "org-1",
        "router": {
            "id": "router-1",
            "project_id": "4f2c1f5e-8c1a-4b55-9a3c-2d7e8f9a0b1c",
            "slug": "acme",
            "current": CURRENT,
            "candidates": [SMALL, MID],
        },
        "dataset_url": "https://api.freesolo.test/api/routing/internal/rounds/round-1/dataset",
        "callback_url": "https://api.freesolo.test/api/routing/internal/rounds/round-1/status",
    }
    body.update(extra)
    return body


class FakeIO:
    judge_model = "judge/model"

    def __init__(self, lines=None):
        self.lines = _lines() if lines is None else lines
        self.lock = threading.Lock()
        self.chats = []
        self.judged = []
        self.submitted = []
        self.waits = []
        self.scored = []
        self.chat_error = None
        self.usage = (100, 50)
        self.wait_effect = None
        self.submit_effect = None

    def fetch_dataset(self, url):
        return list(self.lines)

    def prices(self, org_id, ref):
        if ref["provider"] == "freesolo":
            return (0.1, 0.2)
        return (ref["input_usd_per_mtok"], ref["output_usd_per_mtok"])

    def chat(self, org_id, ref, body):
        question = body["messages"][0]["content"]
        with self.lock:
            self.chats.append((ref["model"], question))
        if self.chat_error and self.chat_error(ref, question):
            raise RuntimeError("upstream down")
        prompt, completion = self.usage
        return {
            "choices": [{"message": {"content": f"{ref['model']}:{question}"}}],
            "usage": {"prompt_tokens": prompt, "completion_tokens": completion},
        }

    def judge(self, messages):
        user = messages[1]["content"]
        with self.lock:
            self.judged.append(user)
        # The small model is acceptable on even questions, the mid model always.
        number = int(user.split("user: q", 1)[1].split("\n", 1)[0])
        good = "claude-mid:" in user or number % 2 == 0
        return json.dumps({"verdict": "tie" if good else "A"})

    def new_scorer_run_id(self):
        return "scorer-run"

    def submit_scorer(self, round_id, org_id, project_id, records, run_id, *, stopped):
        assert not stopped()
        # Idempotent like the real I/O: a run already submitted is not submitted again.
        if any(submitted[-1] == run_id for submitted in self.submitted):
            return
        if self.submit_effect is not None:
            effect, self.submit_effect = self.submit_effect, None
            raise effect
        self.submitted.append((round_id, org_id, project_id, records, run_id))

    def wait_scorer(self, run_id, org_id, project_id, stopped):
        self.waits.append(run_id)
        if self.wait_effect is not None:
            effect, self.wait_effect = self.wait_effect, None
            raise effect
        return f"{run_id}/final"

    def score(self, org_id, project_id, checkpoint_id, messages):
        user = messages[1]["content"]
        with self.lock:
            self.scored.append(user)
        number = int(user.split("user: q", 1)[1].split("\n", 1)[0])
        small = "Candidate model: Qwen/Qwen3.5-9B" in user
        p_yes = 0.9 if (not small or number % 2 == 0) else 0.1
        top = [
            {"token": "Y", "logprob": math.log(p_yes)},
            {"token": "N", "logprob": math.log(1 - p_yes)},
        ]
        return {
            "choices": [
                {"logprobs": {"content": [{"token": "Y", "logprob": 0, "top_logprobs": top}]}}
            ]
        }


class Posts:
    def __init__(self, statuses=None):
        self.calls = []
        self.statuses = list(statuses or [])

    def __call__(self, url, body):
        self.calls.append((url, body))
        if body["status"] in ("succeeded", "failed") and self.statuses:
            return self.statuses.pop(0)
        return 200

    def final(self):
        return [body for _, body in self.calls if body["status"] != "running"]


def _drain(runner, timeout=20.0):
    deadline = time.monotonic() + timeout
    runner.tick()
    while time.monotonic() < deadline:
        for _, thread in list(runner.active.values()):
            thread.join(max(0.0, deadline - time.monotonic()))
        runner.tick()
        if not runner.active:
            return
    raise AssertionError("routing round did not finish")


def _runner(io, posts=None, clock=time.time):
    return routing_rounds.RoutingRoundRunner(io=io, post=posts or Posts(), clock=clock)


# ---------------------------------------------------------------------------------------------
# endpoint


def _client(key=INTERNAL):
    from flash.server.routes import routing

    app = FastAPI()
    app.include_router(routing.router)
    app.dependency_overrides[require_key] = lambda: key
    return TestClient(app)


def test_endpoint_accepts_a_round_with_202_and_is_idempotent():
    client = _client()
    response = client.post("/v1/routing/rounds", json=_body())
    assert response.status_code == 202
    assert response.json() == {
        "round_id": "round-1",
        "state": "queued",
        "phase": None,
        "scorer_model": None,
        "error": None,
        "n_requests": None,
        "n_train": None,
        "n_eval": None,
    }
    again = client.post("/v1/routing/rounds", json=_body())
    assert again.status_code == 202
    conflict = client.post("/v1/routing/rounds", json=_body(org_id="other"))
    assert conflict.status_code == 409
    assert json.loads(routing_rounds.get_row("round-1")["payload"])["org_id"] == "org-1"


def test_endpoint_takes_only_the_internal_key():
    client = _client({"id": 9, "auth_kind": "freesolo_api_key", "org_id": "org-1"})
    assert client.post("/v1/routing/rounds", json=_body()).status_code == 403
    assert routing_rounds.get_row("round-1") is None


@pytest.mark.parametrize(
    ("change", "detail"),
    [
        ({"round_id": "bad id!"}, "round_id"),
        ({"org_id": " "}, "org_id"),
        ({"router": []}, "router must be"),
        ({"router": {"current": CURRENT, "candidates": []}}, "candidates must list"),
        ({"router": {"current": {**CURRENT, "provider": "x"}, "candidates": [SMALL]}}, "provider"),
        ({"router": {"current": CURRENT, "candidates": [{**SMALL, "model": ""}]}}, "model"),
        (
            {"router": {"current": CURRENT, "candidates": [{**MID, "input_usd_per_mtok": -1}]}},
            "non-negative",
        ),
        ({"router": {"current": CURRENT, "candidates": [SMALL, SMALL]}}, "distinct"),
        ({"router": {"current": CURRENT, "candidates": [CURRENT]}}, "distinct"),
        ({"router": {"current": CURRENT, "candidates": [SMALL], "project_id": "x"}}, "UUID"),
        ({"dataset_url": "ftp://x"}, "dataset_url"),
        ({"callback_url": None}, "callback_url"),
    ],
)
def test_endpoint_rejects_malformed_rounds(change, detail):
    response = _client().post("/v1/routing/rounds", json=_body(**change))
    assert response.status_code == 400
    assert detail in response.json()["detail"]


def test_router_project_is_required_and_normalized():
    given = "4f2c1f5e-8c1a-4b55-9a3c-2d7e8f9a0b1c"
    payload = routing_rounds.validate(
        _body(router={"current": CURRENT, "candidates": [SMALL], "project_id": given.upper()})
    )
    assert payload["project_id"] == given
    body = _body()
    del body["router"]["project_id"]
    assert _client().post("/v1/routing/rounds", json=body).status_code == 400


def test_intake_matches_backend_model_and_criteria_limits():
    body = _body()
    body["router"]["current"] = {**CURRENT, "model": "m" * 300}
    body["router"]["evaluation_criteria"] = "  " + "q" * 2000 + "  "
    assert routing_rounds.validate(body)["router"]["evaluation_criteria"] == "q" * 2000
    for invalid in ("x" * 2001, 42):
        body["router"]["evaluation_criteria"] = invalid
        assert _client().post("/v1/routing/rounds", json=body).status_code == 400
    body["router"]["evaluation_criteria"] = None
    body["router"]["current"]["model"] += "x"
    assert _client().post("/v1/routing/rounds", json=body).status_code == 400


# ---------------------------------------------------------------------------------------------
# a whole round


def test_round_replays_judges_trains_scores_and_reports_metrics():
    io, posts = FakeIO(), Posts()
    body = _body()
    body["router"]["evaluation_criteria"] = "  Prefer citations  "
    routing_rounds.submit(body, INTERNAL)
    _drain(_runner(io, posts))
    assert all("Prefer citations" in text for text in io.judged)
    assert all("Prefer citations" not in text for text in io.scored)

    # 150 distinct requests: 30 newest held out (min 50 applies) -> 100 train, 50 eval.
    assert len(io.chats) == 150 * 2
    assert {model for model, _ in io.chats} == {"Qwen/Qwen3.5-9B", "claude-mid"}
    assert len(io.judged) == 150 * 2
    assert len(io.scored) == 50 * 2
    [(round_id, org_id, project_id, records, run_id)] = io.submitted
    assert run_id == "scorer-run"
    assert (round_id, org_id) == ("round-1", "org-1")
    assert project_id == routing_rounds.validate(_body())["project_id"]
    assert len(records) == 100 * 2
    assert records[0] == {
        "input": "Candidate model: Qwen/Qwen3.5-9B\nReference model: gpt-x\n\nRequest:\nuser: q0",
        "output": "Y",
    }
    assert records[2]["output"] == "N"  # q1 on the small model

    assert posts.calls[0] == (_body()["callback_url"], {"status": "running"})
    [final] = posts.final()
    assert final["status"] == "succeeded"
    assert final["scorer_model"] == "scorer-run/final"
    assert (final["n_requests"], final["n_train"], final["n_eval"]) == (150, 100, 50)
    metrics = final["metrics"]
    assert metrics["n_eval"] == 50
    assert metrics["judge"] == "judge/model"
    assert metrics["baseline"]["model"] == "gpt-x"
    # 100 prompt + 50 completion tokens at $10/$30 per Mtok
    assert metrics["baseline"]["usd_per_1k_requests"] == pytest.approx(2.5)
    # The scorer is right on every row, so every mode routes all traffic away from current:
    # the small model where it is acceptable (cheapest first), the mid model elsewhere.
    for mode in metrics["modes"].values():
        assert mode["quality"] == 1.0
        assert mode["share"] == {"gpt-x": 0.0, "Qwen/Qwen3.5-9B": 0.5, "claude-mid": 0.5}
    assert [c["model"] for c in metrics["candidates"]] == ["Qwen/Qwen3.5-9B", "claude-mid"]
    assert metrics["candidates"][1] == {
        "model": "claude-mid",
        "acceptable_rate": 1.0,
        "n_judged": 150,
    }
    assert set(metrics["thresholds"]["balanced"]) == {"Qwen/Qwen3.5-9B", "claude-mid"}

    row = routing_rounds.get_row("round-1")
    assert row["state"] == "succeeded"
    assert row["callback_pending"] == 0
    assert row["scorer_run_id"] == "scorer-run"


@pytest.mark.parametrize("group", ["train", "eval"])
def test_resume_rejects_legacy_multimodal_split_before_paid_work(group):
    io, posts = FakeIO(), Posts()
    routing_rounds.submit(_body(), INTERNAL)
    folder = routing_rounds.rounds_dir() / "round-1"
    folder.mkdir(parents=True, exist_ok=True)
    split = {"train": [], "eval": []}
    split[group].append({"request": {"messages": [{"content": [{"type": "image_url"}]}]}})
    (folder / "split.json").write_text(json.dumps(split))
    _drain(_runner(io, posts))
    assert not io.chats
    assert not io.judged
    assert not io.submitted
    assert posts.final()[0]["status"] == "failed"
    assert "non-text" in posts.final()[0]["error"]


def test_round_resumes_after_a_restart_without_redoing_recorded_work():
    io, posts = FakeIO(), Posts()
    io.wait_effect = RoundStopped("plane stepping down")
    routing_rounds.submit(_body(), INTERNAL)
    first = _runner(io, posts)
    _drain(first)
    row = routing_rounds.get_row("round-1")
    assert row["state"] == "running"
    assert row["scorer_run_id"] == "scorer-run"
    assert row["phase"] == "train"
    first.release()

    later = time.time() + routing_rounds.STALE_SECONDS + 1
    _drain(_runner(io, posts, clock=lambda: later))
    assert len(io.chats) == 300
    assert len(io.judged) == 300
    assert len(io.submitted) == 1
    assert io.waits == ["scorer-run", "scorer-run"]
    assert [body["status"] for body in posts.final()] == ["succeeded"]


def test_a_crash_mid_submission_resumes_with_the_recorded_scorer_run():
    io, posts = FakeIO(), Posts()
    io.submit_effect = RoundStopped("plane stepping down while submitting")
    routing_rounds.submit(_body(), INTERNAL)
    first = _runner(io, posts)
    _drain(first)
    # The run id is recorded before submission is attempted.
    assert routing_rounds.get_row("round-1")["scorer_run_id"] == "scorer-run"
    assert io.submitted == []
    first.release()

    later = time.time() + routing_rounds.STALE_SECONDS + 1
    _drain(_runner(io, posts, clock=lambda: later))
    assert [entry[-1] for entry in io.submitted] == ["scorer-run"]
    assert io.waits == ["scorer-run"]
    assert [body["status"] for body in posts.final()] == ["succeeded"]


def test_a_runner_never_reclaims_a_round_it_is_still_executing():
    routing_rounds.submit(_body(), INTERNAL)
    now = time.time()
    runner = _runner(FakeIO(), clock=lambda: now)
    row = runner._claim(now)
    assert row is not None
    runner.active[row["round_id"]] = (threading.Event(), threading.Thread(target=lambda: None))
    # Its heartbeat lapsed (a slow tick), but the round is still running here.
    assert runner._claim(now + routing_rounds.STALE_SECONDS + 1) is None


def test_a_stale_owner_loses_the_round_to_another_runner():
    routing_rounds.submit(_body(), INTERNAL)
    now = time.time()
    first = _runner(FakeIO(), clock=lambda: now)
    assert first._claim(now) is not None
    assert first._claim(now) is None
    assert _runner(FakeIO())._claim(now + 1) is None
    assert _runner(FakeIO())._claim(now + routing_rounds.STALE_SECONDS + 1) is not None
    with pytest.raises(RoundStopped):
        first._update("round-1", phase="x")


def test_reclaimed_owner_discards_late_results_and_stops_issuing_requests(monkeypatch):
    monkeypatch.setenv(routing_pipeline.CONCURRENCY_ENV, "1")
    io, posts = FakeIO(_lines(100)), Posts()
    io.usage = (1_000_000, 750_000)  # $0.25 each, much more than the reservation
    first = _runner(io, posts)
    second = _runner(io, posts)
    body = _body()
    body["router"]["candidates"] = [SMALL]
    routing_rounds.submit(body, INTERNAL)
    now = time.time()
    row = first._claim(now)
    original = io.chat

    def reclaim(*args):
        assert second._claim(now + routing_rounds.STALE_SECONDS + 1) is not None
        return original(*args)

    io.chat = reclaim
    first.execute(row, threading.Event())
    assert len(io.chats) == 1
    assert not (routing_rounds.rounds_dir() / "round-1" / "replay.jsonl").exists()
    assert not posts.final()
    assert not io.submitted

    # The successor must retry the missing answer, but the lost owner's actual spend
    # still counts. The 101st call would exceed $25 and must not be dispatched.
    io.chat = original
    second.execute(routing_rounds.get_row("round-1"), threading.Event())
    assert len(io.chats) == 100
    assert io.chats[0] == io.chats[1]
    assert "replay cost cap" in posts.final()[0]["error"]
    assert not io.judged
    assert not io.submitted


def test_restart_keeps_reservation_for_interrupted_request(monkeypatch, tmp_path):
    body = _body()
    body["router"]["candidates"] = [SMALL]
    spec = routing_pipeline.RoundSpec(
        "round-1", "org-1", body["router"]["project_id"], body["router"], body["dataset_url"]
    )
    io = FakeIO(_lines(100))

    def execution():
        return routing_pipeline.RoundExecution(
            spec, io, tmp_path, update=lambda **kw: None, stopped=lambda: False
        )

    train, _ = execution().prepare()
    # A restarted process may have no usage or result from an already dispatched call.
    monkeypatch.setattr(routing_pipeline, "REPLAY_BUDGET_USD", 0.00002)  # one reservation
    original = io.chat

    def interrupt(*args):
        # The reservation must be durable before dispatch, not just in a finally block.
        assert json.loads((tmp_path / "replay_budget.json").read_text()) == {"fleet_usd": 0.00002}
        original(*args)
        raise RoundStopped("lost before receiving usage")

    io.chat = interrupt
    with pytest.raises(RoundStopped):
        execution().replay(train[:1])
    io.chat = original
    with pytest.raises(RoundAborted, match="replay cost cap"):
        execution().replay(train[:1])
    assert len(io.chats) == 1


@pytest.mark.parametrize("status", [404, 409, 503, None])
def test_running_callback_must_be_accepted_before_any_work(status):
    io = FakeIO()
    routing_rounds.submit(_body(), INTERNAL)
    _drain(_runner(io, lambda url, body: status))
    row = routing_rounds.get_row("round-1")
    assert row["state"] == ("failed" if status in (404, 409) else "running")
    assert not io.chats
    assert not io.submitted


def test_eval_only_failures_abort_before_scorer_training():
    io, posts = FakeIO(_lines(250)), Posts()
    io.chat_error = lambda ref, question: int(question[1:]) >= 200
    routing_rounds.submit(_body(), INTERNAL)
    _drain(_runner(io, posts))
    assert "eval failure rate" in posts.final()[0]["error"]
    assert not io.submitted


def test_scorer_fallback_stops_decision_at_first_error():
    io, posts = FakeIO(), Posts()
    original = io.score

    def score(org, project, checkpoint, messages):
        if messages[1]["content"].endswith("user: q101") and "Qwen/" in messages[1]["content"]:
            raise ValueError("scorer failed on cheapest")
        return original(org, project, checkpoint, messages)

    io.score = score
    routing_rounds.submit(_body(), INTERNAL)
    _drain(_runner(io, posts))
    metrics = posts.final()[0]["metrics"]
    assert metrics["modes"]["quality"]["share"][CURRENT["model"]] == 1 / 50


def test_replay_failures_above_twenty_percent_abort_the_round():
    io, posts = FakeIO(), Posts()
    io.chat_error = lambda ref, question: ref["provider"] != "freesolo"  # half of all replays
    routing_rounds.submit(_body(), INTERNAL)
    _drain(_runner(io, posts))
    [final] = posts.final()
    assert final["status"] == "failed"
    assert "replay failure rate above 20%" in final["error"]
    assert io.submitted == []
    # it stopped early rather than replaying everything first
    assert len(io.chats) < 300


def test_a_few_replay_failures_are_tolerated():
    io, posts = FakeIO(), Posts()
    io.chat_error = lambda ref, question: ref["provider"] != "freesolo" and question.endswith("7")
    routing_rounds.submit(_body(), INTERNAL)
    _drain(_runner(io, posts))
    [final] = posts.final()
    assert final["status"] == "succeeded"
    assert final["metrics"]["candidates"][1]["n_judged"] == 135


def test_judge_failures_above_twenty_percent_abort_the_round():
    io, posts = FakeIO(), Posts()
    io.judge = lambda messages: "not json"
    routing_rounds.submit(_body(), INTERNAL)
    _drain(_runner(io, posts))
    [final] = posts.final()
    assert final["status"] == "failed"
    assert "judge failure rate above 20%" in final["error"]


def test_freesolo_replays_stop_at_the_cost_cap(monkeypatch):
    io, posts = FakeIO(), Posts()
    # Logged requests are cheap, so the plan fits, but the replays come back enormous.
    io.usage = (10_000_000, 10_000_000)
    monkeypatch.setenv(routing_pipeline.CONCURRENCY_ENV, "1")
    routing_rounds.submit(_body(), INTERNAL)
    _drain(_runner(io, posts))
    [final] = posts.final()
    assert final["status"] == "failed"
    assert "replay cost cap" in final["error"]
    spent = [model for model, _ in io.chats if model == "Qwen/Qwen3.5-9B"]
    # $0.1 + $0.2 per replay with 10M+10M tokens is $3; the cap is $25
    assert len(spent) == 9


def test_budget_counts_final_replay_and_resumed_journal_even_with_price_override(monkeypatch):
    monkeypatch.setenv(routing_pipeline.CONCURRENCY_ENV, "1")
    io = FakeIO(_lines(100))
    io.usage = (1_000_000, 755_000)  # $0.251 * 100 = $25.10 only the final replay exceeds the cap
    io.prices = lambda org, ref: (0.0, 0.0) if "input_usd_per_mtok" in ref else (0.1, 0.2)
    body = _body()
    body["router"]["candidates"] = [{**SMALL, "input_usd_per_mtok": 0, "output_usd_per_mtok": 0}]
    spec = routing_pipeline.RoundSpec(
        "round-1", "org-1", body["router"]["project_id"], body["router"], body["dataset_url"]
    )
    folder = routing_rounds.rounds_dir() / "round-1"
    folder.mkdir(parents=True)
    for _ in range(2):
        execution = routing_pipeline.RoundExecution(
            spec, io, folder, update=lambda **kw: None, stopped=lambda: False
        )
        with pytest.raises(RoundAborted, match="replay cost cap"):
            execution.run()
        assert len(io.chats) == 100
        assert not io.judged
        assert not io.submitted


def test_budget_migrates_legacy_spend_without_charging_external(tmp_path, monkeypatch):
    monkeypatch.setenv(routing_pipeline.CONCURRENCY_ENV, "1")
    body = _body()
    spec = routing_pipeline.RoundSpec(
        "round-1", "org-1", body["router"]["project_id"], body["router"], body["dataset_url"]
    )
    io = FakeIO(_lines(100))
    io.usage = (1_000_000, 750_000)  # $0.25 of fleet spend on the one missing local answer
    journal = routing_pipeline._Journal(tmp_path / "replay.jsonl")
    journal.add({"key": "r0\t" + SMALL["model"], "model": SMALL["model"], "usd": 24.75})
    for _ in range(2):
        execution = routing_pipeline.RoundExecution(
            spec, io, tmp_path, update=lambda **kw: None, stopped=lambda: False
        )
        train, _ = execution.prepare()
        execution.replay(train[:2])
        assert len(io.chats) == 3  # two external and only one new local request
        assert json.loads((tmp_path / "replay_budget.json").read_text()) == {"fleet_usd": 25.0}
        with pytest.raises(RoundAborted, match="replay cost cap"):
            execution.replay(train[:3])


def test_impossible_replay_plan_fails_without_sending_any_requests(monkeypatch):
    monkeypatch.setattr(routing_pipeline, "REPLAY_BUDGET_USD", 0.0001)
    io, posts = FakeIO(), Posts()
    routing_rounds.submit(_body(), INTERNAL)
    _drain(_runner(io, posts))
    assert "replay cost cap" in posts.final()[0]["error"]
    assert not io.chats


def test_the_train_split_is_trimmed_to_fit_the_replay_budget(monkeypatch):
    monkeypatch.setattr(routing_pipeline, "REPLAY_BUDGET_USD", 0.0025)
    io, posts = FakeIO(), Posts()
    routing_rounds.submit(_body(), INTERNAL)
    _drain(_runner(io, posts))
    [final] = posts.final()
    # each replay plans (100 * 0.1 + 50 * 0.2) / 1e6 = $0.00002; eval (50 rows) plans $0.001 and
    # the 80% plan ($0.002) leaves room for 50 train rows, the minimum.
    assert final["status"] == "succeeded"
    assert (final["n_train"], final["n_eval"]) == (50, 50)


def test_too_little_traffic_fails_the_round():
    io, posts = FakeIO(lines=_lines(60)), Posts()
    routing_rounds.submit(_body(), INTERNAL)
    _drain(_runner(io, posts))
    [final] = posts.final()
    assert final == {
        "status": "failed",
        "error": "60 usable distinct requests; a round needs at least 100",
    }


def test_scorer_training_failure_fails_the_round():
    io, posts = FakeIO(), Posts()
    io.wait_effect = RoundAborted("scorer training run scorer-run failed: OOM")
    routing_rounds.submit(_body(), INTERNAL)
    _drain(_runner(io, posts))
    [final] = posts.final()
    assert final["status"] == "failed"
    assert final["error"] == "scorer training run scorer-run failed: OOM"
    assert (final["n_train"], final["n_eval"]) == (100, 50)


def test_unexpected_errors_fail_the_round_without_leaking_detail():
    io, posts = FakeIO(), Posts()

    def boom(url):
        raise KeyError("secret detail")

    io.fetch_dataset = boom
    routing_rounds.submit(_body(), INTERNAL)
    _drain(_runner(io, posts))
    [final] = posts.final()
    assert final == {"status": "failed", "error": "routing round failed: KeyError"}


# ---------------------------------------------------------------------------------------------
# callbacks


def test_final_status_is_retried_until_the_backend_takes_it():
    io, posts = FakeIO(), Posts(statuses=[503, None, 200])
    routing_rounds.submit(_body(), INTERNAL)
    clock = {"now": time.time()}
    runner = _runner(io, posts, clock=lambda: clock["now"])
    _drain(runner)
    assert routing_rounds.get_row("round-1")["callback_pending"] == 1
    runner.deliver_pending(clock["now"])
    assert len(posts.final()) == 1  # not due yet
    clock["now"] += 61
    runner.deliver_pending(clock["now"])
    clock["now"] += 3601
    runner.deliver_pending(clock["now"])
    assert [b["status"] for b in posts.final()] == ["succeeded"] * 3
    row = routing_rounds.get_row("round-1")
    assert (row["callback_pending"], row["callback_attempts"]) == (0, 3)


def test_a_refused_final_status_is_not_retried():
    io, posts = FakeIO(lines=_lines(10)), Posts(statuses=[404])
    routing_rounds.submit(_body(), INTERNAL)
    runner = _runner(io, posts)
    _drain(runner)
    runner.deliver_pending(time.time() + 10_000)
    assert len(posts.final()) == 1
    assert routing_rounds.get_row("round-1")["callback_pending"] == 0


def test_undeliverable_final_status_is_dropped_after_a_day():
    io, posts = FakeIO(lines=_lines(10)), Posts(statuses=[503] * 10)
    routing_rounds.submit(_body(), INTERNAL)
    runner = _runner(io, posts)
    _drain(runner)
    runner.deliver_pending(time.time() + routing_rounds.CALLBACK_RETRY_SECONDS + 10)
    assert routing_rounds.get_row("round-1")["callback_pending"] == 0


def test_cleanup_removes_old_finished_rounds():
    io, posts = FakeIO(lines=_lines(10)), Posts()
    routing_rounds.submit(_body(), INTERNAL)
    runner = _runner(io, posts)
    _drain(runner)
    folder = routing_rounds.rounds_dir() / "round-1"
    assert folder.is_dir()
    runner._cleanup(time.time() + routing_rounds.RETENTION_SECONDS + 10)
    assert routing_rounds.get_row("round-1") is None
    assert not folder.exists()


def test_control_plane_serves_the_endpoint():
    from flash.server.asgi.app import create_app

    assert "/v1/routing/rounds" in create_app().openapi()["paths"]


def test_journal_survives_a_torn_final_line(tmp_path):
    path = tmp_path / "replay.jsonl"
    path.write_text('{"key": "a", "answer": "x"}\n{"key": "b", "error": "e"}\n{"key": "c", "ans')
    journal = routing_pipeline._Journal(path)
    assert set(journal.records) == {"a", "b"}
    assert journal.failures() == 1
    journal.add({"key": "c", "answer": "y"})
    journal.add({"key": "a", "answer": "late"})  # first record wins
    reread = routing_pipeline._Journal(path)
    assert reread.records["c"] == {"key": "c", "answer": "y"}
    assert reread.records["a"]["answer"] == "x"
