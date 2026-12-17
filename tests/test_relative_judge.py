"""Relative (RULER-style) LLM-judge reward for GRPO groups, with a fake judge."""

from __future__ import annotations

import json
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from flash.engine.worker.train.rl.rollout.group_judge import (
    DEFAULT_RUBRIC,
    NEUTRAL_SCORE,
    GroupJudge,
    RelativeJudgeConfig,
    bridge_threads,
    build_judge_messages,
    parse_judge_scores,
    relative_judge_config,
    resolve_run_judge,
    river_complete,
    single_turn_judged_scorer,
)
from flash.engine.worker.train.rl.rollout.identity import RolloutIdentityLedger

PROMPT = [
    {"role": "system", "content": "Be helpful."},
    {"role": "user", "content": "What is 2+2?"},
]


def _traj(answer: str) -> list[dict]:
    return [*PROMPT, {"role": "assistant", "content": answer}]


def _answer(scores: list[float]) -> str:
    entries = [{"trajectory_id": str(i), "score": s} for i, s in enumerate(scores, start=1)]
    return json.dumps({"scores": entries})


class FakeJudge:
    """Scores 1.0 when a trajectory's tail contains "4", else 0.1; scripted answers first."""

    def __init__(self, script=()):
        self.calls: list[list[dict]] = []
        self.script = list(script)
        self.lock = threading.Lock()

    def __call__(self, messages, config):
        with self.lock:
            self.calls.append(messages)
            if self.script:
                step = self.script.pop(0)
                if isinstance(step, Exception):
                    raise step
                return step
        blocks = messages[1]["content"].split('<trajectory id="')[1:]
        return _answer([1.0 if '"4"' in b or " 4" in b else 0.1 for b in blocks])


def _judge(group_size=2, script=(), cache_dir=None, **config):
    fake = FakeJudge(script)
    config = RelativeJudgeConfig(model="fake/judge", **config)
    judge = GroupJudge(config, group_size=group_size, cache_dir=cache_dir, complete=fake)
    return judge, fake


def _run_group(judge, key, answers_and_bases):
    with ThreadPoolExecutor(max_workers=len(answers_and_bases)) as pool:
        futures = [
            pool.submit(judge.submit, key, ordinal, _traj(answer), base)
            for ordinal, (answer, base) in enumerate(answers_and_bases)
        ]
        return [future.result(timeout=10) for future in futures]


def test_parse_scores_in_trajectory_order_and_clamped():
    entries = [{"trajectory_id": "2", "score": 1.4}, {"trajectory_id": "1", "score": "0.25"}]
    text = "```json\n" + json.dumps({"scores": entries}) + "\n```"
    assert parse_judge_scores(text, 2) == [0.25, 1.0]


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        json.dumps({"result": []}),
        _answer([0.1]),  # omits trajectory 2
        _answer([0.1, 0.2, 0.3]),  # id 3 is out of range
        json.dumps({"scores": [{"trajectory_id": "1", "score": 0.1}] * 2}),  # duplicate
        json.dumps({"scores": [{"trajectory_id": "1", "score": None}, {"trajectory_id": "2"}]}),
        _answer([float("nan"), 1.0]),
    ],
)
def test_parse_rejects_malformed_answers(text):
    with pytest.raises(ValueError, match=r"judge|Expecting"):
        parse_judge_scores(text, 2)


def test_judge_prompt_shows_context_once_and_every_tail():
    system, user = (m["content"] for m in build_judge_messages([_traj("4"), _traj("5")], "strict"))
    assert "strict" in system
    assert user.count("What is 2+2?") == 1
    assert user.index("<context>") < user.index('<trajectory id="1">') < user.index('id="2"')
    # identical trajectories share every message; each block must still show its ending.
    user = build_judge_messages([_traj("4"), _traj("4"), _traj("3")], DEFAULT_RUBRIC)[1]["content"]
    assert user.count('"content": "4"') == 2


def test_multi_turn_serialization_keeps_tool_calls_and_replaces_images():
    tool_call = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
    looking = {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "looking"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        ],
        "tool_calls": [tool_call],
    }
    tool_reply = {"role": "tool", "tool_call_id": "c1", "name": "f", "content": "2+2=4"}
    tail = [looking, tool_reply]
    episodes = [[*PROMPT, *tail, {"role": "assistant", "content": a}] for a in ("4", "5")]
    judge, fake = _judge()
    assert judge.score_group(episodes)[0] == [1.0, 0.1]
    user = fake.calls[0][1]["content"]
    # the prompt AND the identical tool turn are context; each tail is the final answer.
    assert user.count("2+2=4") == 1
    assert "base64" not in user
    for expected in ("looking\\n[image]", '"tool_call_id": "c1"', '"arguments": "{}"'):
        assert expected in user


def test_retries_then_neutral_fallback(capsys):
    judge, fake = _judge(script=["garbage", _answer([0.2])])  # wrong count is malformed too
    assert judge.score_group([_traj("4"), _traj("5")])[0] == [1.0, 0.1]
    assert len(fake.calls) == 3
    judge, _ = _judge(script=["garbage", RuntimeError("HTTP 500"), "{}"])
    scores, metrics = judge.score_group([_traj("4"), _traj("5")])
    assert scores == [NEUTRAL_SCORE, NEUTRAL_SCORE]
    assert metrics["relative_judge.failed"] == 1.0
    assert judge.stats["failures"] == 1
    assert "zero judge advantage" in capsys.readouterr().out
    # identical rollouts have nothing to rank and cost no call.
    judge, fake = _judge()
    assert judge.score_group([_traj("4"), _traj("4")])[0] == [NEUTRAL_SCORE] * 2
    assert fake.calls == []


def test_disk_cache(tmp_path):
    group = [_traj("4"), _traj("5")]
    first, _ = _judge(cache_dir=str(tmp_path))
    assert first.score_group(group)[0] == [1.0, 0.1]
    second, fake = _judge(cache_dir=str(tmp_path))  # a resumed attempt
    scores, metrics = second.score_group(group)
    assert (scores, metrics["relative_judge.cache_hit"], fake.calls) == ([1.0, 0.1], 1.0, [])
    other_rubric, _ = _judge(cache_dir=str(tmp_path), rubric="other")
    assert other_rubric.score_group(group)[1]["relative_judge.cache_hit"] == 0.0
    # failures are never cached.
    failing, _ = _judge(cache_dir=str(tmp_path), script=["x"] * 3)
    assert failing.score_group([_traj("a"), _traj("b")])[1]["relative_judge.failed"] == 1.0
    retry, fake = _judge(cache_dir=str(tmp_path))
    assert retry.score_group([_traj("a"), _traj("b")])[1]["relative_judge.cache_hit"] == 0.0


def test_gate_judges_each_group_once_and_combines_with_score_response():
    judge, fake = _judge(group_size=3, score_weight=0.5)
    results = _run_group(judge, (1, 7), [("4", 1.0), ("5", 0.0), ("five", 1.0)])
    assert [r for r, _ in results] == pytest.approx([1.5, 0.1, 0.6])
    assert [m["relative_judge.score"] for _, m in results] == [1.0, 0.1, 0.1]
    assert len(fake.calls) == 1
    _run_group(judge, (2, 7), [("4", 0.0), ("5", 0.0), ("x", 0.0)])  # next step: new group
    assert len(fake.calls) == 2
    # a failed judge is equal across the group: only score_response separates the rollouts.
    judge, _ = _judge(script=[RuntimeError("down")] * 3, score_weight=1.0)
    assert [r for r, _ in _run_group(judge, (1, 0), [("4", 1.0), ("5", 0.0)])] == [1.5, 0.5]


def test_gate_judges_a_partial_group_after_the_wait_and_late_members_are_neutral(capsys):
    judge, _ = _judge(group_size=3)
    judge.wait_s = 0.2
    results = _run_group(judge, (1, 0), [("4", 0.0), ("5", 0.0)])
    assert [m["relative_judge.score"] for _, m in results] == [1.0, 0.1]
    assert judge.submit((1, 0), 2, _traj("4"), 0.0)[0] == NEUTRAL_SCORE
    out = capsys.readouterr().out
    assert "partial group" in out
    assert "arrived late" in out


def test_river_client_backs_off_on_rate_limits_with_jitter(monkeypatch):
    import httpx

    monkeypatch.setenv("RIVER_API_KEY", "secret")
    answer = {"choices": [{"message": {"content": _answer([1.0, 0.0])}}]}
    replies = [
        httpx.Response(429, json={"error": "account_rate"}, headers={"retry-after": "3"}),
        httpx.Response(429, json={"error": "rank_occupancy"}),
        httpx.Response(503),
        httpx.Response(200, json=answer),
    ]
    seen = []

    def handle(request):
        seen.append(request)
        return replies.pop(0)

    client = httpx.Client(transport=httpx.MockTransport(handle))
    sleeps: list[float] = []
    config = RelativeJudgeConfig()
    text = river_complete(
        [{"role": "user", "content": "x"}], config, client=client, sleep=sleeps.append
    )
    assert parse_judge_scores(text, 2) == [1.0, 0.0]
    assert len(sleeps) == 3
    assert sleeps[0] == 3.0
    assert all(0 <= s <= 60 for s in sleeps)
    assert str(seen[0].url) == "https://api.river.ai/v1/chat/completions"
    assert seen[0].headers["authorization"] == "Bearer secret"
    assert json.loads(seen[0].content)["model"] == "moonshotai/Kimi-K3.1-Pro"

    always = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(429)))
    with pytest.raises(httpx.HTTPStatusError):
        river_complete([], config, client=always, sleep=lambda _: None)
    bad_request = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(400)))
    with pytest.raises(httpx.HTTPStatusError):
        river_complete([], config, client=bad_request, sleep=sleeps.append)
    assert len(sleeps) == 3  # a 4xx other than 429 is not retried


def test_declarations_and_launch_validation(monkeypatch, capsys):
    assert RelativeJudgeConfig.from_declaration(True).rubric == DEFAULT_RUBRIC
    assert RelativeJudgeConfig.from_declaration("be strict").rubric == "be strict"
    config = RelativeJudgeConfig.from_declaration({"rubric": "r", "score_weight": 0.3})
    assert (config.score_weight, config.judge_weight) == (0.3, 1.0)
    for bad in ({"rubric": ""}, {"model": ""}, {"judge_weight": 0}, {"nope": 1}, 3):
        with pytest.raises(ValueError, match="relative_judge"):
            RelativeJudgeConfig.from_declaration(bad)
    adapter = SimpleNamespace(_env=SimpleNamespace(relative_judge={"rubric": "wrapped"}))
    assert relative_judge_config(adapter).rubric == "wrapped"
    assert RelativeJudgeConfig().model == "moonshotai/Kimi-K3.1-Pro"

    env = SimpleNamespace(relative_judge="rubric")
    options = {"per_turn_credit": False, "group_size": 8}
    assert resolve_run_judge(SimpleNamespace(), False, options) is None
    monkeypatch.delenv("RIVER_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="RIVER_API_KEY"):
        resolve_run_judge(env, False, options)
    monkeypatch.setenv("RIVER_API_KEY", "k")
    with pytest.raises(ValueError, match="per_turn"):
        resolve_run_judge(env, True, {**options, "per_turn_credit": True})
    with pytest.raises(ValueError, match="group_size"):
        resolve_run_judge(env, False, {**options, "group_size": 32})
    assert resolve_run_judge(env, False, {**options, "group_size": 16})
    assert "RULER recommends 4-8" in capsys.readouterr().out


def test_relative_judge_forces_synchronous_rollouts():
    from flash.engine.worker.train.rl.launch.rollout_mode import choose_rollout_mode

    train = SimpleNamespace(rollout_mode=None, stop_sequences=(), structured_outputs="")
    kwargs = {"multi_turn": False, "prompt_count": 640, "prompts_per_step": 16}
    mode = choose_rollout_mode(train, max_completion_tokens=512, relative_judge=True, **kwargs)
    assert mode == "sync"
    with pytest.raises(ValueError, match="relative judge"):
        choose_rollout_mode(
            SimpleNamespace(rollout_mode="april"),
            max_completion_tokens=512,
            relative_judge=True,
            **kwargs,
        )


def _post(url, path, payload):
    request = urllib.request.Request(
        url + path, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read())


def test_single_turn_bridge_judges_a_64x8_step_without_deadlock():
    """Judged requests hold their bridge thread until the group is judged, so this only finishes
    because ``bridge_threads`` covers the whole step (the default pool is 16 threads)."""
    from flash.engine.worker.train.rl.rollout.multi_turn import start_reward_server

    prompts_per_step, group_size = 64, 8
    judge, fake = _judge(group_size=group_size)
    recorded = []
    judged = single_turn_judged_scorer(
        judge,
        message_prompts=[list(PROMPT)] * prompts_per_step,
        graded_text=str,
        record=lambda *args: recorded.append(args),
    )
    inp = {"relative_judge": judge.config, "prompts_per_step": 64, "group_size": 8}
    server, url = start_reward_server(
        lambda *_: pytest.fail("scalar path must not run"),
        example_count=prompts_per_step,
        rollout_batch=prompts_per_step * group_size,
        score_batch=lambda requests: [(0.0, [{"success": 1.0}]) for _ in requests],
        identity_ledger=RolloutIdentityLedger(prompts_per_step, group_size),
        judged_score=judged,
        worker_threads=bridge_threads(inp),
    )
    identities = [
        {"optimizer_step": 1, "sample_index": i, "rollout_ordinal": o, "validate": False}
        for i in range(prompts_per_step)
        for o in range(group_size)
    ]

    def score(ident):
        answer = "4" if ident["rollout_ordinal"] % 2 else "5"
        payload = {"index": ident["sample_index"], "solution_str": answer, "identity": ident}
        return _post(url, "/score", payload)["score"]

    try:
        _post(url, "/identity/register", {"identities": identities})
        with ThreadPoolExecutor(max_workers=len(identities)) as pool:
            scores = list(pool.map(score, identities))
    finally:
        server.shutdown()
    assert scores == [0.1, 1.0] * (len(identities) // 2)
    assert len(fake.calls) == prompts_per_step
    assert len(recorded) == len(identities)
    assert recorded[0][3][0]["success"] == 1.0
    assert "relative_judge.score" in recorded[0][3][0]
    assert bridge_threads({"relative_judge": None}) is None


def test_child_reward_executor_is_dedicated_only_when_requested(monkeypatch):
    from flash.engine.worker.train.rl.child import multiturn

    monkeypatch.delenv("FLASH_VERL_REWARD_THREADS", raising=False)
    multiturn.reward_executor.cache_clear()
    assert multiturn.reward_executor() is None
    monkeypatch.setenv("FLASH_VERL_REWARD_THREADS", "600")
    multiturn.reward_executor.cache_clear()
    executor = multiturn.reward_executor()
    try:
        assert executor._max_workers == 600
        assert multiturn.reward_executor() is executor
    finally:
        executor.shutdown()
        multiturn.reward_executor.cache_clear()
