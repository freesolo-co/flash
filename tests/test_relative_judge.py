"""Relative (RULER-style) LLM-judge reward for GRPO groups, with a fake judge."""

from __future__ import annotations

import json
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from flash.engine.worker.train.rl.rollout import group_judge
from flash.engine.worker.train.rl.rollout.identity import RolloutIdentityLedger
from flash.envs.scoring.judge_gate import GroupJudgeGate
from flash.envs.scoring.relative_judge import (
    DEFAULT_RUBRIC,
    NEUTRAL_SCORE,
    RelativeJudge,
    RelativeJudgeConfig,
    build_judge_messages,
    common_prefix_length,
    parse_judge_scores,
    relative_judge_config,
    serialize_message,
)

PROMPT = [
    {"role": "system", "content": "Be helpful."},
    {"role": "user", "content": "What is 2+2?"},
]


def _traj(answer: str) -> list[dict]:
    return [*PROMPT, {"role": "assistant", "content": answer}]


def _answer(scores: list[float]) -> str:
    return json.dumps(
        {
            "scores": [
                {"trajectory_id": str(i), "explanation": "x", "score": s}
                for i, s in enumerate(scores, start=1)
            ]
        }
    )


class FakeJudge:
    """Ranks trajectories by whether their last message contains "4"; scripted failures first."""

    def __init__(self, *, script: list | None = None):
        self.calls: list[list[dict]] = []
        self.script = list(script or [])
        self.lock = threading.Lock()

    def __call__(self, messages, config):
        with self.lock:
            self.calls.append(messages)
            if self.script:
                step = self.script.pop(0)
                if isinstance(step, Exception):
                    raise step
                return step
        user = messages[1]["content"]
        blocks = user.split('<trajectory id="')[1:]
        return _answer([1.0 if '"4"' in b or " 4" in b else 0.1 for b in blocks])


def _judge(tmp_path=None, **fake) -> tuple[RelativeJudge, FakeJudge]:
    fake_judge = FakeJudge(**fake)
    judge = RelativeJudge(
        RelativeJudgeConfig(model="fake/judge", max_attempts=3),
        cache_dir=str(tmp_path) if tmp_path else None,
        complete=fake_judge,
    )
    return judge, fake_judge


# --- parsing & prompt ---------------------------------------------------------------------------


def test_parse_scores_in_trajectory_order_and_clamped():
    text = (
        "```json\n"
        + json.dumps(
            {
                "scores": [
                    {"trajectory_id": "2", "explanation": "b", "score": 1.4},
                    {"trajectory_id": "1", "explanation": "a", "score": "0.25"},
                ]
            }
        )
        + "\n```"
    )
    assert parse_judge_scores(text, 2) == [0.25, 1.0]


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        json.dumps({"scores": []}),
        json.dumps({"result": []}),
        _answer([0.1]),  # omits trajectory 2
        _answer([0.1, 0.2, 0.3]),  # id 3 is out of range
        json.dumps({"scores": [{"trajectory_id": "1", "score": 0.1}] * 2}),  # duplicate
        json.dumps({"scores": [{"trajectory_id": "1", "score": None}, {"trajectory_id": "2"}]}),
        json.dumps(
            {"scores": [{"trajectory_id": "1", "score": "nan"}, {"trajectory_id": "2", "score": 1}]}
        ),
    ],
)
def test_parse_rejects_malformed_answers(text):
    with pytest.raises(ValueError, match=r"judge|trajectory|JSON|Expecting"):
        parse_judge_scores(text, 2)


def test_judge_prompt_dedupes_the_shared_prefix_and_tags_each_tail():
    messages = build_judge_messages([_traj("4"), _traj("5")], "be strict")
    system, user = messages[0]["content"], messages[1]["content"]
    assert "be strict" in system
    assert "exactly one entry" in system
    assert user.count("What is 2+2?") == 1  # the prompt is serialized once, in <context>
    assert user.index("<context>") < user.index('<trajectory id="1">')
    assert '<trajectory id="2">' in user
    assert '"content": "5"' in user


def test_identical_prompts_never_swallow_a_trajectory_tail():
    # two identical trajectories share every message; each block must still show its ending.
    messages = build_judge_messages([_traj("4"), _traj("4"), _traj("3")], DEFAULT_RUBRIC)
    user = messages[1]["content"]
    assert user.count('"content": "4"') == 2


def test_multi_turn_serialization_keeps_tools_and_replaces_images():
    message = {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "looking"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        ],
        "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
        ],
    }
    assert serialize_message(message) == {
        "role": "assistant",
        "content": "looking\n[image]",
        "tool_calls": message["tool_calls"],
    }
    tool_reply = {"role": "tool", "tool_call_id": "c1", "name": "f", "content": "ok"}
    episode_a = [*PROMPT, message, tool_reply, {"role": "assistant", "content": "4"}]
    episode_b = [*PROMPT, {"role": "assistant", "content": "5"}]
    assert common_prefix_length([episode_a, episode_b]) == 2
    user = build_judge_messages([episode_a, episode_b], DEFAULT_RUBRIC)[1]["content"]
    assert "base64" not in user
    assert "[image]" in user
    assert '"tool_call_id": "c1"' in user


# --- the judge ----------------------------------------------------------------------------------


def test_judge_ranks_a_group_in_one_call():
    judge, fake = _judge()
    outcome = judge.score_group([_traj("4"), _traj("5"), _traj("it is 4")])
    assert outcome.scores == (1.0, 0.1, 1.0)
    assert len(fake.calls) == 1
    assert not outcome.failed


def test_malformed_answer_is_retried_then_succeeds():
    judge, fake = _judge(script=["garbage", _answer([0.2])])  # wrong count is malformed too
    outcome = judge.score_group([_traj("4"), _traj("5")])
    assert outcome.scores == (1.0, 0.1)
    assert len(fake.calls) == 3
    assert judge.stats.snapshot()["malformed"] == 2


def test_persistent_failure_falls_back_to_neutral_equal_scores(capsys):
    judge, _fake = _judge(script=["garbage", RuntimeError("HTTP 500"), "{}"])
    outcome = judge.score_group([_traj("4"), _traj("5")])
    assert outcome.failed
    assert outcome.scores == (NEUTRAL_SCORE, NEUTRAL_SCORE)
    stats = judge.stats.snapshot()
    assert stats["failures"] == 1
    assert stats["failure_rate"] == 1.0
    assert "zero judge advantage" in capsys.readouterr().out


def test_disk_cache_hits_skip_the_judge(tmp_path):
    group = [_traj("4"), _traj("5")]
    first, _fake_first = _judge(tmp_path)
    assert first.score_group(group).scores == (1.0, 0.1)
    second, fake_second = _judge(tmp_path)  # a resumed attempt with the same cache dir
    outcome = second.score_group(group)
    assert outcome.cached
    assert outcome.scores == (1.0, 0.1)
    assert fake_second.calls == []
    assert second.stats.snapshot()["cache_hits"] == 1
    # the key covers the rubric: a different rubric is a different judgment.
    third = RelativeJudge(
        RelativeJudgeConfig(model="fake/judge", rubric="other"),
        cache_dir=str(tmp_path),
        complete=fake_second,
    )
    assert not third.score_group(group).cached
    # failures are never cached.
    failing, _ = _judge(tmp_path, script=["x", "x", "x"])
    assert failing.score_group([_traj("a"), _traj("b")]).failed
    retry, fake_retry = _judge(tmp_path)
    assert not retry.score_group([_traj("a"), _traj("b")]).cached
    assert fake_retry.calls


def test_identical_rollouts_cost_no_call():
    judge, fake = _judge()
    outcome = judge.score_group([_traj("4"), _traj("4")])
    assert outcome.skipped
    assert outcome.scores == (NEUTRAL_SCORE, NEUTRAL_SCORE)
    assert fake.calls == []


# --- the gate -----------------------------------------------------------------------------------


def _run_group(gate, key, answers_and_bases):
    with ThreadPoolExecutor(max_workers=len(answers_and_bases)) as pool:
        futures = [
            pool.submit(gate.submit, key, ordinal, _traj(answer), base)
            for ordinal, (answer, base) in enumerate(answers_and_bases)
        ]
        return [future.result(timeout=10) for future in futures]


def test_gate_judges_each_group_once_and_combines_with_score_response():
    fake = FakeJudge()
    config = RelativeJudgeConfig(model="fake/judge", judge_weight=1.0, score_weight=0.5)
    gate = GroupJudgeGate(RelativeJudge(config, complete=fake), group_size=3)
    results = _run_group(gate, (1, 7), [("4", 1.0), ("5", 0.0), ("five", 1.0)])
    assert [r.reward for r in results] == pytest.approx([1.5, 0.1, 0.6])
    assert [r.judge_score for r in results] == [1.0, 0.1, 0.1]
    assert len(fake.calls) == 1
    assert results[0].metrics()["relative_judge.score"] == 1.0
    # a second step's group of the same prompt is a new group.
    _run_group(gate, (2, 7), [("4", 0.0), ("5", 0.0), ("x", 0.0)])
    assert len(fake.calls) == 2
    assert gate._groups == {}


def test_gate_failure_gives_zero_judge_advantage():
    fake = FakeJudge(script=[RuntimeError("down")] * 3)
    config = RelativeJudgeConfig(model="fake/judge", score_weight=1.0)
    gate = GroupJudgeGate(RelativeJudge(config, complete=fake), group_size=2)
    results = _run_group(gate, (1, 0), [("4", 1.0), ("5", 0.0)])
    # the judge term is equal across the group, so only score_response separates the rollouts.
    assert [r.reward for r in results] == pytest.approx([1.5, 0.5])
    assert all(r.outcome.failed for r in results)


def test_gate_judges_a_partial_group_after_the_wait_and_late_members_are_neutral(capsys):
    fake = FakeJudge()
    gate = GroupJudgeGate(
        RelativeJudge(RelativeJudgeConfig(model="fake/judge"), complete=fake),
        group_size=3,
        wait_s=0.2,
    )
    results = _run_group(gate, (1, 0), [("4", 0.0), ("5", 0.0)])
    assert [r.judge_score for r in results] == [1.0, 0.1]
    assert gate.partial_groups == 1
    late = gate.submit((1, 0), 2, _traj("4"), 0.0)
    assert late.judge_score == NEUTRAL_SCORE
    assert gate.late_members == 1
    assert "partial group" in capsys.readouterr().out


def test_gate_rejects_a_duplicate_member():
    gate = GroupJudgeGate(
        RelativeJudge(RelativeJudgeConfig(model="fake/judge"), complete=FakeJudge()),
        group_size=2,
        wait_s=5,
    )
    worker = threading.Thread(target=gate.submit, args=((1, 0), 0, _traj("4"), 0.0))
    worker.start()
    try:
        for _ in range(100):
            if gate._groups:
                break
            threading.Event().wait(0.01)
        with pytest.raises(ValueError, match="already scored"):
            gate.submit((1, 0), 0, _traj("4"), 0.0)
    finally:
        gate.submit((1, 0), 1, _traj("5"), 0.0)
        worker.join(5)


# --- declaration & launch validation ------------------------------------------------------------


def test_declarations():
    assert RelativeJudgeConfig.from_declaration(None) is None
    assert RelativeJudgeConfig.from_declaration(True).rubric == DEFAULT_RUBRIC
    assert RelativeJudgeConfig.from_declaration("be strict").rubric == "be strict"
    config = RelativeJudgeConfig.from_declaration({"rubric": "r", "score_weight": 0.3})
    assert config.score_weight == 0.3
    assert config.judge_weight == 1.0
    for bad in ({"rubric": ""}, {"judge_weight": 0}, {"nope": 1}, {"max_attempts": 0}, 3):
        with pytest.raises(ValueError, match="relative_judge"):
            RelativeJudgeConfig.from_declaration(bad)
    # read from the wrapped SDK environment, as a zero-argument method too.
    sdk = SimpleNamespace(relative_judge=lambda: {"rubric": "wrapped"})
    adapter = SimpleNamespace(_env=sdk)
    assert relative_judge_config(adapter).rubric == "wrapped"
    assert relative_judge_config(SimpleNamespace(_env=SimpleNamespace())) is None


def test_default_model_comes_from_the_freesolo_sdk(monkeypatch):
    monkeypatch.delenv("FREESOLO_JUDGE_MODEL", raising=False)
    assert RelativeJudgeConfig().resolved_model() == "openai/gpt-oss-120b"
    monkeypatch.setenv("FREESOLO_JUDGE_MODEL", "qwen/qwen3-32b")
    assert RelativeJudgeConfig().resolved_model() == "qwen/qwen3-32b"
    assert RelativeJudgeConfig(model="x/y").resolved_model() == "x/y"


def test_launch_validation(monkeypatch, capsys):
    env = SimpleNamespace(relative_judge="rubric")
    assert (
        group_judge.resolve_relative_judge(
            SimpleNamespace(), multi_turn=False, per_turn_credit=False, group_size=8
        )
        is None
    )
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        group_judge.resolve_relative_judge(
            env, multi_turn=False, per_turn_credit=False, group_size=8
        )
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    with pytest.raises(ValueError, match="per_turn"):
        group_judge.resolve_relative_judge(env, multi_turn=True, per_turn_credit=True, group_size=8)
    with pytest.raises(ValueError, match="<= 16"):
        group_judge.resolve_relative_judge(
            env, multi_turn=False, per_turn_credit=False, group_size=32
        )
    assert group_judge.resolve_relative_judge(
        env, multi_turn=False, per_turn_credit=False, group_size=16
    )
    assert "RULER recommends 4-8" in capsys.readouterr().out


def test_relative_judge_forces_synchronous_rollouts():
    from flash.engine.worker.train.rl.launch.rollout_mode import choose_rollout_mode

    train = SimpleNamespace(rollout_mode=None, stop_sequences=(), structured_outputs="")
    kwargs = {"multi_turn": False, "prompt_count": 640, "prompts_per_step": 16}
    assert choose_rollout_mode(train, max_completion_tokens=512, relative_judge=True, **kwargs) == (
        "sync"
    )
    with pytest.raises(ValueError, match="relative judge"):
        choose_rollout_mode(
            SimpleNamespace(rollout_mode="april"),
            max_completion_tokens=512,
            relative_judge=True,
            **kwargs,
        )


def test_bridge_threads_cover_a_whole_step():
    assert group_judge.bridge_threads({"relative_judge": None}) is None
    inp = {"relative_judge": RelativeJudgeConfig(), "prompts_per_step": 64, "group_size": 8}
    assert group_judge.bridge_threads(inp) >= 512


# --- through the real reward bridge --------------------------------------------------------------


def _post(url, path, payload):
    request = urllib.request.Request(
        url + path, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read())


def test_single_turn_bridge_holds_more_rollouts_than_its_default_pool(monkeypatch):
    """64 rollouts in 8 groups through the HTTP bridge: every group judged once, no deadlock.

    The default bridge pool is 16 threads; judged requests hold theirs until the group is judged, so
    this only completes because ``worker_threads`` covers the whole step.
    """
    from flash.engine.worker.train.rl.rollout.multi_turn import start_reward_server

    prompts_per_step, group_size = 8, 8
    fake = FakeJudge()
    gate = GroupJudgeGate(
        RelativeJudge(RelativeJudgeConfig(model="fake/judge"), complete=fake),
        group_size=group_size,
    )
    recorded = []
    judged = group_judge.single_turn_judged_scorer(
        gate,
        message_prompts=[list(PROMPT)] * prompts_per_step,
        graded_text=lambda text: str(text),
        record=lambda *args: recorded.append(args),
    )
    ledger = RolloutIdentityLedger(prompts_per_step, group_size)
    server, url = start_reward_server(
        lambda *_: pytest.fail("scalar path must not run"),
        example_count=prompts_per_step,
        rollout_batch=prompts_per_step * group_size,
        score_batch=lambda requests: [(0.0, [{"success": 1.0}]) for _ in requests],
        identity_ledger=ledger,
        judged_score=judged,
        worker_threads=prompts_per_step * group_size + 16,
    )
    try:
        identities = [
            {"optimizer_step": 1, "sample_index": i, "rollout_ordinal": o, "validate": False}
            for i in range(prompts_per_step)
            for o in range(group_size)
        ]
        _post(url, "/identity/register", {"identities": identities})
        with ThreadPoolExecutor(max_workers=len(identities)) as pool:
            scores = list(
                pool.map(
                    lambda ident: _post(
                        url,
                        "/score",
                        {
                            "index": ident["sample_index"],
                            "solution_str": "4" if ident["rollout_ordinal"] % 2 else "5",
                            "identity": ident,
                        },
                    )["score"],
                    identities,
                )
            )
    finally:
        server.shutdown()
    assert scores == [0.1, 1.0] * (len(identities) // 2)
    assert len(fake.calls) == prompts_per_step
    assert len(recorded) == len(identities)
    breakdown = recorded[0][3][0]
    assert breakdown["success"] == 1.0
    assert "relative_judge.score" in breakdown


def test_child_reward_executor_is_dedicated_only_when_requested(monkeypatch):
    from flash.engine.worker.train.rl.child import multiturn

    monkeypatch.setattr(multiturn, "_REWARD_EXECUTOR", None)
    monkeypatch.delenv("FLASH_VERL_REWARD_THREADS", raising=False)
    assert multiturn.reward_executor() is None
    monkeypatch.setenv("FLASH_VERL_REWARD_THREADS", "600")
    executor = multiturn.reward_executor()
    try:
        assert executor._max_workers == 600
        assert multiturn.reward_executor() is executor
    finally:
        executor.shutdown()
        monkeypatch.setattr(multiturn, "_REWARD_EXECUTOR", None)


def test_multi_turn_episode_is_judged_as_a_whole_transcript():
    from flash.engine.worker.train.rl.rollout.identity import RolloutIdentity

    fake = FakeJudge()
    gate = GroupJudgeGate(
        RelativeJudge(RelativeJudgeConfig(model="fake/judge"), complete=fake), group_size=2
    )
    tool_turn = [
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c", "type": "function"}]},
        {"role": "tool", "tool_call_id": "c", "content": "2+2=4"},
    ]
    episodes = [
        [*tool_turn, {"role": "assistant", "content": "4"}],
        [*tool_turn, {"role": "assistant", "content": "5"}],
    ]
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(
                group_judge.multi_turn_judged_reward,
                gate,
                RolloutIdentity(3, 9, ordinal, False),
                list(PROMPT),
                episode,
                0.0,
            )
            for ordinal, episode in enumerate(episodes)
        ]
        rewards = [future.result(timeout=10) for future in futures]
    assert rewards == [1.0, 0.1]
    user = fake.calls[0][1]["content"]
    # the shared prompt AND the identical tool turn are context; each tail is the final answer.
    assert user.count("2+2=4") == 1
    assert group_judge.multi_turn_judged_reward(None, None, [], [], 0.7) == 0.7
