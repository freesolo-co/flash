"""Worker wiring for the relative (RULER-style) group judge reward.

Launch validates an environment's ``relative_judge`` declaration against the run; the reward bridge
then routes each scored rollout through a :class:`~flash.envs.scoring.judge_gate.GroupJudgeGate`
keyed by its rollout identity, so the N rollouts of one prompt in one optimizer step are judged in
one call. See :mod:`flash.envs.scoring.relative_judge` for the judge itself.
"""

from __future__ import annotations

import os
from collections.abc import Callable

from flash.envs.scoring.judge_gate import GroupJudgeGate
from flash.envs.scoring.relative_judge import (
    MAX_GROUP_SIZE,
    RECOMMENDED_MAX_GROUP_SIZE,
    RelativeJudge,
    RelativeJudgeConfig,
    relative_judge_config,
)

# bridge threads (parent HTTP pool and child reward executor) beyond one per in-flight rollout: a
# judged rollout HOLDS its thread until its group is judged, so both pools must fit every rollout
# of a step at once or the last members of a group queue behind their own waiting siblings.
_THREAD_SLACK = 16


def resolve_relative_judge(
    env, *, multi_turn: bool, per_turn_credit: bool, group_size: int
) -> RelativeJudgeConfig | None:
    """The run's judge config, or None. Raises on a declaration this run cannot honour."""
    config = relative_judge_config(env)
    if config is None:
        return None
    if per_turn_credit:
        raise ValueError(
            "relative_judge scores whole episodes; it cannot be combined with "
            'credit_assignment = "per_turn". Remove one of them.'
        )
    if int(group_size) > MAX_GROUP_SIZE:
        raise ValueError(
            f"relative_judge supports group_size <= {MAX_GROUP_SIZE}, got {group_size}"
        )
    if int(group_size) < 2:
        raise ValueError("relative_judge needs group_size >= 2 to rank anything")
    if int(group_size) > RECOMMENDED_MAX_GROUP_SIZE:
        print(
            f"[relative-judge][warn] group_size {group_size} > {RECOMMENDED_MAX_GROUP_SIZE}: one "
            "judge prompt holds every rollout of a group, so large groups cost more per call and "
            "judges rank long lists less reliably (RULER recommends 4-8)",
            flush=True,
        )
    if not (os.environ.get(config.api_key_env) or "").strip():
        raise RuntimeError(
            f"relative_judge needs {config.api_key_env} in the run's environment: add "
            f'secrets = ["{config.api_key_env}"] under [environment] and export it when '
            "submitting"
        )
    print(
        f"[relative-judge] enabled: model={config.resolved_model()} "
        f"judge_weight={config.judge_weight} score_weight={config.score_weight} "
        f"group_size={group_size} multi_turn={bool(multi_turn)}",
        flush=True,
    )
    return config


def resolve_run_judge(env, multi_turn: bool, options: dict) -> RelativeJudgeConfig | None:
    """``resolve_relative_judge`` from the resolved GRPO options."""
    return resolve_relative_judge(
        env,
        multi_turn=multi_turn,
        per_turn_credit=bool(options["per_turn_credit"]),
        group_size=int(options["group_size"]),
    )


def bridge_threads(inp) -> int | None:
    """Thread count both reward pools need when the judge holds rollouts, else None."""
    if inp.get("relative_judge") is None:
        return None
    return int(inp["prompts_per_step"]) * int(inp["group_size"]) + _THREAD_SLACK


def build_group_gate(inp, workdir: str | None) -> GroupJudgeGate | None:
    config = inp.get("relative_judge")
    if config is None:
        return None
    judge = RelativeJudge(
        config,
        # inside the run's workdir so a resumed attempt re-uses judgments it already paid for.
        cache_dir=os.path.join(workdir, "relative_judge_cache") if workdir else None,
        tools=inp.get("tools"),
    )
    return GroupJudgeGate(judge, group_size=int(inp["group_size"]))


def group_key(identity) -> tuple[int, int]:
    """One GRPO group: one prompt in one optimizer step."""
    return (int(identity.optimizer_step), int(identity.sample_index))


def single_turn_judged_scorer(
    gate: GroupJudgeGate,
    *,
    message_prompts: list,
    graded_text: Callable[[str], str],
    record: Callable,
):
    """``(index, solution_str, identity, (base, breakdowns)) -> reward`` for the reward bridge.

    ``record`` is the observability callback; it runs here, after the judge, so the logged reward
    is the one GRPO trains on and the judge diagnostics ride beside the env's own metrics.
    """

    def judged(index: int, solution_str: str, identity, row) -> float:
        if identity is None:
            raise RuntimeError("relative_judge needs rollout identities to form groups")
        base, breakdowns = row
        prompt = list(message_prompts[int(index)] or ())
        trajectory = [*prompt, {"role": "assistant", "content": graded_text(solution_str)}]
        result = gate.submit(group_key(identity), identity.rollout_ordinal, trajectory, base)
        extra = result.metrics()
        merged = [
            dict(breakdown, **extra) if isinstance(breakdown, dict) else breakdown
            for breakdown in breakdowns
        ] or [extra]
        record(message_prompts[int(index)], solution_str, result.reward, merged)
        return result.reward

    return judged


def multi_turn_judged_reward(
    gate: GroupJudgeGate | None, identity, prompt: list, transcript: list, episode: float
) -> float:
    """The episode reward after the group judge; unchanged when no judge is configured."""
    if gate is None:
        return episode
    if identity is None:
        raise RuntimeError("relative_judge needs rollout identities to form groups")
    result = gate.submit(
        group_key(identity), identity.rollout_ordinal, [*prompt, *transcript], episode
    )
    return result.reward
