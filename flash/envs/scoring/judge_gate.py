"""Collect a GRPO group's rollouts as they finish, then judge them together.

Verl's reward bridge scores one completion per request. A relative judge needs the whole group, so
each request parks here until its last sibling arrives; the request that completes the group runs
ONE judge call for all of them and every member returns its own combined reward. In synchronous
GRPO every member of a group is generated in the same step, so the wait is bounded by the group's
slowest rollout -- which the step waits for anyway.

``wait_s`` is a safety valve, not pacing: a member still waiting after it judges the group with the
members that have arrived, and a member arriving after its group was judged gets the neutral judge
score. Neither stalls or fails the run.
"""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from flash.envs.scoring.relative_judge import (
    NEUTRAL_SCORE,
    JudgeOutcome,
    RelativeJudge,
    combine,
)

_CLOSED_KEYS_KEPT = 4096
_LOG_EVERY_GROUPS = 16


@dataclass(frozen=True)
class GateResult:
    """One rollout's combined reward and the judge facts behind it."""

    reward: float
    judge_score: float
    outcome: JudgeOutcome

    def metrics(self) -> dict[str, float]:
        """Per-completion diagnostics; averaged over a step they read as rates and means."""
        return {
            "relative_judge.score": float(self.judge_score),
            "relative_judge.failed": 1.0 if self.outcome.failed else 0.0,
            "relative_judge.cache_hit": 1.0 if self.outcome.cached else 0.0,
            "relative_judge.latency_s": float(self.outcome.latency_s),
        }


@dataclass
class _Group:
    members: dict[int, tuple[Sequence[Mapping[str, Any]], float]] = field(default_factory=dict)
    done: threading.Event = field(default_factory=threading.Event)
    closed: bool = False
    results: dict[int, GateResult] = field(default_factory=dict)


class GroupJudgeGate:
    def __init__(self, judge: RelativeJudge, *, group_size: int, wait_s: float | None = None):
        if int(group_size) < 1:
            raise ValueError("group size must be positive")
        self.judge = judge
        self.group_size = int(group_size)
        self.wait_s = float(judge.config.group_wait_s if wait_s is None else wait_s)
        self._lock = threading.Lock()
        self._groups: dict[Hashable, _Group] = {}
        self._closed: set[Hashable] = set()
        self._closed_order: deque[Hashable] = deque()
        self.late_members = 0
        self.partial_groups = 0

    def _late(self, base: float) -> GateResult:
        outcome = JudgeOutcome(scores=(NEUTRAL_SCORE,), skipped=True, error="late member")
        reward = combine(self.judge.config, base, NEUTRAL_SCORE)
        return GateResult(reward=reward, judge_score=NEUTRAL_SCORE, outcome=outcome)

    def submit(
        self,
        key: Hashable,
        ordinal: int,
        trajectory: Sequence[Mapping[str, Any]],
        base: float,
    ) -> GateResult:
        """Block until this rollout's group is judged; return this rollout's result."""
        ordinal = int(ordinal)
        with self._lock:
            group = None if key in self._closed else self._groups.setdefault(key, _Group())
            if group is not None and ordinal in group.members:
                raise ValueError(f"rollout {ordinal} of group {key!r} was already scored")
            # a group being judged (a partial one) or already judged takes no new members.
            late = group is None or group.closed
            if late:
                self.late_members += 1
            else:
                group.members[ordinal] = (trajectory, float(base))
                judge_now = len(group.members) >= self.group_size
                if judge_now:
                    group.closed = True
        if late:
            print(
                f"[relative-judge][warn] rollout {ordinal} of group {key!r} arrived after its "
                "group was judged; neutral judge score",
                flush=True,
            )
            return self._late(base)
        if judge_now:
            self._judge(key, group)
        else:
            self._await(key, group)
        return self._collect(key, group, ordinal)

    def _await(self, key: Hashable, group: _Group) -> None:
        if group.done.wait(self.wait_s):
            return
        with self._lock:
            judge_now = not group.closed
            if judge_now:
                group.closed = True
                self.partial_groups += 1
        if judge_now:
            print(
                f"[relative-judge][warn] group {key!r} still had {len(group.members)} of "
                f"{self.group_size} rollouts after {self.wait_s:.0f}s; judging the partial group",
                flush=True,
            )
            self._judge(key, group)
        else:
            # another member is judging right now; its call is bounded by the judge's timeouts.
            group.done.wait()

    def _judge(self, key: Hashable, group: _Group) -> None:
        ordinals = sorted(group.members)
        trajectories = [group.members[o][0] for o in ordinals]
        try:
            outcome = self.judge.score_group(trajectories)
            if len(outcome.scores) != len(ordinals):
                raise RuntimeError("judge returned the wrong number of scores")
        except Exception as exc:  # the judge never fails the run
            print(f"[relative-judge][warn] judging group {key!r} raised {exc!r}", flush=True)
            outcome = JudgeOutcome(
                scores=(NEUTRAL_SCORE,) * len(ordinals), failed=True, error=repr(exc)
            )
        for ordinal, score in zip(ordinals, outcome.scores, strict=True):
            base = group.members[ordinal][1]
            group.results[ordinal] = GateResult(
                reward=combine(self.judge.config, base, score),
                judge_score=float(score),
                outcome=outcome,
            )
        with self._lock:
            self._closed.add(key)
            self._closed_order.append(key)
            while len(self._closed_order) > _CLOSED_KEYS_KEPT:
                self._closed.discard(self._closed_order.popleft())
        group.done.set()
        stats = self.judge.stats.snapshot()
        if int(stats["groups"]) % _LOG_EVERY_GROUPS == 0 or outcome.failed:
            print(
                "[relative-judge] "
                + " ".join(f"{name}={value:.3g}" for name, value in stats.items())
                + f" late_members={self.late_members} partial_groups={self.partial_groups}",
                flush=True,
            )

    def _collect(self, key: Hashable, group: _Group, ordinal: int) -> GateResult:
        with self._lock:
            result = group.results.pop(ordinal)
            if not group.results and self._groups.get(key) is group:
                del self._groups[key]
        return result
