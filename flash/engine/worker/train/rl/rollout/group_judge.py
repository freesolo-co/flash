"""Relative LLM-judge reward for GRPO groups, after OpenPipe ART's RULER.

One judge call sees all rollouts of a prompt and scores each 0-1. GRPO centres rewards within the
group, so only the judge's relative order matters. Each rollout's reward call waits here until its
group is complete; any judge failure gives the whole group the same neutral score.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import os
import random
import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

DEFAULT_RUBRIC = (
    "- A trajectory that achieves its goal should always get a significantly higher score than a "
    "trajectory that does not achieve its goal.\n"
    "- A trajectory that achieves its goal more efficiently (e.g., by avoiding unproductive "
    "detours) should get a higher score than a trajectory that achieves its goal less "
    "efficiently.\n"
    "- If one trajectory is only slightly better than another, the difference in scores should be "
    "small. If it is significantly better, the difference in scores should be large.\n"
    "- You may give some partial credit for a trajectory that makes progress towards its goal but "
    "does not complete it."
)
# equal for the whole group, so it adds zero advantage after GRPO's group centring.
NEUTRAL_SCORE = 0.5
MAX_GROUP_SIZE = 16
# River (OpenAI-compatible); the key is shared with other workloads, so stay modest and back off.
RIVER_BASE_URL = "https://api.river.ai/v1"
DEFAULT_MODEL = "moonshotai/Kimi-K3.1-Pro"
_MAX_ATTEMPTS = 3
_MAX_CONCURRENCY = 4
_HTTP_RETRIES = 6  # per attempt, on 429 / 5xx / transport errors
_BACKOFF_CAP_S = 60.0
_TIMEOUT_S = 180.0
_MAX_TOKENS = 8192
# a safety valve against a lost rollout: its siblings are judged without it after this long.
_GROUP_WAIT_S = 1800.0
_GROUPS_KEPT = 4096
_LOG_EVERY_GROUPS = 16
# a judged rollout holds its bridge thread until its group is judged, so both reward pools must
# fit a whole step at once or a group's last members queue behind their own waiting siblings.
_THREAD_SLACK = 16


@dataclass(frozen=True)
class RelativeJudgeConfig:
    """``reward = score_weight * score_response + judge_weight * judge_score``."""

    rubric: str = DEFAULT_RUBRIC
    model: str = DEFAULT_MODEL  # any chat model River serves
    judge_weight: float = 1.0
    score_weight: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.rubric, str) or not self.rubric.strip():
            raise ValueError("relative_judge rubric must be a non-empty string")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("relative_judge model must be a non-empty string")
        weights = (self.judge_weight, self.score_weight)
        if self.judge_weight == 0 or not all(
            isinstance(w, (int, float)) and not isinstance(w, bool) and 0 <= w < math.inf
            for w in weights
        ):
            raise ValueError("relative_judge weights must be finite numbers >= 0, judge_weight > 0")

    @classmethod
    def from_declaration(cls, value: Any) -> RelativeJudgeConfig | None:
        """``None``/``False``, ``True`` (default rubric), a rubric string, or a mapping."""
        if value is None or value is False:
            return None
        if value is True:
            return cls()
        if isinstance(value, str):
            return cls(rubric=value)
        if not isinstance(value, Mapping):
            raise ValueError("relative_judge must be True, a rubric string, or a mapping")
        try:
            return cls(**value)
        except TypeError as exc:
            raise ValueError(f"relative_judge: {exc}") from None


def relative_judge_config(env: object) -> RelativeJudgeConfig | None:
    """The declaration on the Flash adapter or the SDK environment it wraps."""
    for holder in (env, getattr(env, "_env", None)):
        declared = getattr(holder, "relative_judge", None)
        if declared is not None:
            return RelativeJudgeConfig.from_declaration(declared)
    return None


def serialize_message(message: Mapping[str, Any]) -> dict[str, Any]:
    """The JSON-safe fields a judge needs; images and audio become markers."""
    content = message.get("content")
    if isinstance(content, list):
        parts = []
        for part in content:
            kind = str(part.get("type") or "") if isinstance(part, Mapping) else ""
            if kind == "text":
                parts.append(str(part.get("text") or ""))
            elif "image" in kind or "audio" in kind:
                parts.append("[image]" if "image" in kind else "[audio]")
            else:
                parts.append(json.dumps(part, sort_keys=True, default=str))
        content = "\n".join(parts)
    elif content is not None and not isinstance(content, str):
        content = str(content)
    out = {"role": str(message.get("role") or ""), "content": content}
    for key in ("name", "tool_call_id"):
        if message.get(key):
            out[key] = str(message[key])
    if message.get("tool_calls"):
        out["tool_calls"] = json.loads(json.dumps(message["tool_calls"], default=str))
    return out


def build_judge_messages(
    trajectories: Sequence[Sequence[Mapping[str, Any]]], rubric: str, *, tools=None
) -> list[dict[str, str]]:
    """ART's layout: the shared leading messages once as context, then each tail by id."""
    serialized = [[serialize_message(m) for m in t] for t in trajectories]
    prefix = 0
    # stop one short of the shortest trajectory so every tail shows its own ending.
    while prefix < min(len(t) for t in serialized) - 1 and all(
        t[prefix] == serialized[0][prefix] for t in serialized
    ):
        prefix += 1
    blocks = []
    if prefix:
        context = json.dumps(serialized[0][:prefix], ensure_ascii=False)
        blocks.append(f"<context>\n{context}\n</context>")
    if tools:
        tools_json = json.dumps(list(tools), ensure_ascii=False, default=str)
        blocks.append(f"<available_tools>\n{tools_json}\n</available_tools>")
    blocks.append(
        "Trajectories:\n\n"
        + "\n".join(
            f'<trajectory id="{i}">\n{json.dumps(t[prefix:], ensure_ascii=False)}\n</trajectory>'
            for i, t in enumerate(serialized, start=1)
        )
    )
    count = len(serialized)
    system = (
        "All of the trajectories below were given the same goal. Your job is to consider each of "
        "them and give them a score between 0 and 1. Take into consideration your best judgement "
        "of the agent's goal.\n\n"
        f"Grading standards:\n{rubric.strip()}\n\n"
        f"Return a JSON object with exactly one entry in `scores` for each of the {count} "
        f"trajectories, using the ids shown (1 through {count}), no duplicates and no omissions:\n"
        '{"scores": [{"trajectory_id": "1", "explanation": "...", "score": 0.0}, ...]}\n'
        "Respond with the JSON object only."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": "\n\n".join(blocks)}]


def parse_judge_scores(text: str, count: int) -> list[float]:
    """Scores in trajectory order, clamped to 0-1; ValueError when the answer is unusable."""
    stripped = re.sub(r"^```[\w-]*\s*|\s*```$", "", str(text or "").strip())
    start, end = stripped.find("{"), stripped.rfind("}")
    payload = json.loads(stripped[start : end + 1] if 0 <= start < end else stripped)
    entries = payload.get("scores") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        raise ValueError("judge answer has no `scores` list")
    found: dict[int, float] = {}
    for entry in entries:
        try:
            index, score = int(str(entry["trajectory_id"]).strip()), entry["score"]
            value = float(score) if not isinstance(score, bool) else math.nan
        except (KeyError, TypeError) as exc:
            raise ValueError(f"judge `scores` entry is malformed: {exc!r}") from None
        if not 1 <= index <= count or index in found or not math.isfinite(value):
            raise ValueError(f"judge returned a bad or repeated entry for trajectory {index}")
        found[index] = min(1.0, max(0.0, value))
    if len(found) != count:
        raise ValueError(f"judge scored {len(found)} of {count} trajectories")
    return [found[i] for i in range(1, count + 1)]


@functools.cache
def _river_client():
    import httpx

    return httpx.Client(timeout=_TIMEOUT_S)


def river_complete(
    messages: list[dict[str, str]], config: RelativeJudgeConfig, *, client=None, sleep=time.sleep
) -> str:
    """One chat completion from River, retrying 429s, 5xx and transport errors with jitter."""
    import httpx

    client = client or _river_client()
    body = {
        "model": config.model,
        "messages": messages,
        "max_tokens": _MAX_TOKENS,
        "response_format": {"type": "json_object"},
    }
    headers = {"Authorization": f"Bearer {os.environ['RIVER_API_KEY'].strip()}"}
    for retry in range(_HTTP_RETRIES + 1):
        try:
            response = client.post(f"{RIVER_BASE_URL}/chat/completions", json=body, headers=headers)
        except httpx.TransportError as exc:
            if retry == _HTTP_RETRIES:
                raise
            reason, wait = type(exc).__name__, None
        else:
            if response.status_code != 429 and response.status_code < 500:
                response.raise_for_status()
                return response.json()["choices"][0]["message"]["content"] or ""
            if retry == _HTTP_RETRIES:
                response.raise_for_status()
            reason, wait = f"HTTP {response.status_code}", response.headers.get("retry-after")
        try:
            delay = min(_BACKOFF_CAP_S, float(wait)) if wait else None
        except ValueError:
            delay = None
        # full jitter, so judges sharing the key don't retry in lockstep.
        delay = delay or random.uniform(0, min(_BACKOFF_CAP_S, 2.0 * 2**retry))
        print(f"[relative-judge] River {reason}; retry in {delay:.1f}s", flush=True)
        sleep(delay)
    raise AssertionError("unreachable")


class _Group:
    def __init__(self) -> None:
        self.members: dict[int, tuple[Sequence[Mapping[str, Any]], float]] = {}
        self.results: dict[int, tuple[float, dict[str, float]]] = {}
        self.closed = False
        self.done = threading.Event()


class GroupJudge:
    """Gathers each group's rollouts, judges them in one cached call, and never raises."""

    def __init__(
        self,
        config: RelativeJudgeConfig,
        *,
        group_size: int,
        cache_dir: str | None = None,
        tools=None,
        complete: Callable[[list[dict[str, str]], RelativeJudgeConfig], str] = river_complete,
        wait_s: float = _GROUP_WAIT_S,
    ) -> None:
        self.config = config
        self.group_size = int(group_size)
        self.wait_s = wait_s
        self.stats = dict.fromkeys(("groups", "judged", "calls", "cache_hits", "failures"), 0)
        self.stats["latency_s"] = 0.0
        self._cache_dir = cache_dir
        self._tools = list(tools) if tools else None
        self._complete = complete
        self._slots = threading.BoundedSemaphore(_MAX_CONCURRENCY)
        self._lock = threading.Lock()
        self._groups: dict[Any, _Group] = {}
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)

    def _count(self, name: str, amount: float = 1) -> None:
        with self._lock:
            self.stats[name] += amount

    def score_group(self, trajectories: Sequence[Sequence[Mapping[str, Any]]]):
        """``(scores, metrics)`` in input order; a failed group scores neutral."""
        count = len(trajectories)
        self._count("groups")
        neutral = [NEUTRAL_SCORE] * count
        serialized = [[serialize_message(m) for m in t] for t in trajectories]
        if count < 2 or all(t == serialized[0] for t in serialized):
            return neutral, _metrics()  # nothing to rank: no paid call
        material = [self.config.model, self.config.rubric, self._tools, serialized]
        key = hashlib.sha256(json.dumps(material, sort_keys=True, default=str).encode()).hexdigest()
        path = os.path.join(self._cache_dir, f"{key}.json") if self._cache_dir else None
        cached = _read_cache(path) if path else None
        if cached is not None and len(cached) == count:
            self._count("cache_hits")
            return cached, _metrics(cache_hit=1.0)
        self._count("judged")
        messages = build_judge_messages(serialized, self.config.rubric, tools=self._tools)
        started, scores, error = time.monotonic(), None, ""
        with self._slots:
            for _ in range(_MAX_ATTEMPTS):
                self._count("calls")
                try:
                    scores = parse_judge_scores(self._complete(messages, self.config), count)
                    break
                except Exception as exc:  # River error after its retries, or bad JSON
                    error = f"{type(exc).__name__}: {exc}"
        latency = time.monotonic() - started
        self._count("latency_s", latency)
        if scores is None:
            self._count("failures")
            print(
                f"[relative-judge][warn] group of {count} not judged after {_MAX_ATTEMPTS} "
                f"attempts ({error}); neutral {NEUTRAL_SCORE} each, zero judge advantage",
                flush=True,
            )
            return neutral, _metrics(failed=1.0, latency_s=latency)
        if path:
            try:
                with open(f"{path}.{os.getpid()}.tmp", "w", encoding="utf-8") as handle:
                    json.dump({"scores": scores}, handle)
                os.replace(handle.name, path)
            except OSError as exc:
                print(f"[relative-judge][warn] cache write failed: {exc}", flush=True)
        return scores, _metrics(latency_s=latency)

    def submit(self, key, ordinal: int, trajectory, base: float) -> tuple[float, dict[str, float]]:
        """Block until this rollout's group is judged; return ``(reward, metrics)``."""
        with self._lock:
            group = self._groups.setdefault(key, _Group())
            late = group.closed
            if not late:
                group.members[ordinal] = (trajectory, float(base))
                group.closed = judge_now = len(group.members) >= self.group_size
        if late:
            print(f"[relative-judge][warn] rollout {ordinal} of {key} arrived late", flush=True)
            return self._combine(base, NEUTRAL_SCORE, _metrics())
        if not judge_now and not group.done.wait(self.wait_s):
            with self._lock:
                judge_now, group.closed = not group.closed, True
            if judge_now:
                print(
                    f"[relative-judge][warn] judging partial group {key}: "
                    f"{len(group.members)} of {self.group_size} after {self.wait_s:.0f}s",
                    flush=True,
                )
        if judge_now:
            self._judge(group)
        group.done.wait()
        return group.results[ordinal]

    def _judge(self, group: _Group) -> None:
        ordinals = sorted(group.members)
        try:
            scores, metrics = self.score_group([group.members[o][0] for o in ordinals])
        except Exception as exc:
            print(f"[relative-judge][warn] judging a group raised {exc!r}", flush=True)
            scores, metrics = [NEUTRAL_SCORE] * len(ordinals), _metrics(failed=1.0)
        for ordinal, score in zip(ordinals, scores, strict=True):
            group.results[ordinal] = self._combine(group.members[ordinal][1], score, metrics)
        group.members.clear()
        with self._lock:
            while len(self._groups) > _GROUPS_KEPT:
                oldest = next(iter(self._groups))
                if not self._groups[oldest].done.is_set():
                    break
                del self._groups[oldest]
            stats = dict(self.stats)
        group.done.set()
        if stats["groups"] % _LOG_EVERY_GROUPS == 0 or metrics["relative_judge.failed"]:
            judged = max(stats["judged"], 1)
            print(
                f"[relative-judge] groups={stats['groups']} calls={stats['calls']} "
                f"cache_hits={stats['cache_hits']} failure_rate={stats['failures'] / judged:.3g} "
                f"mean_latency_s={stats['latency_s'] / judged:.3g}",
                flush=True,
            )

    def _combine(self, base: float, score: float, metrics: dict[str, float]):
        reward = self.config.score_weight * float(base) + self.config.judge_weight * score
        return reward, {**metrics, "relative_judge.score": float(score)}


def _read_cache(path: str) -> list[float] | None:
    try:
        with open(path, encoding="utf-8") as handle:
            return [float(s) for s in json.load(handle)["scores"]]
    except (OSError, ValueError, TypeError, KeyError):
        return None


def _metrics(*, failed: float = 0.0, cache_hit: float = 0.0, latency_s: float = 0.0):
    return {
        "relative_judge.failed": failed,
        "relative_judge.cache_hit": cache_hit,
        "relative_judge.latency_s": latency_s,
    }


# --- worker wiring ------------------------------------------------------------------------------


def resolve_run_judge(env, multi_turn: bool, options: dict) -> RelativeJudgeConfig | None:
    """The run's judge config, or None; raises at launch on a run it cannot serve."""
    config = relative_judge_config(env)
    if config is None:
        return None
    group_size = int(options["group_size"])
    if options["per_turn_credit"]:
        raise ValueError(
            "relative_judge scores whole episodes; it cannot be combined with "
            'credit_assignment = "per_turn"'
        )
    if not 2 <= group_size <= MAX_GROUP_SIZE:
        raise ValueError(
            f"relative_judge needs 2 <= group_size <= {MAX_GROUP_SIZE}, got {group_size}"
        )
    if group_size > 8:
        print(f"[relative-judge][warn] group_size {group_size}: RULER recommends 4-8", flush=True)
    if not os.environ.get("RIVER_API_KEY", "").strip():
        raise RuntimeError(
            'relative_judge needs RIVER_API_KEY: add secrets = ["RIVER_API_KEY"] under '
            "[environment] and export it when submitting"
        )
    print(
        f"[relative-judge] enabled: model={config.model} judge_weight="
        f"{config.judge_weight} score_weight={config.score_weight} multi_turn={multi_turn}",
        flush=True,
    )
    return config


def bridge_threads(inp) -> int | None:
    """Threads both reward pools need when the judge holds rollouts, else None."""
    if inp.get("relative_judge") is None:
        return None
    return int(inp["prompts_per_step"]) * int(inp["group_size"]) + _THREAD_SLACK


def build_group_judge(inp, workdir: str | None) -> GroupJudge | None:
    if inp.get("relative_judge") is None:
        return None
    return GroupJudge(
        inp["relative_judge"],
        group_size=int(inp["group_size"]),
        # in the workdir so a resumed attempt reuses judgments it already paid for.
        cache_dir=os.path.join(workdir, "relative_judge_cache") if workdir else None,
        tools=inp.get("tools"),
    )


def group_key(identity) -> tuple[int, int]:
    return (identity.optimizer_step, identity.sample_index)


def single_turn_judged_scorer(judge: GroupJudge, *, message_prompts, graded_text, record):
    """``(index, solution_str, identity, (base, breakdowns)) -> reward`` for the reward bridge.

    Records after judging, so the logged reward is the trained one and the judge metrics ride
    beside the env's own.
    """

    def judged(index: int, solution_str: str, identity, row) -> float:
        base, breakdowns = row
        prompt = message_prompts[int(index)]
        answer = {"role": "assistant", "content": graded_text(solution_str)}
        reward, extra = judge.submit(
            group_key(identity), identity.rollout_ordinal, [*prompt, answer], base
        )
        merged = [{**b, **extra} if isinstance(b, dict) else b for b in breakdowns] or [extra]
        record(prompt, solution_str, reward, merged)
        return reward

    return judged
