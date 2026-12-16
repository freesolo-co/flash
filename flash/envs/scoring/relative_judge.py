"""Relative LLM-judge reward for GRPO groups (RULER-style).

OpenPipe ART's RULER (https://art.openpipe.ai/fundamentals/ruler) scores all N trajectories of one
GRPO group in ONE judge call, against a rubric, and returns a 0-1 score per trajectory. GRPO centres
each reward on its group's mean, so only the relative order and spacing the judge assigns inside a
group matters: a judge does not need a calibrated absolute scale, which is why a cheap model works.

This module is the provider-free core: the environment's declaration, the judge prompt (the shared
prompt prefix is serialized once, each trajectory's tail in its own tag), parsing and validating the
judge's JSON, the on-disk cache, and retries with a neutral fallback. Collecting a group's members
as they finish lives in :mod:`flash.envs.scoring.judge_gate`.

The judge call itself reuses the Freesolo SDK's judge client (``freesolo.utils.judge``), the same
OpenRouter-compatible client environment scorers already use, so the provider, default model
(``openai/gpt-oss-120b``, override with ``FREESOLO_JUDGE_MODEL`` or ``model``) and API key
(``OPENROUTER_API_KEY``, declared in ``[environment].secrets``) are the ones environments already
configure.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

# ART's default rubric, restated. It ranks goal completion first, then efficiency, and asks for
# score gaps proportional to quality gaps -- the property a group-normalized reward relies on.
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

# the judge component every member of a group receives when the group cannot be judged. it is the
# same for the whole group, so after GRPO's group centring it contributes zero advantage.
NEUTRAL_SCORE = 0.5
MAX_GROUP_SIZE = 16
RECOMMENDED_MAX_GROUP_SIZE = 8
DEFAULT_API_KEY_ENV = "OPENROUTER_API_KEY"

_ALLOWED_KEYS = frozenset(
    {
        "rubric",
        "model",
        "judge_weight",
        "score_weight",
        "base_url",
        "api_key_env",
        "timeout_s",
        "max_attempts",
        "max_tokens",
        "temperature",
        "max_concurrency",
        "group_wait_s",
        "extra_body",
    }
)


@dataclass(frozen=True)
class RelativeJudgeConfig:
    """An environment's ``relative_judge`` declaration, validated.

    ``reward = score_weight * score_response + judge_weight * judge_score``. The defaults replace
    ``score_response`` outright, as RULER does; ``score_response`` still runs for every rollout so
    its ``RewardMetric`` values (``success``...) keep logging.
    """

    rubric: str = DEFAULT_RUBRIC
    # None defers to the Freesolo SDK: FREESOLO_JUDGE_MODEL, else openai/gpt-oss-120b.
    model: str | None = None
    judge_weight: float = 1.0
    score_weight: float = 0.0
    base_url: str | None = None
    api_key_env: str = DEFAULT_API_KEY_ENV
    timeout_s: float = 120.0
    # judge calls per group before the neutral fallback. transport retries (429/5xx/timeouts) are
    # the SDK client's own and happen inside each attempt; these re-ask on a malformed answer.
    max_attempts: int = 3
    max_tokens: int = 8192
    temperature: float | None = None
    # judge calls in flight at once across the whole run.
    max_concurrency: int = 8
    # how long a finished rollout waits for its group's last member before the group is judged
    # with the members it has. a safety valve against a wedged rollout, not a pacing knob.
    group_wait_s: float = 1800.0
    extra_body: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.rubric, str) or not self.rubric.strip():
            raise ValueError("relative_judge rubric must be a non-empty string")
        for name in ("judge_weight", "score_weight"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"relative_judge {name} must be a number")
            if not math.isfinite(float(value)) or float(value) < 0:
                raise ValueError(f"relative_judge {name} must be finite and >= 0")
        if float(self.judge_weight) <= 0:
            raise ValueError("relative_judge judge_weight must be > 0 (remove the judge instead)")
        for name in ("timeout_s", "group_wait_s"):
            if not float(getattr(self, name)) > 0:
                raise ValueError(f"relative_judge {name} must be > 0")
        for name in ("max_attempts", "max_tokens", "max_concurrency"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"relative_judge {name} must be a positive integer")
        if self.model is not None and (not isinstance(self.model, str) or not self.model.strip()):
            raise ValueError("relative_judge model must be a non-empty string")
        if not isinstance(self.api_key_env, str) or not self.api_key_env.strip():
            raise ValueError("relative_judge api_key_env must name an environment variable")
        if self.extra_body is not None and not isinstance(self.extra_body, Mapping):
            raise ValueError("relative_judge extra_body must be a table")

    @classmethod
    def from_declaration(cls, value: Any) -> RelativeJudgeConfig | None:
        """Parse ``relative_judge``: None, True (default rubric), a rubric string, or a mapping."""
        if value is None or value is False:
            return None
        if value is True:
            return cls()
        if isinstance(value, str):
            return cls(rubric=value)
        if not isinstance(value, Mapping):
            raise ValueError(
                "relative_judge must be a rubric string or a mapping of judge settings, "
                f"not {type(value).__name__}"
            )
        unknown = sorted(set(value) - _ALLOWED_KEYS)
        if unknown:
            raise ValueError(
                f"relative_judge has unknown key(s) {unknown}; allowed: {sorted(_ALLOWED_KEYS)}"
            )
        return cls(**dict(value))

    def resolved_model(self) -> str:
        if self.model:
            return self.model.strip()
        try:
            from freesolo.utils.judge import resolve_judge_model
        except ImportError:  # pragma: no cover - the worker always installs freesolo
            return "openai/gpt-oss-120b"
        return resolve_judge_model(None)


def relative_judge_config(env: object) -> RelativeJudgeConfig | None:
    """The environment's validated ``relative_judge`` declaration, or None when it has none.

    Read from the Flash adapter, then from the SDK environment it wraps. A zero-argument method is
    called, so a declaration can be computed from the environment's own parameters.
    """
    for holder in (env, getattr(env, "_env", None)):
        if holder is None:
            continue
        declared = getattr(holder, "relative_judge", None)
        if callable(declared):
            declared = declared()
        if declared is not None:
            return RelativeJudgeConfig.from_declaration(declared)
    return None


# --- prompt -------------------------------------------------------------------------------------


def _content_text(content: Any) -> Any:
    """Content as JSON the judge can read: text kept, images replaced by a marker."""
    if content is None or isinstance(content, str):
        return content
    if isinstance(content, Sequence) and not isinstance(content, (bytes, bytearray)):
        parts = []
        for part in content:
            if isinstance(part, Mapping):
                kind = str(part.get("type") or "")
                if kind == "text":
                    parts.append(str(part.get("text") or ""))
                elif "image" in kind:
                    parts.append("[image]")
                elif "audio" in kind:
                    parts.append("[audio]")
                else:
                    parts.append(json.dumps(part, sort_keys=True, default=str))
            else:
                parts.append(str(part))
        return "\n".join(parts)
    return str(content)


def serialize_message(message: Mapping[str, Any]) -> dict[str, Any]:
    """One chat message reduced to the JSON-safe fields a judge needs."""
    out: dict[str, Any] = {
        "role": str(message.get("role") or ""),
        "content": _content_text(message.get("content")),
    }
    for key in ("name", "tool_call_id"):
        if message.get(key):
            out[key] = str(message[key])
    calls = message.get("tool_calls")
    if calls:
        out["tool_calls"] = json.loads(json.dumps(calls, default=str))
    return out


def serialize_trajectory(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [serialize_message(message) for message in messages]


def common_prefix_length(trajectories: Sequence[Sequence[Mapping[str, Any]]]) -> int:
    """Leading messages every trajectory shares exactly (the group's prompt, usually)."""
    if not trajectories:
        return 0
    first = trajectories[0]
    length = 0
    for index, message in enumerate(first):
        if all(len(other) > index and other[index] == message for other in trajectories[1:]):
            length += 1
        else:
            break
    return length


def build_judge_messages(
    trajectories: Sequence[Sequence[Mapping[str, Any]]],
    rubric: str,
    *,
    tools: Sequence[Mapping[str, Any]] | None = None,
) -> list[dict[str, str]]:
    """The judge conversation for one group, ART's structure: context once, then each tail."""
    serialized = [serialize_trajectory(t) for t in trajectories]
    prefix = common_prefix_length(serialized)
    # never let the shared prefix swallow a whole trajectory: each one must show its own ending.
    prefix = min(prefix, min(len(t) for t in serialized) - 1) if serialized else 0
    prefix = max(prefix, 0)
    blocks = []
    if prefix:
        blocks.append(
            "<context>\n" + json.dumps(serialized[0][:prefix], ensure_ascii=False) + "\n</context>"
        )
    if tools:
        blocks.append(
            "<available_tools>\n"
            + json.dumps(list(tools), ensure_ascii=False, default=str)
            + "\n</available_tools>"
        )
    body = "\n".join(
        f'<trajectory id="{index}">\n'
        + json.dumps(trajectory[prefix:], ensure_ascii=False)
        + "\n</trajectory>"
        for index, trajectory in enumerate(serialized, start=1)
    )
    blocks.append("Trajectories:\n\n" + body)
    count = len(serialized)
    system = (
        "All of the trajectories below were given the same goal. Your job is to consider each of "
        "them and give them a score between 0 and 1. Take into consideration your best judgement "
        "of the agent's goal.\n\n"
        f"Grading standards:\n{rubric.strip()}\n\n"
        f"Return a JSON object with exactly one entry in `scores` for each of the {count} "
        "trajectories, using the ids shown (1 through "
        f"{count}), no duplicates and no omissions:\n"
        '{"scores": [{"trajectory_id": "1", "explanation": "...", "score": 0.0}, ...]}\n'
        "Respond with the JSON object only."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": "\n\n".join(blocks)}]


# --- parsing ------------------------------------------------------------------------------------

_FENCE = re.compile(r"^```[a-zA-Z0-9_-]*\s*|\s*```$")


def _json_object(text: str) -> Any:
    stripped = _FENCE.sub("", str(text or "").strip()).strip()
    try:
        return json.loads(stripped)
    except ValueError:
        start, end = stripped.find("{"), stripped.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("judge answer contains no JSON object") from None
        return json.loads(stripped[start : end + 1])


def parse_judge_scores(text: str, count: int) -> list[float]:
    """Scores in trajectory order from a judge answer; ValueError when it is unusable."""
    payload = _json_object(text)
    entries = payload.get("scores") if isinstance(payload, Mapping) else None
    if not isinstance(entries, list):
        raise ValueError("judge answer has no `scores` list")
    found: dict[int, float] = {}
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise ValueError("judge `scores` entry is not an object")
        raw_id = str(entry.get("trajectory_id", "")).strip()
        try:
            index = int(raw_id)
        except ValueError:
            raise ValueError(f"judge returned an unknown trajectory id {raw_id!r}") from None
        if not 1 <= index <= count:
            raise ValueError(f"judge returned trajectory id {index} outside 1..{count}")
        if index in found:
            raise ValueError(f"judge returned trajectory id {index} twice")
        score = entry.get("score")
        if isinstance(score, bool) or not isinstance(score, (int, float, str)):
            raise ValueError(f"judge score for trajectory {index} is not a number")
        value = float(score)
        if not math.isfinite(value):
            raise ValueError(f"judge score for trajectory {index} is not finite")
        found[index] = min(1.0, max(0.0, value))
    missing = sorted(set(range(1, count + 1)) - set(found))
    if missing:
        raise ValueError(f"judge omitted trajectory id(s) {missing}")
    return [found[index] for index in range(1, count + 1)]


# --- the judge ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class JudgeOutcome:
    """One group's judge scores and how they were obtained."""

    scores: tuple[float, ...]
    latency_s: float = 0.0
    cached: bool = False
    failed: bool = False
    skipped: bool = False
    error: str = ""


@dataclass
class JudgeStats:
    groups: int = 0
    calls: int = 0
    cache_hits: int = 0
    failures: int = 0
    malformed: int = 0
    skipped_identical: int = 0
    latency_total_s: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def snapshot(self) -> dict[str, float]:
        with self._lock:
            judged = self.groups - self.cache_hits - self.skipped_identical
            return {
                "groups": float(self.groups),
                "calls": float(self.calls),
                "cache_hits": float(self.cache_hits),
                "failures": float(self.failures),
                "malformed": float(self.malformed),
                "skipped_identical": float(self.skipped_identical),
                "failure_rate": (self.failures / judged) if judged > 0 else 0.0,
                "mean_latency_s": (self.latency_total_s / judged) if judged > 0 else 0.0,
            }


CompleteFn = Callable[[list[dict[str, str]], RelativeJudgeConfig], str]


def sdk_complete(messages: list[dict[str, str]], config: RelativeJudgeConfig) -> str:
    """One judge call through the Freesolo SDK's judge client."""
    from freesolo.utils.judge import JUDGE_BASE_URL, generate_judge_text

    kwargs: dict[str, Any] = {}
    if config.temperature is not None:
        kwargs["temperature"] = float(config.temperature)
    if config.extra_body:
        kwargs["extra_body"] = dict(config.extra_body)
    return generate_judge_text(
        messages=messages,
        max_tokens=int(config.max_tokens),
        api_key=os.environ.get(config.api_key_env) or None,
        base_url=config.base_url or JUDGE_BASE_URL,
        timeout_seconds=float(config.timeout_s),
        response_format={"type": "json_object"},
        model=config.resolved_model(),
        **kwargs,
    )


class RelativeJudge:
    """Score whole groups with one judge call each: cached, bounded, and never raising."""

    def __init__(
        self,
        config: RelativeJudgeConfig,
        *,
        cache_dir: str | None = None,
        complete: CompleteFn | None = None,
        tools: Sequence[Mapping[str, Any]] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config
        self.stats = JudgeStats()
        self._complete = complete or sdk_complete
        self._cache_dir = cache_dir
        self._tools = list(tools) if tools else None
        self._clock = clock
        self._slots = threading.BoundedSemaphore(int(config.max_concurrency))
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)

    def cache_key(self, trajectories: Sequence[Sequence[Mapping[str, Any]]]) -> str:
        material = {
            "model": self.config.resolved_model(),
            "rubric": self.config.rubric,
            "tools": self._tools,
            "trajectories": [serialize_trajectory(t) for t in trajectories],
        }
        blob = json.dumps(material, sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _cache_read(self, key: str, count: int) -> list[float] | None:
        if not self._cache_dir:
            return None
        path = os.path.join(self._cache_dir, f"{key}.json")
        try:
            with open(path, encoding="utf-8") as handle:
                scores = json.load(handle).get("scores")
        except (OSError, ValueError, AttributeError):
            return None
        if not isinstance(scores, list) or len(scores) != count:
            return None
        try:
            values = [float(s) for s in scores]
        except (TypeError, ValueError):
            return None
        return values if all(math.isfinite(v) for v in values) else None

    def _cache_write(self, key: str, scores: list[float]) -> None:
        if not self._cache_dir:
            return
        path = os.path.join(self._cache_dir, f"{key}.json")
        tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as handle:
                json.dump({"scores": scores, "model": self.config.resolved_model()}, handle)
            os.replace(tmp, path)
        except OSError as exc:
            print(f"[relative-judge][warn] cache write failed: {exc}", flush=True)

    def _neutral(self, count: int, **fields: Any) -> JudgeOutcome:
        return JudgeOutcome(scores=(NEUTRAL_SCORE,) * count, **fields)

    def score_group(self, trajectories: Sequence[Sequence[Mapping[str, Any]]]) -> JudgeOutcome:
        """Judge scores in input order. Every failure becomes a neutral, equal-score group."""
        count = len(trajectories)
        with self.stats._lock:
            self.stats.groups += 1
        if count < 2 or all(
            serialize_trajectory(t) == serialize_trajectory(trajectories[0]) for t in trajectories
        ):
            # nothing to rank: a lone member, or identical rollouts. equal scores, no paid call.
            with self.stats._lock:
                self.stats.skipped_identical += 1
            return self._neutral(count, skipped=True)
        key = self.cache_key(trajectories)
        cached = self._cache_read(key, count)
        if cached is not None:
            with self.stats._lock:
                self.stats.cache_hits += 1
            return JudgeOutcome(scores=tuple(cached), cached=True)
        messages = build_judge_messages(trajectories, self.config.rubric, tools=self._tools)
        started = self._clock()
        error = ""
        with self._slots:
            for attempt in range(int(self.config.max_attempts)):
                with self.stats._lock:
                    self.stats.calls += 1
                try:
                    text = self._complete(messages, self.config)
                except Exception as exc:  # the provider failed after its own retries
                    error = f"{type(exc).__name__}: {exc}"
                    continue
                try:
                    scores = parse_judge_scores(text, count)
                except ValueError as exc:
                    with self.stats._lock:
                        self.stats.malformed += 1
                    error = f"malformed judge answer (attempt {attempt + 1}): {exc}"
                    continue
                latency = self._clock() - started
                with self.stats._lock:
                    self.stats.latency_total_s += latency
                self._cache_write(key, scores)
                return JudgeOutcome(scores=tuple(scores), latency_s=latency)
        latency = self._clock() - started
        with self.stats._lock:
            self.stats.failures += 1
            self.stats.latency_total_s += latency
        print(
            f"[relative-judge][warn] group of {count} could not be judged after "
            f"{self.config.max_attempts} attempt(s) ({error}); scoring it neutral "
            f"({NEUTRAL_SCORE} each, zero judge advantage)",
            flush=True,
        )
        return self._neutral(count, latency_s=latency, failed=True, error=error)


def combine(config: RelativeJudgeConfig, base: float, judge_score: float) -> float:
    """``score_weight * score_response + judge_weight * judge``."""
    return float(config.score_weight) * float(base) + float(config.judge_weight) * float(
        judge_score
    )
