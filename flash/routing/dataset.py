"""A routing round's dataset: parse the router's logged requests, dedupe, and split by time.

Pure: no I/O. The backend serves the round's logged requests as JSONL, one ``router_requests``
row per line (``request_payload``, ``response_payload``, token counts, ``created_at``). Rows that
did not come from the current model, failed, or carry no answer are skipped: the current model's
logged answer is the reference every candidate is judged against.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from flash.routing.prompt import render_request, supports_text_routing

EVAL_FRACTION = 0.2
MIN_EVAL = 50
MIN_TRAIN = 50
MAX_TRAIN = 4000
MAX_EVAL = 500
# The request fields a replay forwards; everything else in the logged payload (model, streaming,
# logprobs, user metadata) is the router's or the caller's business, not the prompt's.
REPLAY_FIELDS = (
    "messages",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "temperature",
    "top_p",
    "max_tokens",
    "max_completion_tokens",
    "stop",
    "response_format",
    "structured_outputs",
    "seed",
    "frequency_penalty",
    "presence_penalty",
    # these decide whether a live answer thinks, so a replay without them judges a different answer.
    "reasoning_effort",
    "chat_template_kwargs",
    # logged token counts cover every choice, so a replay must generate as many to compare costs.
    "n",
)


class DatasetError(ValueError):
    """The round's dataset cannot support a round (too few usable requests)."""


@dataclass(frozen=True)
class LoggedRequest:
    id: str
    created_at: float
    request: dict[str, Any]
    answer: str
    prompt_tokens: int
    completion_tokens: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "created_at": self.created_at,
            "request": self.request,
            "answer": self.answer,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> LoggedRequest:
        return cls(
            id=str(raw["id"]),
            created_at=float(raw["created_at"]),
            request=dict(raw["request"]),
            answer=str(raw["answer"]),
            prompt_tokens=int(raw["prompt_tokens"]),
            completion_tokens=int(raw["completion_tokens"]),
        )


def answer_text(response: Any) -> str:
    """The answer in a chat response: assistant text plus any tool calls, as one string.

    Accepts an OpenAI chat completion, an Anthropic message, or a bare string.
    """
    if isinstance(response, str):
        return response
    if not isinstance(response, dict):
        return ""
    choices = response.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        message = choices[0].get("message") or {}
        parts = [_text(message.get("content"))]
        for call in message.get("tool_calls") or []:
            function = call.get("function") if isinstance(call, dict) else None
            if isinstance(function, dict):
                parts.append(f"tool call {function.get('name')}: {function.get('arguments')}")
        return "\n".join(part for part in parts if part)
    if isinstance(response.get("content"), list):
        parts = []
        for block in response["content"]:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_use":
                arguments = json.dumps(block.get("input"), sort_keys=True)
                parts.append(f"tool call {block.get('name')}: {arguments}")
            elif isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "\n".join(part for part in parts if part)
    return ""


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return ""


def usage_tokens(response: Any) -> tuple[int, int]:
    """``(prompt, completion)`` tokens a chat response reports, zero when absent."""
    usage = response.get("usage") if isinstance(response, dict) else None
    if not isinstance(usage, dict):
        return 0, 0
    prompt = usage.get("prompt_tokens", usage.get("input_tokens"))
    completion = usage.get("completion_tokens", usage.get("output_tokens"))
    return _count(prompt), _count(completion)


def _count(value: Any) -> int:
    return value if type(value) is int and value >= 0 else 0


def replay_request(payload: dict[str, Any]) -> dict[str, Any]:
    return {key: payload[key] for key in REPLAY_FIELDS if payload.get(key) is not None}


def request_key(request: dict[str, Any]) -> str:
    """Identity of a request as the scorer sees its messages and tools."""
    return hashlib.sha256(render_request(request).encode()).hexdigest()


def _timestamp(value: Any, fallback: float) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return fallback
    return fallback


def _is_current(row: dict[str, Any], current_model: str) -> bool:
    # The backend's dataset names the answering model ``model``; a raw row names it routed_model.
    routed = row.get("routed_model", row.get("model"))
    return not routed or routed == current_model


def _succeeded(row: dict[str, Any]) -> bool:
    status = row.get("status_code")
    if row.get("error"):
        return False
    return status is None or (type(status) is int and 200 <= status < 300)


def parse_row(row: Any, index: int, current_model: str) -> LoggedRequest | None:
    """One logged request, or None when it cannot serve as a judged example."""
    if not isinstance(row, dict) or not _succeeded(row) or not _is_current(row, current_model):
        return None
    payload = row.get("request_payload", row.get("request"))
    if not isinstance(payload, dict):
        return None
    request = replay_request(payload)
    if not isinstance(request.get("messages"), list) or not request["messages"]:
        return None
    # Filter before deduplication, replay, and the train/eval split, including older logs.
    if not supports_text_routing(request):
        return None
    response = row.get("response_payload", row.get("response"))
    answer = answer_text(response)
    if not answer.strip():
        return None
    reported_prompt, reported_completion = usage_tokens(response)
    return LoggedRequest(
        id=str(row.get("id") or index),
        created_at=_timestamp(row.get("created_at"), float(index)),
        request=request,
        answer=answer,
        prompt_tokens=_count(row.get("prompt_tokens")) or reported_prompt,
        completion_tokens=_count(row.get("completion_tokens")) or reported_completion,
    )


def parse_dataset(lines: Iterable[str], current_model: str) -> tuple[int, list[LoggedRequest]]:
    """``(rows read, usable requests)`` from the JSONL dataset, deduplicated, oldest first.

    Of duplicate requests the oldest is kept, so the same prompt never lands in both splits.
    """
    seen: set[str] = set()
    parsed: list[LoggedRequest] = []
    total = 0
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        total += 1
        try:
            raw = json.loads(line)
        except ValueError:
            continue
        row = parse_row(raw, index, current_model)
        if row is not None:
            parsed.append(row)
    parsed.sort(key=lambda row: row.created_at)
    unique = []
    seen_ids: set[str] = set()
    for row in parsed:
        # Tool schemas and older turns can differ but render to the exact same scorer
        # input. Don't let it cross the split. IDs must also be unique journal keys.
        key = request_key(row.request)
        if key not in seen and row.id not in seen_ids:
            seen.add(key)
            seen_ids.add(row.id)
            unique.append(row)
    return total, unique


def split(
    rows: list[LoggedRequest],
    *,
    seed: str,
    eval_fraction: float = EVAL_FRACTION,
    min_eval: int = MIN_EVAL,
    min_train: int = MIN_TRAIN,
    max_train: int = MAX_TRAIN,
    max_eval: int = MAX_EVAL,
) -> tuple[list[LoggedRequest], list[LoggedRequest]]:
    """Oldest share for training, newest for eval, each sampled down to its cap.

    ``rows`` must be oldest first. Sampling is seeded so a resumed round picks the same rows.
    """
    n_eval = max(min_eval, math.ceil(len(rows) * eval_fraction))
    if len(rows) - n_eval < min_train:
        raise DatasetError(
            f"{len(rows)} usable distinct requests; a round needs at least {min_eval + min_train}"
        )
    train, held_out = rows[: len(rows) - n_eval], rows[len(rows) - n_eval :]
    rng = random.Random(seed)
    return _sample(train, max_train, rng), _sample(held_out, max_eval, rng)


def _sample(rows: list[LoggedRequest], cap: int, rng: random.Random) -> list[LoggedRequest]:
    if len(rows) <= cap:
        return list(rows)
    picked = sorted(rng.sample(range(len(rows)), cap))
    return [rows[index] for index in picked]


def usd(prompt_tokens: int, completion_tokens: int, prices: tuple[float, float]) -> float:
    """Estimated cost from token counts and ``(input, output)`` USD per million tokens."""
    return (prompt_tokens * prices[0] + completion_tokens * prices[1]) / 1_000_000
