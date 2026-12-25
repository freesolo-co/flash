"""Relative-judge proxy: GRPO workers send judge prompts here, and only this plane holds River's key.

Customer environment code runs inside the training worker, so the platform River key never goes
there. A worker gets a per-run token instead (HMAC of the run id under FREESOLO_INTERNAL_KEY,
like custom-session tokens); it is good only for its own run while the run is active, under a
per-run concurrency cap, call rate and request size. Usage is logged per run.

Plane configuration (never committed): RIVER_API_KEY, and FLASH_PUBLIC_URL, the address workers
use to reach this plane. Without both the judge is not offered and judged runs fail at launch.
"""

from __future__ import annotations

import collections
import hashlib
import hmac
import json
import logging
import os
import threading
import time
from typing import Any

from flash._internal.http_backoff import post_with_backoff

logger = logging.getLogger(__name__)

RIVER_BASE_URL = "https://api.river.ai/v1"
RIVER_KEY_ENV = "RIVER_API_KEY"
PUBLIC_URL_ENV = "FLASH_PUBLIC_URL"
URL_ENV = "FLASH_JUDGE_URL"
TOKEN_ENV = "FLASH_JUDGE_TOKEN"
MAX_BODY_BYTES = 2_000_000
MAX_CONCURRENT_PER_RUN = 4
MAX_CALLS_PER_MINUTE = 120
_MAX_TOKENS = 8192
_ACTIVE_STATES = frozenset({"queued", "provisioning", "running"})
_RIVER_RETRIES = 6
_BACKOFF_CAP_S = 60.0
_TIMEOUT_S = 180.0


class JudgeError(Exception):
    def __init__(self, status: int, detail: str) -> None:
        super().__init__(detail)
        self.status, self.detail = status, detail


def offered() -> bool:
    return all(os.environ.get(k, "").strip() for k in (RIVER_KEY_ENV, PUBLIC_URL_ENV))


def run_token(run_id: str) -> str:
    secret = os.environ.get("FREESOLO_INTERNAL_KEY", "")
    if not secret:
        raise RuntimeError("the relative judge requires FREESOLO_INTERNAL_KEY on the controller")
    message = json.dumps(["flash-relative-judge-v1", run_id]).encode()
    return hmac.new(secret.encode(), message, hashlib.sha256).hexdigest()


def worker_env(run_id: str) -> dict[str, str]:
    """What a GRPO worker needs to reach the judge: never the River key itself."""
    if not offered():
        return {}
    base = os.environ[PUBLIC_URL_ENV].strip().rstrip("/")
    return {URL_ENV: f"{base}/v1/runs/{run_id}/judge", TOKEN_ENV: run_token(run_id)}


def authorize(run_id: str, authorization: str | None) -> None:
    if not offered():
        raise JudgeError(503, "this Flash plane does not offer the relative judge")
    presented = (authorization or "").removeprefix("Bearer ").strip()
    if not presented or not hmac.compare_digest(presented, run_token(run_id)):
        raise JudgeError(401, "invalid judge token for this run")
    from flash.runner.lifecycle.status import get_status

    try:
        state = get_status(run_id).state
    except (OSError, ValueError):
        raise JudgeError(404, "unknown run") from None
    if state not in _ACTIVE_STATES:
        raise JudgeError(409, f"run is {state}; the judge serves active runs only")


class _RunLimits:
    def __init__(self) -> None:
        self.slots = threading.BoundedSemaphore(MAX_CONCURRENT_PER_RUN)
        self.calls: collections.deque[float] = collections.deque()


_limits: dict[str, _RunLimits] = {}
_limits_lock = threading.Lock()


def _admit(run_id: str) -> _RunLimits:
    now = time.monotonic()
    with _limits_lock:
        limits = _limits.setdefault(run_id, _RunLimits())
        while limits.calls and now - limits.calls[0] > 60:
            limits.calls.popleft()
        if len(limits.calls) >= MAX_CALLS_PER_MINUTE:
            raise JudgeError(429, "judge call rate limit for this run")
        if not limits.slots.acquire(blocking=False):
            raise JudgeError(429, "judge concurrency limit for this run")
        limits.calls.append(now)
    return limits


def _validated(payload: Any) -> tuple[str, list[dict[str, str]]]:
    if not isinstance(payload, dict):
        raise JudgeError(400, "body must be a JSON object")
    model, messages = payload.get("model"), payload.get("messages")
    if not isinstance(model, str) or not 0 < len(model) <= 200:
        raise JudgeError(400, "model must be a non-empty string")
    if (
        not isinstance(messages, list)
        or not messages
        or not all(
            isinstance(m, dict)
            and m.get("role") in ("system", "user")
            and isinstance(m.get("content"), str)
            for m in messages
        )
    ):
        raise JudgeError(400, "messages must be system/user messages with string content")
    return model, [{"role": m["role"], "content": m["content"]} for m in messages]


_client_lock = threading.Lock()
_client = None


def _river_client():
    global _client
    with _client_lock:
        if _client is None:
            import httpx

            _client = httpx.Client(timeout=_TIMEOUT_S)
        return _client


def river_completion(
    model: str,
    messages: list[dict[str, str]],
    *,
    label: str,
    client=None,
    sleep=None,
) -> tuple[str, dict]:
    """One River chat completion in JSON mode: ``(content, usage)``; JudgeError on failure.

    Shared by the per-run worker proxy below and the plane's own routing rounds
    (flash.server.domain.ops.routing_pipeline), which judge on the plane without a run token.
    """
    if not os.environ.get(RIVER_KEY_ENV, "").strip():
        raise JudgeError(503, "this Flash plane has no River key")
    try:
        response = post_with_backoff(
            client or _river_client(),
            f"{RIVER_BASE_URL}/chat/completions",
            json={
                "model": model,
                "messages": messages,
                "max_tokens": _MAX_TOKENS,
                "response_format": {"type": "json_object"},
            },
            headers={"Authorization": f"Bearer {os.environ[RIVER_KEY_ENV].strip()}"},
            retries=_RIVER_RETRIES,
            cap_s=_BACKOFF_CAP_S,
            label=label,
            **({"sleep": sleep} if sleep else {}),
        )
        if response.status_code >= 400:
            raise JudgeError(502, f"River answered HTTP {response.status_code}")
        body = response.json()
        content = body["choices"][0]["message"]["content"] or ""
    except JudgeError:
        raise
    except Exception as exc:
        raise JudgeError(502, f"River call failed: {type(exc).__name__}") from None
    usage = body.get("usage") if isinstance(body, dict) else None
    return content, usage if isinstance(usage, dict) else {}


def complete(run_id: str, authorization: str | None, payload: Any, *, client=None, sleep=None):
    """``{"content": ...}`` for an authorized worker of an active run; JudgeError otherwise."""
    authorize(run_id, authorization)
    model, messages = _validated(payload)
    limits = _admit(run_id)
    started = time.monotonic()
    try:
        content, usage = river_completion(
            model, messages, label=f"relative-judge {run_id}", client=client, sleep=sleep
        )
    finally:
        limits.slots.release()
    record = {
        "run_id": run_id,
        "model": model,
        "input_tokens": int(usage.get("prompt_tokens") or 0),
        "output_tokens": int(usage.get("completion_tokens") or 0),
        "latency_s": round(time.monotonic() - started, 3),
        "at": time.time(),
    }
    _log_usage(record)
    return {"content": content}


def _log_usage(record: dict) -> None:
    logger.info("relative-judge usage %s", json.dumps(record, sort_keys=True))
    try:
        from flash.runner.lifecycle import state

        with open(state.runs_file_path(record["run_id"], ".judge-usage.jsonl"), "a") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    except (OSError, ValueError) as exc:
        logger.warning("relative-judge usage not recorded for %s: %s", record["run_id"], exc)
