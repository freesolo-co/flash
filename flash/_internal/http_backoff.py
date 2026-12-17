"""POST with jittered backoff on 429, 5xx and transport errors (used by the relative judge)."""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from typing import Any


def post_with_backoff(
    client: Any,
    url: str,
    *,
    json: dict,
    headers: dict[str, str],
    retries: int,
    cap_s: float,
    label: str,
    sleep: Callable[[float], None] = time.sleep,
):
    """The first response that is neither 429 nor 5xx; raises once ``retries`` are spent.

    Waits at least ``Retry-After`` (up to ``cap_s``) and at least a growing full-jitter delay, so
    callers sharing a key don't retry in lockstep. Other 4xx responses are returned unretried for the caller to judge.
    """
    import httpx

    for retry in range(retries + 1):
        last = retry == retries
        try:
            response = client.post(url, json=json, headers=headers)
        except httpx.TransportError as exc:
            if last:
                raise
            reason, wait = type(exc).__name__, None
        else:
            if response.status_code != 429 and response.status_code < 500:
                return response
            if last:
                response.raise_for_status()
            reason, wait = f"HTTP {response.status_code}", response.headers.get("retry-after")
        try:
            delay = min(cap_s, max(0.0, float(wait))) if wait else 0.0
        except ValueError:
            delay = 0.0
        # a short Retry-After under sustained contention would spend every retry in seconds.
        delay = max(delay, random.uniform(0, min(cap_s, 2.0 * 2**retry)))
        print(f"[{label}] {reason}; retry in {delay:.1f}s", flush=True)
        sleep(delay)
    raise AssertionError("unreachable")
