"""Weighted in-flight admission for score batches.

A short request (a few output tokens from a small prompt, e.g. a one-token logprob readout) holds
1/SHORT_ITEMS_PER_SLOT of a generation slot; any other request holds a whole slot. score_batches
uses these units both for the plane-wide in-flight budget and for a batch's ``concurrency``.
"""

from __future__ import annotations

import collections
import contextlib
import json
import threading
import time

from flash.serve.request.validation import has_image_blocks

# A request is "short" when it asks for at most this many tokens per choice (max_tokens or
# max_completion_tokens, times n), it carries no image, and the whole request (messages, tools,
# schemas) is under SHORT_MAX_PROMPT_CHARS when serialized, so its prefill is small too. A request without a token limit is long.
SHORT_MAX_TOKENS = 16
SHORT_MAX_PROMPT_CHARS = 32_000
# Short requests that share one slot, both in the plane-wide budget and in a batch's
# `concurrency` (which counts slots).
SHORT_ITEMS_PER_SLOT = 8


class WeightedSemaphore:
    """A FIFO semaphore whose holders take ``weight`` integer units of a fixed capacity.

    Waiters are served strictly in arrival order: a heavy waiter at the head blocks lighter ones
    behind it until enough units free up, so a stream of light requests cannot starve a heavy one.
    A weight above the capacity is clamped to it, so every request can eventually run.
    """

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.available = capacity
        self._cond = threading.Condition()
        self._queue: collections.deque[object] = collections.deque()

    def _clamp(self, weight: int) -> int:
        return max(1, min(int(weight), self.capacity))

    def acquire(
        self, weight: int = 1, *, blocking: bool = True, timeout: float | None = None
    ) -> bool:
        weight = self._clamp(weight)
        ticket = object()
        with self._cond:
            if not self._queue and self.available >= weight:
                self.available -= weight
                return True
            if not blocking:
                return False
            self._queue.append(ticket)
            deadline = None if timeout is None else time.monotonic() + timeout
            try:
                while not (self._queue[0] is ticket and self.available >= weight):
                    remaining = None if deadline is None else deadline - time.monotonic()
                    if remaining is not None and remaining <= 0:
                        return False
                    self._cond.wait(remaining)
                self.available -= weight
                return True
            finally:
                self._queue.remove(ticket)
                # The next waiter may now be at the head (or able to run with what is left).
                self._cond.notify_all()

    def release(self, weight: int = 1) -> None:
        weight = self._clamp(weight)
        with self._cond:
            if self.available + weight > self.capacity:
                raise ValueError("WeightedSemaphore released too many units")
            self.available += weight
            self._cond.notify_all()

    @contextlib.contextmanager
    def hold(self, weight: int = 1):
        self.acquire(weight)
        try:
            yield
        finally:
            self.release(weight)


def _token_limit(request: dict) -> int | None:
    limits = [
        value
        for value in (request.get("max_tokens"), request.get("max_completion_tokens"))
        if type(value) is int
    ]
    return min(limits) if limits else None


def is_short_request(request: dict) -> bool:
    """True when ``request`` generates at most SHORT_MAX_TOKENS tokens from a small prompt."""
    limit = _token_limit(request)
    if limit is None:
        return False
    n = request.get("n")
    choices = n if type(n) is int and n > 0 else 1
    if limit * choices > SHORT_MAX_TOKENS:
        return False
    # Image bytes are decoded and run through the vision encoder, so their cost does not follow
    # their serialized size (a solid 2500x2500 PNG is ~8k characters): any image makes it long.
    if has_image_blocks(request.get("messages"), sequence_types=(list, tuple)):
        return False
    # The whole request, not only `messages`: the chat template renders active tool declarations
    # (and legacy `functions`) into the prompt, and a response_format schema or template kwargs
    # cost prefill too. The generation parameters add only a few bytes.
    try:
        request_chars = len(json.dumps(request, separators=(",", ":")))
    except (TypeError, ValueError):
        return False
    return request_chars <= SHORT_MAX_PROMPT_CHARS


def request_units(request: dict) -> int:
    """Budget units ``request`` holds while in flight: 1 when short, a whole slot when long."""
    return 1 if is_short_request(request) else SHORT_ITEMS_PER_SLOT
