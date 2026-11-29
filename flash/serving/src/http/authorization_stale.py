"""Stale-if-error for the router's positive authorizations.

When the backend cannot answer (5xx, timeout, connection error: ``TransientAuthorizationError``),
a router that approved the same (API key, model, scope) recently may keep honoring that approval
for a bounded window instead of failing the request:

- base models: up to ``window`` seconds after their 60 s positive-cache TTL ends;
- checkpoints (never cached as fresh): up to ``window`` seconds after the approval itself. The
  approval still carries its deployment generation, which dispatch checks against the router's
  live record, so a redeployed or undeployed checkpoint is never served from it.

The window is fixed when the backend approves: serving stale never extends it, and only a new
approval renews it. A denial (401/402/403/404) or malformed answer evicts it at once. A request
holding a stale approval waits for the shared lookup until it answers, fails transiently once, or
``wait_seconds`` pass; then it is served stale while the lookup keeps running in the background
and later replaces (approval) or evicts (denial) the entry.

Security trade-off: a revoked key or drained balance keeps working on a router for at most the
window, and only while the backend is failing.
"""

import asyncio
import logging
import time
from collections.abc import Callable
from typing import Any

# The window's configuration is stdlib-only so modal_app can parse it on the deploy runner.
from flash.serving.src.http.authorization_stale_config import (
    DEFAULT_STALE_IF_ERROR_SECONDS as DEFAULT_STALE_IF_ERROR_SECONDS,
)
from flash.serving.src.http.authorization_stale_config import (
    MAX_STALE_IF_ERROR_SECONDS as MAX_STALE_IF_ERROR_SECONDS,
)
from flash.serving.src.http.authorization_stale_config import (
    STALE_IF_ERROR_ENV as STALE_IF_ERROR_ENV,
)
from flash.serving.src.http.authorization_stale_config import (
    stale_if_error_seconds as stale_if_error_seconds,
)
from flash.serving.src.http.authorization_transport import TransientAuthorizationError

logger = logging.getLogger("flash.serving.src.http.authorization_transport")

DEFAULT_STALE_WAIT_SECONDS = 2.0


class StaleIfError:
    """Last approval per cache key, consulted only when the backend gives no decision."""

    def __init__(
        self,
        window_seconds: float,
        *,
        max_entries: int,
        wait_seconds: float | None = None,
    ) -> None:
        self.window_seconds = window_seconds
        self.wait_seconds = DEFAULT_STALE_WAIT_SECONDS if wait_seconds is None else wait_seconds
        self.max_entries = max_entries
        # cache key -> (stale_until_monotonic, authorization)
        self.entries: dict[Any, tuple[float, Any]] = {}
        # cache key -> set once that key's in-flight lookup failed transiently
        self.degraded: dict[Any, asyncio.Event] = {}
        # keys whose current lookup already logged a stale answer (one line per lookup, not
        # one per request, while the backend is down)
        self.logged: set[Any] = set()

    def begin(self, key: Any) -> None:
        """A new shared lookup for ``key`` is starting."""
        self.degraded[key] = asyncio.Event()
        self.logged.discard(key)

    def on_transient(self, key: Any) -> Callable[[], None] | None:
        event = self.degraded.get(key)
        return event.set if event is not None else None

    def end(self, key: Any, on_transient: Callable[[], None] | None) -> None:
        """``key``'s lookup finished: drop its per-lookup state, unless a newer lookup owns it."""
        event = self.degraded.get(key)
        if event is not None and event.set == on_transient:
            self.degraded.pop(key, None)
            # The stale-warning marker is per lookup; without this, every key served stale
            # during an outage would stay in ``logged`` forever (``entries`` is pruned, this
            # set is not).
            self.logged.discard(key)

    def approve(self, key: Any, fresh_until: float, authorization: Any) -> None:
        """Record an approval; it may be served stale until ``fresh_until`` + window."""
        if self.window_seconds <= 0:
            return
        self.entries[key] = (fresh_until + self.window_seconds, authorization)
        self._prune(time.monotonic())

    def deny(self, key: Any) -> None:
        self.entries.pop(key, None)
        self.logged.discard(key)

    def get(self, key: Any, now: float) -> Any:
        entry = self.entries.get(key)
        if entry is None:
            return None
        if entry[0] <= now:
            self.entries.pop(key, None)
            return None
        return entry[1]

    def _prune(self, now: float) -> None:
        for expired in [k for k, (until, _) in self.entries.items() if until <= now]:
            self.entries.pop(expired, None)
        if len(self.entries) > self.max_entries:
            n_drop = len(self.entries) - self.max_entries
            for k in sorted(self.entries, key=lambda c: self.entries[c][0])[:n_drop]:
                self.entries.pop(k, None)

    async def await_lookup(self, key: Any, task: "asyncio.Future[Any]") -> Any:
        """The shared lookup's answer, or the recent approval when the backend cannot answer."""
        if self.get(key, time.monotonic()) is None:
            return await asyncio.shield(task)
        degraded = self.degraded.get(key)
        signal = asyncio.ensure_future(degraded.wait()) if degraded is not None else None
        try:
            # wait() never cancels the shared lookup, even when this caller is cancelled.
            done, _ = await asyncio.wait(
                {task, signal} if signal is not None else {task},
                timeout=self.wait_seconds,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            if signal is not None:
                signal.cancel()
        if task in done:
            try:
                return task.result()
            except TransientAuthorizationError:
                pass  # no decision from the backend: the recent approval may still apply
        # Re-check: a denial may have evicted the approval while this caller waited.
        stale = self.get(key, time.monotonic())
        if stale is None:
            return await asyncio.shield(task)
        if key not in self.logged:
            self.logged.add(key)
            logger.warning(
                "serving_auth_stale_if_error model_id=%s reason=%s",
                key[1] if isinstance(key, tuple) and len(key) > 1 else "unknown",
                "error" if task.done() or (degraded is not None and degraded.is_set()) else "slow",
            )
        return stale
