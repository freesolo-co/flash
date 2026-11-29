"""Router-local admission leases over the shared per-minute Supabase counters.

Per-request admission locked one counter row per org (or overridden key) for every request, so a
single busy tenant serialized on that row and queued Supabase connections behind it. A lease takes
the same row lock once per *block*: ``reserve_serving_admission`` counts up to ``requested`` units
against the current database minute and returns how many it granted, and this router admits that
many requests locally before asking again.

Error bounds:

* RPM is never over-admitted. Every local admission spends a unit the database already counted
  for its minute, and a lease expires at ``sent + window_remaining``: the database read its clock
  after the request was sent, so that instant is never later than the real window end.
* Unused units are not returned. A router strands at most ``block - 1`` units per scope per
  minute, and ``block <= rpm_limit // 100`` (at most 64), so the fleet under-admits by at most
  ``routers`` percent of the limit, and only for a tenant already at its limit.
* TPM (key overrides only) was already soft. A lease on a TPM-limited key lives at most
  ``TPM_LEASE_SECONDS``, so a router admits at most one block after recorded usage crosses TPM.
  Such a key can strand up to ``block - 1`` units per lease rather than per minute; a block is
  sized to about one second of this router's demand, so little is left when a lease ends.
* A denial is reused for at most ``DENIAL_CACHE_SECONDS`` (never past the window), so a raised
  limit takes effect within that long instead of on the very next request.
* An ambiguous RPC failure fails closed (503) and is never retried; it may have counted up to one
  block without admitting anything, as the per-request RPC could count one.
"""

import asyncio
import math
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

import httpx
from fastapi import HTTPException

RESERVE_RPC = "reserve_serving_admission"
# Demand is measured over this horizon, so a block is about one horizon of this router's traffic.
DEMAND_HORIZON_SECONDS = 1.0
MAX_BLOCK = 64
# A block never exceeds 1% of the limit, which bounds the units one router can strand.
BLOCK_LIMIT_DIVISOR = 100
TPM_LEASE_SECONDS = 1.0
DENIAL_CACHE_SECONDS = 1.0
_MAX_SCOPES = 4096

Scope = tuple[str, str | None]
Monotonic = Callable[[], float]


class LeasesUnsupported(Exception):
    """The database predates ``reserve_serving_admission``; nothing was counted."""


def unavailable() -> HTTPException:
    return HTTPException(503, "serving rate limit unavailable", headers={"Retry-After": "5"})


@dataclass
class Grant:
    granted: int
    rpm_limit: int
    remaining: int
    retry_after: int
    window_remaining_ms: int
    tpm_limit: int | None
    tokens_remaining: int | None


@dataclass
class _ScopeState:
    remaining: int = 0
    expires_at: float = -math.inf
    rpm_limit: int | None = None
    denial: Grant | None = None
    denial_until: float = -math.inf
    window_ends_at: float = -math.inf
    refill: asyncio.Task[None] | None = None
    waiters: int = 0
    recent: deque[float] = field(default_factory=lambda: deque(maxlen=MAX_BLOCK))


def _int(row: dict, name: str, low: int, high: int) -> int:
    value = row.get(name)
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"invalid admission lease {name}")
    return value


def parse_grant(rows: object, requested: int) -> Grant:
    if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
        raise ValueError("invalid admission lease response")
    row = rows[0]
    rpm_limit = _int(row, "rpm_limit", 1, 2**31 - 1)
    grant = Grant(
        granted=_int(row, "granted", 0, requested),
        rpm_limit=rpm_limit,
        remaining=_int(row, "remaining", 0, rpm_limit),
        retry_after=_int(row, "retry_after", 1, 60),
        window_remaining_ms=_int(row, "window_remaining_ms", 0, 60_000),
        tpm_limit=None,
        tokens_remaining=None,
    )
    tpm_limit, tokens_remaining = row.get("tpm_limit"), row.get("tokens_remaining")
    if tpm_limit is None:
        if tokens_remaining is not None:
            raise ValueError("invalid admission lease token fields")
    else:
        if type(tpm_limit) is not int or tpm_limit <= 0:
            raise ValueError("invalid admission lease tpm_limit")
        grant.tpm_limit = tpm_limit
        grant.tokens_remaining = _int(row, "tokens_remaining", 0, tpm_limit)
    if grant.remaining + grant.granted > rpm_limit:
        raise ValueError("admission lease granted units it did not count")
    if grant.granted == 0 and grant.tpm_limit is None and grant.remaining != 0:
        raise ValueError("admission lease denied with remaining requests")
    return grant


def denial_error(grant: Grant, api_key_id: str | None, retry_after: int) -> HTTPException:
    headers = {
        "Retry-After": str(retry_after),
        "X-RateLimit-Limit": str(grant.rpm_limit),
        "X-RateLimit-Remaining": str(grant.remaining),
    }
    if grant.tpm_limit is not None:
        headers["X-RateLimit-Limit-Tokens"] = str(grant.tpm_limit)
        headers["X-RateLimit-Remaining-Tokens"] = str(grant.tokens_remaining)
    message = (
        "Organization serving rate limit exceeded"
        if api_key_id is None
        else "Serving rate limit exceeded"
    )
    return HTTPException(429, {"code": "rate_limit_exceeded", "message": message}, headers=headers)


class AdmissionLeases:
    """Admit requests from per-scope blocks, refilling each scope through one in-flight RPC."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        url: str,
        *,
        monotonic: Monotonic = time.monotonic,
    ) -> None:
        self._client = client
        self._url = url
        self._monotonic = monotonic
        self._scopes: dict[Scope, _ScopeState] = {}
        self.supported = True

    async def admit(self, org_id: str, api_key_id: str | None) -> None:
        scope = (org_id, api_key_id)
        state = self._scopes.get(scope)
        if state is None:
            self._prune()
            state = self._scopes.setdefault(scope, _ScopeState())
        state.waiters += 1
        try:
            while True:
                now = self._monotonic()
                if state.remaining > 0 and now < state.expires_at:
                    state.remaining -= 1
                    state.recent.append(now)
                    return
                if state.denial is not None and now < state.denial_until:
                    retry = max(1, min(60, math.ceil(state.window_ends_at - now)))
                    raise denial_error(state.denial, api_key_id, retry)
                if state.refill is None:
                    state.refill = asyncio.create_task(self._refill(scope, state))
                    # Every waiter may have disconnected; never leave a failure unretrieved.
                    state.refill.add_done_callback(lambda t: t.cancelled() or t.exception())
                # Shielded: a disconnecting caller must not cancel a reservation the database may
                # already have counted, which other waiters are about to spend.
                await asyncio.shield(state.refill)
        finally:
            state.waiters -= 1

    def block_size(self, state: _ScopeState, now: float) -> int:
        recent = sum(1 for at in state.recent if at > now - DEMAND_HORIZON_SECONDS)
        cap = 1 if state.rpm_limit is None else state.rpm_limit // BLOCK_LIMIT_DIVISOR
        cap = max(1, min(MAX_BLOCK, cap))
        return max(1, min(cap, max(state.waiters, recent)))

    async def _refill(self, scope: Scope, state: _ScopeState) -> None:
        try:
            sent = self._monotonic()
            requested = self.block_size(state, sent)
            grant = await self._reserve(scope, requested)
            received = self._monotonic()
            state.rpm_limit = grant.rpm_limit
            # Never later than the database window end: its clock was read after `sent`.
            state.window_ends_at = sent + grant.window_remaining_ms / 1000
            if grant.granted > 0:
                expires = state.window_ends_at
                if grant.tpm_limit is not None:
                    expires = min(expires, received + TPM_LEASE_SECONDS)
                # Units left from an older lease belong to a window that has ended or will.
                state.remaining = grant.granted
                state.expires_at = expires
                state.denial = None
            else:
                state.remaining = 0
                state.denial = grant
                state.denial_until = min(state.window_ends_at, received + DENIAL_CACHE_SECONDS)
        finally:
            state.refill = None

    async def _reserve(self, scope: Scope, requested: int) -> Grant:
        org_id, api_key_id = scope
        body = {"p_org_id": org_id, "p_api_key_id": api_key_id, "p_requested": requested}
        try:
            response = await self._client.post(self._url, json=body)
            if response.status_code == 404:
                raise LeasesUnsupported
            response.raise_for_status()
            return parse_grant(response.json(), requested)
        except (httpx.HTTPError, ValueError) as exc:
            # Never retry an ambiguous reservation: the database may already have counted it.
            raise unavailable() from exc

    async def aclose(self) -> None:
        tasks = [s.refill for s in self._scopes.values() if s.refill is not None]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def _prune(self) -> None:
        if len(self._scopes) < _MAX_SCOPES:
            return
        now = self._monotonic()
        for scope, state in list(self._scopes.items()):
            idle = state.waiters == 0 and state.refill is None
            if idle and now >= state.expires_at and now >= state.denial_until:
                del self._scopes[scope]


async def admit_with_fallback(
    leases: AdmissionLeases | None,
    org_id: str,
    api_key_id: str | None,
    legacy: Callable[[], Awaitable[None]],
) -> None:
    """Admit through leases; on a database without the RPC, switch to ``legacy`` for good.

    A missing function answers 404 before executing anything, so falling back cannot double count.
    """
    if leases is not None and leases.supported:
        try:
            await leases.admit(org_id, api_key_id)
            return
        except LeasesUnsupported:
            if leases.supported:
                leases.supported = False
                print("admission leases unsupported by database; using per-request RPC", flush=True)
    await legacy()
