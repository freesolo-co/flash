"""Durable hosted-serving usage capture and delivery boundaries."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import os
import re
import time
import uuid
from collections.abc import Callable, Coroutine, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any, Literal, Protocol

import httpx
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from flash.serving.src.accounting.usage_retry import is_transient_rpc_code
from flash.serving.src.accounting.usage_rows import (
    TRAINING_AGENT_TRAFFIC_SOURCE,
    UsageOutboxError,
    generation_capture_result,
    parse_datetime,
    settlement_principal,
    settles_at_zero,
)
from flash.serving.src.store.settings import Settings
from flash.serving.src.store.supabase_rest import supabase_headers

StableId = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=512)]
_GENERATION_ID_RE = re.compile(r"^fsgen-[0-9a-f]{32}$")
_HEARTBEAT_BATCH_SIZE = 128
_RECOVERY_BATCH_SIZE = 500
# Settlements in flight per router container. Each one holds a backend request (one uvicorn process
# with a shared 40-thread pool) for a few serial Supabase round trips, and every router container
# runs its own drainer, so the fleet's in-flight total is this times the router count (4 on
# 2026-11-28). 8 with a whole-batch barrier delivered ~1.1 rows/s per container against a 12.7 rows/s
# capture rate; the pipelined drainer below keeps this many in flight continuously. Raise it with
# FLASH_SERVING_USAGE_DELIVERY_CONCURRENCY (1..64) once the backend has the headroom.
DEFAULT_DELIVERY_CONCURRENCY = 16
MAX_DELIVERY_CONCURRENCY = 64
DELIVERY_CONCURRENCY_ENV = "FLASH_SERVING_USAGE_DELIVERY_CONCURRENCY"
# Expired generation leases are quarantined on this cadence, not before every claim: it is
# housekeeping for crashed generations, and running it ahead of each claim put an extra RPC and
# table scan on the delivery critical path of every drainer.
_RECOVERY_INTERVAL_SECONDS = 30.0
_CLEANUP_TIMEOUT_SECONDS = 10.0
_RESPONSE_LOSS_REPLAY_ATTEMPTS = 2
_RESPONSE_LOSS_REPLAY_DELAY_SECONDS = 0.05
_RESPONSE_LOSS_SAFE_RPCS = frozenset(
    {
        "capture_serving_usage",
        "finalize_serving_usage",
        "fail_serving_generation",
        "heartbeat_serving_generation",
        "recover_stale_serving_generations",
        "acknowledge_serving_usage_delivered",
        # settles only rows still leased to this worker, so a replay settles nothing twice.
        "settle_nonbilling_serving_usage_batch",
    }
)
# Claims prefer this router's own deployment and release (half of each claim, the rest from the
# global FIFO), so a new release's rows, including the promotion canary, never wait behind an older
# release's backlog. Until the database has the RPC, PostgREST answers 404 and the drainer falls
# back to the plain global claim for its lifetime.
_RELEASE_CLAIM_RPC = "claim_serving_usage_release_batch"
_GLOBAL_CLAIM_RPC = "claim_serving_usage_batch"
# the outbox's traffic_source. ordinary Freesolo traffic bills the org; the training agent's own
# research traffic (deploy checks, chats, scoring) is recorded but settles at $0 in the backend.
FREESOLO_TRAFFIC_SOURCE = "freesolo"
_TRAFFIC_SOURCES = frozenset({FREESOLO_TRAFFIC_SOURCE, TRAINING_AGENT_TRAFFIC_SOURCE})


def traffic_source_or_default(value: object) -> str:
    """A known traffic source, else ordinary billable traffic (never trust an unknown value)."""
    candidate = value.strip().lower() if isinstance(value, str) else ""
    return candidate if candidate in _TRAFFIC_SOURCES else FREESOLO_TRAFFIC_SOURCE


class FreesoloOrgTrafficPrincipal(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["freesolo_org"] = "freesolo_org"
    orgId: StableId


class TrustedInternalTrafficPrincipal(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["trusted_internal"] = "trusted_internal"
    orgId: StableId
    billingAttributionExplicit: Literal[True] = True


ServingTrafficPrincipal = Annotated[
    FreesoloOrgTrafficPrincipal | TrustedInternalTrafficPrincipal,
    Field(discriminator="kind"),
]


@dataclass(frozen=True)
class RequestIdentity:
    request_id: str
    correlation_id: str
    openai_completion_id: str | None = None

    def __post_init__(self) -> None:
        if _GENERATION_ID_RE.fullmatch(self.request_id) is None:
            raise ValueError("request_id must use the fsgen generation id format")
        public_ids = {
            value
            for value in (
                self.correlation_id,
                self.openai_completion_id,
            )
            if value is not None
        }
        if self.request_id in public_ids:
            raise ValueError("request_id must be distinct from public and correlation ids")


@dataclass(frozen=True)
class ImmutableTarget:
    public_model_id: str
    base_model: str
    checkpoint_id: str | None
    artifact_fingerprint: str | None


@dataclass(frozen=True)
class CapturedPrice:
    source: str
    version: str
    snapshot: Mapping[str, Any]


@dataclass(frozen=True)
class UsageFacts:
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    cached_tokens_reported: bool
    reasoning_tokens: int
    generation_duration_seconds: float | None
    time_to_first_token_seconds: float | None
    queue_wait_seconds: float | None
    replica_in_flight_requests_at_admission: int | None
    replica_boot_duration_seconds: float | None
    replica_freshly_booted: bool | None
    engine_replica_id: str | None


@dataclass(frozen=True)
class UsageEvent:
    identity: RequestIdentity
    principal: ServingTrafficPrincipal
    target: ImmutableTarget
    price: CapturedPrice
    captured_at: datetime
    deployment_id: str | None
    serving_release: str | None
    tokenizer_identity: str | None
    tokenizer_version: str | None
    attestation_evidence: Mapping[str, Any]
    facts: UsageFacts
    traffic_source: str = FREESOLO_TRAFFIC_SOURCE

    def rpc_payload(self) -> dict[str, Any]:
        principal = self.principal
        # The durable RPC allowlists billing fields. Capacity observations belong in
        # its persisted evidence envelope, so optional telemetry cannot reject usage.
        capacity = {
            key: value
            for key, value in (
                ("time_to_first_token_seconds", self.facts.time_to_first_token_seconds),
                ("queue_wait_seconds", self.facts.queue_wait_seconds),
                (
                    "replica_in_flight_requests_at_admission",
                    self.facts.replica_in_flight_requests_at_admission,
                ),
                ("replica_boot_duration_seconds", self.facts.replica_boot_duration_seconds),
                ("replica_freshly_booted", self.facts.replica_freshly_booted),
            )
            if value is not None
        }
        evidence = dict(self.attestation_evidence)
        if capacity:
            evidence["capacity"] = capacity
        return {
            "request_id": self.identity.request_id,
            "correlation_id": self.identity.correlation_id,
            "traffic_principal_kind": principal.kind,
            "traffic_source": self.traffic_source,
            "billing_attribution_explicit": principal.kind == "trusted_internal",
            "org_id": principal.orgId,
            "openai_completion_id": self.identity.openai_completion_id,
            "public_model_id": self.target.public_model_id,
            "base_model": self.target.base_model,
            "checkpoint_id": self.target.checkpoint_id,
            "artifact_fingerprint": self.target.artifact_fingerprint,
            "prompt_tokens": self.facts.prompt_tokens,
            "completion_tokens": self.facts.completion_tokens,
            "reasoning_tokens": self.facts.reasoning_tokens,
            "cached_tokens": self.facts.cached_tokens,
            "cached_tokens_reported": self.facts.cached_tokens_reported,
            "tokenizer_identity": self.tokenizer_identity,
            "tokenizer_version": self.tokenizer_version,
            "generation_duration_seconds": self.facts.generation_duration_seconds,
            "engine_replica_id": self.facts.engine_replica_id,
            "serving_deployment_id": self.deployment_id,
            "serving_release": self.serving_release,
            "captured_at": self.captured_at.astimezone(UTC).isoformat(),
            "attestation_evidence": evidence,
            "pricing_source": self.price.source,
            "price_version": self.price.version,
            "price_snapshot": dict(self.price.snapshot),
        }


class ServingUsageLeaseLost(UsageOutboxError):
    """The database no longer grants this worker ownership of an outbox lease."""


def _validated_delivery_concurrency(value: object) -> int:
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or not 1 <= value <= MAX_DELIVERY_CONCURRENCY
    ):
        raise UsageOutboxError("usage_delivery_concurrency_invalid")
    return value


def delivery_concurrency_from_env(environ: Mapping[str, str]) -> int:
    """The configured settlement concurrency, the default when unset; reject a malformed value."""
    raw = environ.get(DELIVERY_CONCURRENCY_ENV, "").strip()
    if not raw:
        return DEFAULT_DELIVERY_CONCURRENCY
    try:
        value = int(raw)
    except ValueError:
        raise UsageOutboxError("usage_delivery_concurrency_invalid") from None
    return _validated_delivery_concurrency(value)


class ReasoningSettlementUnavailable(UsageOutboxError):
    """Exact reasoning-token facts are unavailable for this generation."""


class UsageStore(Protocol):
    enabled: bool

    def assert_healthy(self) -> None: ...
    async def start(self) -> None: ...
    async def capture(self, event: UsageEvent) -> None: ...
    async def finalize(self, event: UsageEvent) -> None: ...
    async def fail(self, event: UsageEvent, code: str) -> None: ...
    def relinquish(self, request_id: str) -> None: ...
    async def recover_stale_in_progress(self) -> None: ...
    async def aclose(self) -> None: ...


class OfflineUsageStore:
    """Explicit offline-only store used when app tests do not inject persistence."""

    enabled = False

    def assert_healthy(self) -> None:
        return None

    async def start(self) -> None:
        return None

    async def capture(self, event: UsageEvent) -> None:
        del event

    async def finalize(self, event: UsageEvent) -> None:
        del event

    async def fail(self, event: UsageEvent, code: str) -> None:
        del event, code

    def relinquish(self, request_id: str) -> None:
        del request_id

    async def recover_stale_in_progress(self) -> None:
        return None

    async def aclose(self) -> None:
        return None


Jitter = Callable[[str, int, float], float]
Sleep = Callable[[float], Coroutine[Any, Any, None]]
WallClock = Callable[[], datetime]
MonotonicClock = Callable[[], float]


def _deterministic_jitter(outbox_id: str, attempt: int, base: float) -> float:
    digest = hashlib.sha256(f"{outbox_id}:{attempt}".encode()).digest()
    fraction = int.from_bytes(digest[:8], "big") / float(2**64 - 1)
    return fraction * min(base * 0.2, 30.0)


class DurableUsageOutbox:
    """Supabase-backed capture plus bounded, leased backend settlement."""

    enabled = True

    def __init__(
        self,
        settings: Settings,
        *,
        client: httpx.AsyncClient | None = None,
        worker_id: str,
        lease_seconds: int = 60,
        max_attempts: int = 8,
        poll_seconds: float = 2.0,
        delivery_concurrency: int = DEFAULT_DELIVERY_CONCURRENCY,
        recovery_interval_seconds: float = _RECOVERY_INTERVAL_SECONDS,
        jitter: Jitter = _deterministic_jitter,
        sleep: Sleep = asyncio.sleep,
        clock: WallClock = lambda: datetime.now(UTC),
        monotonic: MonotonicClock = time.monotonic,
        owner_epoch: uuid.UUID | None = None,
    ) -> None:
        if (
            not settings.has_supabase
            or not settings.backend_url
            or not settings.internal_key
            or not settings.deployment_id
        ):
            raise UsageOutboxError("durable_usage_outbox_not_configured")
        if recovery_interval_seconds <= 0:
            raise UsageOutboxError("usage_recovery_interval_invalid")
        self._delivery_concurrency = _validated_delivery_concurrency(delivery_concurrency)
        # Refill only once a quarter of the slots are free, so a deep backlog is claimed in
        # batches rather than one claim RPC per settled row.
        self._claim_threshold = max(1, self._delivery_concurrency // 4)
        self._recovery_interval_seconds = recovery_interval_seconds
        self._settings = settings
        # This client also carries capture/finalize/heartbeat on the request path: settlements get
        # their own share of the pool on top of httpx's defaults (100 open, 20 kept alive), so a
        # full drainer neither queues live accounting behind it nor re-handshakes TLS per call.
        self._client = client or httpx.AsyncClient(
            timeout=10.0,
            limits=httpx.Limits(
                max_connections=100 + self._delivery_concurrency,
                max_keepalive_connections=20 + self._delivery_concurrency,
            ),
        )
        self._owns_client = client is None
        self._worker_id = worker_id
        self._generation_owner_id = (
            "fsrouter-" + hashlib.sha256(settings.deployment_id.encode()).hexdigest()[:32]
        )
        self._generation_owner_epoch = owner_epoch or uuid.uuid4()
        self._lease_seconds = lease_seconds
        self._max_attempts = max_attempts
        self._poll_seconds = poll_seconds
        self._jitter = jitter
        self._sleep = sleep
        self._clock = clock
        self._monotonic = monotonic
        self._wake = asyncio.Event()
        self._heartbeat_wake = asyncio.Event()
        self._stopping = asyncio.Event()
        self._worker: asyncio.Task[None] | None = None
        self._heartbeat_worker: asyncio.Task[None] | None = None
        self._heartbeat_seconds: int | None = None
        self._generation_lease_seconds: int | None = None
        self._active_generations: set[str] = set()
        self._terminal_generations: set[str] = set()
        self._generation_lease_deadlines: dict[str, float] = {}
        self._active_leases: set[str] = set()
        self._release_claims = bool(settings.deployment_sha.strip())
        self._batch_zero_settlement = True
        self._background_error: BaseException | None = None

    def assert_healthy(self) -> None:
        self._raise_background_error()
        if self._stopping.is_set():
            raise UsageOutboxError("usage_outbox_not_accepting_requests")
        if self._worker is not None and self._worker.done():
            raise UsageOutboxError("usage_outbox_worker_stopped")
        if self._heartbeat_worker is not None and self._heartbeat_worker.done():
            raise UsageOutboxError("usage_outbox_heartbeat_stopped")

    async def start(self) -> None:
        if self._worker is not None:
            return
        await self.recover_stale_in_progress()
        self._worker = asyncio.create_task(self._run_worker())
        self._heartbeat_worker = asyncio.create_task(self._run_heartbeat_worker())
        self._wake.set()

    async def capture(self, event: UsageEvent) -> None:
        self._raise_background_error()
        result = await self._generation_rpc("capture_serving_usage", event)
        lease_started_at = self._monotonic()
        timing = generation_capture_result(result)
        self._set_generation_timing(timing["heartbeat_seconds"], timing["lease_seconds"])
        if timing["state"] == "in_progress":
            request_id = event.identity.request_id
            self._active_generations.add(request_id)
            self._generation_lease_deadlines[request_id] = (
                lease_started_at + timing["lease_seconds"]
            )
            self._heartbeat_wake.set()

    async def finalize(self, event: UsageEvent) -> None:
        await self._terminal_rpc("finalize_serving_usage", event)
        self._wake.set()

    async def fail(self, event: UsageEvent, code: str) -> None:
        await self._terminal_rpc("fail_serving_generation", event, failure_code=code)

    async def _terminal_rpc(
        self, name: str, event: UsageEvent, *, failure_code: str | None = None
    ) -> None:
        # a background delivery failure refuses NEW work at admission; it must not refuse to
        # settle work already performed. the terminal rpcs are idempotent, so attempting one after
        # the worker died is safe, while skipping it drops the charge for a served request.
        request_id = event.identity.request_id
        self._terminal_generations.add(request_id)
        try:
            await self._generation_rpc(name, event, failure_code=failure_code)
        except asyncio.CancelledError:
            self.relinquish(request_id)
            raise
        except Exception:
            self._terminal_generations.discard(request_id)
            raise
        self.relinquish(request_id)

    def relinquish(self, request_id: str) -> None:
        self._active_generations.discard(request_id)
        self._terminal_generations.discard(request_id)
        self._generation_lease_deadlines.pop(request_id, None)
        self._heartbeat_wake.set()

    async def recover_stale_in_progress(self) -> None:
        await self._rpc(
            "recover_stale_serving_generations",
            {"p_limit": _RECOVERY_BATCH_SIZE},
        )

    async def _generation_rpc(
        self,
        name: str,
        event: UsageEvent,
        *,
        failure_code: str | None = None,
    ) -> Any:
        payload: dict[str, Any] = {
            "p_event": event.rpc_payload(),
            "p_generation_owner_id": self._generation_owner_id,
            "p_generation_owner_epoch": str(self._generation_owner_epoch),
        }
        if failure_code is not None:
            payload["p_failure_code"] = failure_code
        return await self._rpc(name, payload)

    def _set_generation_timing(self, heartbeat_seconds: int, lease_seconds: int) -> None:
        if self._heartbeat_seconds is None:
            self._heartbeat_seconds = heartbeat_seconds
            self._generation_lease_seconds = lease_seconds
            return
        if (
            self._heartbeat_seconds != heartbeat_seconds
            or self._generation_lease_seconds != lease_seconds
        ):
            raise UsageOutboxError("generation_heartbeat_timing_changed")

    def _raise_background_error(self) -> None:
        if self._background_error is not None:
            raise UsageOutboxError("usage_outbox_background_failure") from self._background_error

    async def _rpc(self, name: str, payload: dict[str, Any]) -> Any:
        url = f"{str(self._settings.supabase_url).rstrip('/')}/rest/v1/rpc/{name}"
        headers = supabase_headers(self._settings, "public")
        headers["Authorization"] = f"Bearer {self._settings.supabase_service_role_key}"
        attempts = _RESPONSE_LOSS_REPLAY_ATTEMPTS if name in _RESPONSE_LOSS_SAFE_RPCS else 1
        response: httpx.Response | None = None
        for attempt in range(attempts):
            try:
                response = await self._client.post(url, headers=headers, json=payload)
                break
            except httpx.TransportError as exc:
                if attempt + 1 == attempts:
                    raise UsageOutboxError("supabase_transport_failure") from exc
                await self._sleep(_RESPONSE_LOSS_REPLAY_DELAY_SECONDS)
        if response is None:
            raise UsageOutboxError("supabase_transport_failure")
        if response.is_error:
            # PostgREST represents a PL/pgSQL RAISE EXCEPTION as P0001. Only
            # recognize this exact public identifier; never expose arbitrary DB text.
            if response.status_code == 400:
                try:
                    error = response.json()
                except ValueError:
                    error = None
                if (
                    isinstance(error, dict)
                    and error.get("code") == "P0001"
                    and error.get("message") == "serving_usage_lease_lost"
                ):
                    raise ServingUsageLeaseLost("serving_usage_lease_lost")
            raise UsageOutboxError(f"supabase_rpc_{response.status_code}")
        if not response.content:
            return None
        try:
            return response.json()
        except ValueError as exc:
            raise UsageOutboxError("supabase_rpc_invalid_json") from exc

    async def _run_worker(self) -> None:
        # Settlements run as a pipeline: up to `_delivery_concurrency` are in flight at once and
        # free slots are refilled as soon as settlements finish, instead of claiming a batch and
        # waiting for its slowest member before claiming again. Every claimed row still starts
        # immediately (no lease ages while queued here), and no settlement outlives the worker.
        # After a non-transient failure the others run to completion before it is surfaced; on
        # shutdown they are cancelled and awaited, leaving their leases in _active_leases for
        # aclose() to release.
        inflight: set[asyncio.Task[None]] = set()
        try:
            failure = await self._deliver_continuously(inflight)
            if failure is not None:
                await asyncio.gather(*inflight, return_exceptions=True)
                # a non-transient delivery failure is a settlement defect, not a blip. keep it
                # instead of looping forever so the health gate can refuse new chargeable traffic.
                self._background_error = failure
                self._stopping.set()
                self._wake.set()
                self._heartbeat_wake.set()
        finally:
            for task in inflight:
                task.cancel()
            await asyncio.gather(*inflight, return_exceptions=True)

    async def _deliver_continuously(self, inflight: set[asyncio.Task[None]]) -> Exception | None:
        """Claim and settle until stopped; return the first non-transient failure, if any."""
        # start() has just recovered stale generations, so the first sweep is one interval out.
        slots: dict[asyncio.Task[None], int] = {}
        next_recovery_at = self._monotonic() + self._recovery_interval_seconds
        while not self._stopping.is_set():
            self._wake.clear()
            claimed_full = False
            try:
                _raise_first_delivery_failure(inflight)
                if self._monotonic() >= next_recovery_at:
                    next_recovery_at = self._monotonic() + self._recovery_interval_seconds
                    await self.recover_stale_in_progress()
                # a $0 batch reserves one slot per row: any row it leaves is delivered per row, and
                # those deliveries must fit under the same concurrency bound as every other.
                for task in [task for task in slots if task not in inflight]:
                    del slots[task]
                free = self._delivery_concurrency - sum(slots.get(task, 1) for task in inflight)
                if free >= self._claim_threshold:
                    claimed = await self._claim(free)
                    # the training agent's $0 rows settle in one RPC; the rest per row.
                    zero = [
                        row
                        for row in claimed
                        if self._batch_zero_settlement and settles_at_zero(row)
                    ]
                    zero_ids = {row["id"] for row in zero}
                    settlements = [
                        (self._deliver(row), 1) for row in claimed if row["id"] not in zero_ids
                    ]
                    if zero:
                        settlements.append((self._settle_at_zero(zero), len(zero)))
                    for settlement, weight in settlements:
                        task = asyncio.create_task(settlement)
                        task.add_done_callback(self._on_delivery_done)
                        inflight.add(task)
                        slots[task] = weight
                    claimed_full = len(claimed) == free
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if not _is_transient_rpc_error(exc):
                    return exc
                # back off claiming after a transient failure; settlements in flight continue.
                await self._sleep(self._poll_seconds)
            if self._stopping.is_set():
                break
            if claimed_full:
                # a full claim means more work is likely waiting; refill without sleeping.
                continue
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._wake.wait(), timeout=self._poll_seconds)
        return None

    def _on_delivery_done(self, _task: asyncio.Task[None]) -> None:
        self._wake.set()

    async def _run_heartbeat_worker(self) -> None:
        next_heartbeat_at: float | None = None
        while not self._stopping.is_set():
            self._heartbeat_wake.clear()
            heartbeat_seconds = self._heartbeat_seconds
            if not self._active_generations or heartbeat_seconds is None:
                next_heartbeat_at = None
                await self._heartbeat_wake.wait()
                continue
            if next_heartbeat_at is None:
                next_heartbeat_at = self._monotonic() + heartbeat_seconds
            remaining = next_heartbeat_at - self._monotonic()
            if remaining > 0:
                async with asyncio.TaskGroup() as group:
                    wake = group.create_task(self._heartbeat_wake.wait())
                    delay = group.create_task(self._sleep(remaining))
                    done, pending = await asyncio.wait(
                        {wake, delay}, return_when=asyncio.FIRST_COMPLETED
                    )
                    for task in pending:
                        task.cancel()
                if wake in done and delay not in done:
                    continue
            try:
                await self._heartbeat_active_generations_with_retry()
                next_heartbeat_at = self._monotonic() + heartbeat_seconds
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._background_error = exc
                self._stopping.set()
                self._wake.set()
                return

    async def _heartbeat_active_generations_with_retry(self) -> None:
        while self._active_generations:
            try:
                await self._heartbeat_active_generations()
                return
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if not _is_transient_rpc_error(exc):
                    raise
                active_deadlines = [
                    deadline
                    for request_id, deadline in self._generation_lease_deadlines.items()
                    if request_id in self._active_generations
                ]
                if not active_deadlines:
                    return
                remaining = min(active_deadlines) - self._monotonic()
                if remaining <= 0:
                    raise UsageOutboxError("generation_heartbeat_lease_expired") from exc
                retry_delay = min(float(self._heartbeat_seconds or 1), remaining)
                await self._sleep(retry_delay)

    async def _heartbeat_active_generations(self) -> None:
        request_ids = sorted(self._active_generations)
        for offset in range(0, len(request_ids), _HEARTBEAT_BATCH_SIZE):
            batch = request_ids[offset : offset + _HEARTBEAT_BATCH_SIZE]
            renewal_started_at = self._monotonic()
            result = await self._rpc(
                "heartbeat_serving_generation",
                {
                    "p_generation_owner_id": self._generation_owner_id,
                    "p_generation_owner_epoch": str(self._generation_owner_epoch),
                    "p_request_ids": batch,
                },
            )
            renewed: set[str] = set()
            for row in result or []:
                if not isinstance(row, dict) or not row.get("request_id"):
                    continue
                request_id = str(row["request_id"])
                renewed.add(request_id)
                expires_at = row.get("generation_lease_expires_at")
                if request_id in self._active_generations and expires_at is not None:
                    # the server's absolute expiry is validated but not stored: comparing it to a
                    # local wall clock is what the skew this fix removes would corrupt. the lease
                    # length is fixed for the outbox, so the renewal is dated from the monotonic
                    # instant the request left here, which is the earliest the server could have
                    # started counting.
                    parse_datetime(expires_at)
                    if self._generation_lease_seconds is not None:
                        self._generation_lease_deadlines[request_id] = (
                            renewal_started_at + self._generation_lease_seconds
                        )
            missing = (
                (set(batch) - renewed) & self._active_generations
            ) - self._terminal_generations
            if missing:
                self._active_generations.difference_update(missing)
                for request_id in missing:
                    self._generation_lease_deadlines.pop(request_id, None)
                raise UsageOutboxError("generation_heartbeat_lease_lost")

    async def _claim(self, limit: int) -> list[dict[str, Any]]:
        payload: dict[str, Any] = {
            "p_worker_id": self._worker_id,
            "p_limit": limit,
            "p_lease_seconds": self._lease_seconds,
        }
        data: Any = None
        if self._release_claims:
            try:
                data = await self._rpc(
                    _RELEASE_CLAIM_RPC,
                    {
                        **payload,
                        "p_serving_deployment_id": self._settings.deployment_id,
                        "p_serving_release": self._settings.deployment_sha,
                    },
                )
            except UsageOutboxError as exc:
                if str(exc) != "supabase_rpc_404":
                    raise
                self._release_claims = False
        if not self._release_claims:
            data = await self._rpc(_GLOBAL_CLAIM_RPC, payload)
        if not isinstance(data, list) or len(data) > limit:
            raise UsageOutboxError("usage_claim_invalid")
        rows = [dict(row) for row in data if isinstance(row, dict)]
        if len(rows) != len(data):
            raise UsageOutboxError("usage_claim_invalid")
        for row in rows:
            outbox_id = row.get("id")
            if not isinstance(outbox_id, str) or not outbox_id:
                raise UsageOutboxError("usage_claim_invalid")
            self._active_leases.add(outbox_id)
        return rows

    async def _settle_at_zero(self, rows: list[dict[str, Any]]) -> None:
        """Settle leased $0 rows in one RPC; anything it does not settle is delivered per row.

        The per-row path is the authority for every row this leaves: it releases, retries or
        quarantines exactly as before, so a failed or missing batch RPC never strands a lease.
        """
        requested = {row["id"] for row in rows}
        settled: set[str] = set()
        try:
            data = await self._rpc(
                "settle_nonbilling_serving_usage_batch",
                {"p_worker_id": self._worker_id, "p_outbox_ids": sorted(requested)},
            )
        except UsageOutboxError as exc:
            if str(exc) == "supabase_rpc_404":
                # the database predates the RPC: settle every $0 row per row from now on.
                self._batch_zero_settlement = False
        else:
            for item in data if isinstance(data, list) else []:
                outbox_id = item.get("outbox_id") if isinstance(item, Mapping) else None
                if outbox_id in requested:
                    settled.add(outbox_id)
        self._active_leases.difference_update(settled)
        remaining = [row for row in rows if row["id"] not in settled]
        if remaining:
            await _settle_all([self._deliver(row) for row in remaining])

    async def _deliver(self, row: dict[str, Any]) -> None:
        outbox_id = str(row.get("id") or "")
        request_id = str(row.get("request_id") or "")
        attempt = int(row.get("attempt_count") or 0)
        if not outbox_id or not request_id:
            return
        principal = settlement_principal(row)
        self._active_leases.add(outbox_id)
        body = {
            "outboxId": outbox_id,
            "workerId": self._worker_id,
            "requestId": request_id,
            "trafficPrincipal": principal,
        }
        url = f"{self._settings.backend_url.rstrip('/')}/api/billing/serving-usage/durable"
        try:
            response = await self._client.post(
                url,
                headers={"Authorization": f"Bearer {self._settings.internal_key}"},
                json=body,
            )
        except httpx.TransportError:
            await self._retry_or_quarantine(outbox_id, attempt, "transport")
            return
        status = response.status_code
        if status == 409 and _settlement_lease_lost(response):
            # Another worker, expiry or shutdown owns this transition. Do not
            # quarantine an immutable event because this delivery lost its lease.
            # The database will reclaim pending/expired work idempotently.
            self._active_leases.discard(outbox_id)
            return
        if status in {408, 429} or status >= 500:
            await self._retry_or_quarantine(outbox_id, attempt, f"http_{status}")
            return
        if 400 <= status < 500:
            await self._quarantine(outbox_id, f"permanent_http_{status}")
            return
        try:
            result = response.json()
            if not isinstance(result, Mapping):
                raise TypeError
            for field in ("exactCostMicroUsd", "billedCents"):
                if type(result[field]) is not int or result[field] < 0:
                    raise ValueError("invalid settlement amount")
            if type(result.get("replay", False)) is not bool:
                raise ValueError("invalid settlement replay flag")
            ack = {
                "usage_id": result.get("usageId"),
                "ledger_id": result.get("ledgerId"),
                "price_version": result["priceVersion"],
                "exact_cost_micro_usd": result["exactCostMicroUsd"],
                "billed_cents": result["billedCents"],
                "replay": result.get("replay", False),
            }
        except (KeyError, TypeError, ValueError):
            await self._quarantine(outbox_id, "invalid_settlement_response")
            return
        await self._rpc(
            "acknowledge_serving_usage_delivered",
            {
                "p_outbox_id": outbox_id,
                "p_worker_id": self._worker_id,
                "p_result": ack,
            },
        )
        self._active_leases.discard(outbox_id)

    async def _retry_or_quarantine(self, outbox_id: str, attempt: int, error_code: str) -> None:
        if attempt >= self._max_attempts:
            await self._quarantine(outbox_id, "delivery_attempts_exhausted")
            return
        base = min(2.0 ** max(0, attempt - 1), 300.0)
        delay = base + self._jitter(outbox_id, attempt, base)
        retry_at = self._clock() + timedelta(seconds=delay)
        await self._rpc(
            "reschedule_serving_usage",
            {
                "p_outbox_id": outbox_id,
                "p_worker_id": self._worker_id,
                "p_retry_at": retry_at.isoformat(),
                "p_error_code": error_code[:200],
            },
        )
        self._active_leases.discard(outbox_id)

    async def _quarantine(self, outbox_id: str, reason: str) -> None:
        await self._rpc(
            "quarantine_serving_usage",
            {
                "p_outbox_id": outbox_id,
                "p_worker_id": self._worker_id,
                "p_reason": reason[:500],
            },
        )
        self._active_leases.discard(outbox_id)

    async def aclose(self) -> None:
        self._stopping.set()
        self._wake.set()
        self._heartbeat_wake.set()
        errors: list[BaseException] = []
        workers = [task for task in (self._worker, self._heartbeat_worker) if task is not None]
        for worker in workers:
            worker.cancel()
        if workers:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*workers, return_exceptions=True),
                    timeout=_CLEANUP_TIMEOUT_SECONDS,
                )
            except BaseException as exc:
                errors.append(exc)
        self._worker = None
        self._heartbeat_worker = None

        if self._active_generations:
            try:
                await asyncio.wait_for(
                    self._rpc(
                        "fail_serving_generation_session",
                        {
                            "p_generation_owner_id": self._generation_owner_id,
                            "p_generation_owner_epoch": str(self._generation_owner_epoch),
                        },
                    ),
                    timeout=_CLEANUP_TIMEOUT_SECONDS,
                )
            except BaseException as exc:
                errors.append(exc)
            else:
                self._active_generations.clear()
                self._generation_lease_deadlines.clear()

        for outbox_id in tuple(self._active_leases):
            try:
                await asyncio.wait_for(
                    self._rpc(
                        "reschedule_serving_usage",
                        {
                            "p_outbox_id": outbox_id,
                            "p_worker_id": self._worker_id,
                            "p_retry_at": self._clock().isoformat(),
                            "p_error_code": "worker_shutdown",
                        },
                    ),
                    timeout=_CLEANUP_TIMEOUT_SECONDS,
                )
            except ServingUsageLeaseLost:
                # Expiry or settlement may win the race with shutdown. We no
                # longer own this row; leave the durable state to its owner.
                self._active_leases.discard(outbox_id)
            except BaseException as exc:
                errors.append(exc)
            else:
                self._active_leases.discard(outbox_id)

        if self._owns_client:
            try:
                await asyncio.wait_for(self._client.aclose(), timeout=_CLEANUP_TIMEOUT_SECONDS)
            except BaseException as exc:
                errors.append(exc)
        if self._background_error is not None:
            errors.append(self._background_error)
        if errors:
            raise UsageOutboxError("usage_outbox_shutdown_failed") from errors[0]


def hosted_usage_outbox(settings: Settings, environ: Mapping[str, str]) -> DurableUsageOutbox:
    """One router container's outbox: a unique drainer identity and the configured concurrency.

    An unset concurrency is the built-in default; a malformed one fails the router boot (and so the
    candidate's promotion) instead of silently draining at some other rate.
    """
    return DurableUsageOutbox(
        settings,
        worker_id=f"serving-{settings.deployment_id}-{os.getpid()}-{uuid.uuid4().hex}",
        delivery_concurrency=delivery_concurrency_from_env(environ),
    )


def _settlement_lease_lost(response: httpx.Response) -> bool:
    try:
        body = response.json()
        return body.get("detail", {}).get("code") == "serving_usage_lease_lost"
    except (ValueError, AttributeError):
        return False


def _is_transient_rpc_error(exc: BaseException) -> bool:
    return isinstance(exc, UsageOutboxError) and is_transient_rpc_code(str(exc))


async def _settle_all(settlements: list[Coroutine[Any, Any, None]]) -> None:
    """Run settlements to completion, then raise the first failure (non-transient first).

    No settlement outlives the caller: a failure lets its siblings finish, and cancellation cancels
    and awaits every one before propagating, so the worker never releases a lease or closes the
    client under a delivery it no longer tracks.
    """
    tasks = [asyncio.create_task(settlement) for settlement in settlements]
    try:
        await asyncio.wait(tasks)
    except asyncio.CancelledError:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    failures = [task.exception() for task in tasks if not task.cancelled() and task.exception()]
    for failure in failures:
        if not _is_transient_rpc_error(failure):
            raise failure
    if failures:
        raise failures[0]


def _raise_first_delivery_failure(inflight: set[asyncio.Task[None]]) -> None:
    """Forget finished settlements; raise a non-transient failure first, else a transient one.

    A non-transient failure is raised as soon as it is seen and leaves the remaining finished
    tasks in ``inflight`` for the caller's final gather to collect.
    """
    transient: BaseException | None = None
    for task in [task for task in inflight if task.done()]:
        inflight.discard(task)
        if task.cancelled():
            continue
        failure = task.exception()
        if failure is None:
            continue
        if not _is_transient_rpc_error(failure):
            raise failure
        transient = transient or failure
    if transient is not None:
        raise transient
