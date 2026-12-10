"""shared rent-a-box instance polling and terminal-artifact handling.

provider-specific status, markers, costs, and messages live in ``InstancePollAdapter``. every timeout,
dead-host, stall, or status-outage path performs a bounded artifact reread so transient read failures
cannot turn completed work into a retry.

reference ``time`` as a module attribute so provider poll tests patch the shared fake clock.
"""

from __future__ import annotations

import contextlib
import math
import time
from collections.abc import Callable
from dataclasses import dataclass

from flash._internal.background import checkpoint, pause
from flash.providers._lifecycle.instances.poll import (
    BOOT_LOG_ABSENT_POLLS,
    BOOT_PROGRESS_BYTES_STEP,
    BOOT_PROGRESS_FRESH_S,
    BOOT_PROGRESS_MAX_S,
    BOOT_PROGRESS_READ_S,
    FIRST_LIVENESS_OBSERVED_FLOOR_S,
    PollErrorTracker,
    heartbeat_progress_ts,
    is_training_heartbeat,
    make_say,
    surface_heartbeat,
)
from flash.providers._lifecycle.instances.startup import (
    StartupTracker,
    persisted_worker_start,
    run_cancel_requested,
)
from flash.providers._lifecycle.instances.terminal_artifacts import (
    INVALID_MARKER_DETAIL,
    AttemptIdentity,
    ProbeBudget,
    TerminalKind,
    read_within,
    resolve_terminal_artifacts,
)
from flash.providers._lifecycle.net.deadline import (
    remaining_seconds,
    require_deadline_at,
)
from flash.providers.artifacts.channel import (
    TextArtifactReader,
    current_worker_heartbeat,
    with_worker_cause,
)
from flash.providers.core.base import PollResult

# training stall window = max(stall_after_s, factor x longest staged-heartbeat gap), at most
# TRAINING_STALL_MAX_FACTOR x stall_after_s (4500 s with the 1500 s default).
TRAINING_STALL_GAP_FACTOR = 2.0
TRAINING_STALL_MAX_FACTOR = 3.0

# a strict success marker and its metrics.json are separate artifacts; transient reads can fail.
# re-read metrics before falling back to the infra-retryable poll_error so marker-authorized
# success is not hard-failed on a transient read gap.
_METRICS_AFTER_SUCCESS_RETRIES = 6
_METRICS_AFTER_SUCCESS_WAIT_S = 5.0

# any boundary exit can race terminal-artifact publication. re-read
# terminal artifacts before classifying the exit so a completed seed is not retried against its work.
# distinguishes "caller passed no read deadline" from an explicit ``None`` (unbounded read). the
# closures this replaced bound ``absolute_deadline`` as a default at definition time; a method cannot,
# so the sentinel restores that exact behavior.
_UNSET_DEADLINE = object()

_TERMINAL_REREAD_RETRIES = 6
_TERMINAL_REREAD_WAIT_S = 5.0


def _reread_budget(cutoff_at: float | None) -> ProbeBudget:
    """The give-up-path reread window, read from the module constants tests patch."""
    return ProbeBudget(
        tries=_TERMINAL_REREAD_RETRIES,
        wait_s=_TERMINAL_REREAD_WAIT_S,
        cutoff_at=cutoff_at,
    )


def _worker_failure(retriable: bool, heartbeat: dict | None) -> str:
    """The failure a worker-reported error maps to: retriable, a CUDA OOM, or a job failure.

    The worker stamps ``oom`` on its error heartbeat (``_worker_failure_flags``); dropping it in the
    Modal migration (#1406) failed every CUDA OOM as a job error instead of retrying it larger.
    """
    if retriable:
        return "worker_retriable"
    if heartbeat is not None and heartbeat.get("oom") is True:
        return "oom"
    return "job_failed"


@dataclass
class InstancePollAdapter:
    """Provider operations and artifact readers used by the sandbox supervisor."""

    instance_id: object
    run_id: str
    current_attempt: int
    launch_ts: float

    # Terminal-artifact readers, built from the monkeypatchable ``make_artifact_text_reader``.
    done_reader: TextArtifactReader
    marker_reader: TextArtifactReader
    metrics_reader: TextArtifactReader

    # Instance status fetch + classification.
    fetch_instance: Callable[[], dict | None]  # resolves the api's get_instance at call time
    poll_error_exceptions: tuple  # transient fetch errors: count against the budget, keep polling
    status_field: str
    running_status: str
    dead_states: frozenset  # states meaning "the box is gone / won't progress"
    missing_dead_threshold: int

    # Liveness + failure evidence.
    early_liveness_alive: Callable[[], bool]
    read_current_error: Callable[
        [], str | None
    ]  # THIS attempt's error_<phase>_attempt<N>.txt, force-read

    # Provider-specific stamping + human detail (KEEP per-provider — billing basis + wording differ).
    stamp_cost_and_notes: Callable[..., None]  # (metrics, *, end_ts, launch_ts) -> None
    failure_detail: Callable[[dict | None], str]  # (marker) -> best root-cause detail
    load_timeout_detail: Callable[[str, float], str]  # (status, elapsed_s) -> str
    first_liveness_detail: Callable[[float, float], str]  # (elapsed_s, first_liveness_s) -> str
    load_timeout_failure: str = "stalled"
    # A running VM whose worker never showed liveness; VM providers retry it like a boot timeout.
    first_liveness_failure: str = "stalled"
    # Spot: a host shutdown signal (the provider stopping a preemptible VM) is a preemption, so it
    # gets the budget-free requeue rather than spending the infrastructure retry budget.
    signal_interruption_is_preemption: bool = False
    # Host-side boot progress before the worker exists ({"stage", "disk_used", "reason"}), or None
    # when the provider's launcher reports none. A moving image pull extends the first-liveness window
    # (up to BOOT_PROGRESS_MAX_S); a reported launcher failure ends the attempt at once.
    boot_progress: Callable[[], dict | None] | None = None


# Written by bootstrap.WorkerInterrupted when a host shutdown signal stops the worker.
SIGNAL_INTERRUPTION = "worker interrupted by signal"


class _TerminalArtifacts:
    """Reads Azure terminal artifacts (marker, done, metrics) and classifies them into a ``PollResult``.

    Groups the reads that every give-up path shares. ``last_hb_key`` and ``deferred_deadline_failure``
    live here because the give-up paths mutate them across calls, exactly as the closures they replace
    did through ``nonlocal``.
    """

    def __init__(self, adapter, *, say, heartbeat_reader, launch_ts, absolute_deadline):
        self._adapter = adapter
        self._say = say
        self._heartbeat_reader = heartbeat_reader
        self._launch_ts = launch_ts
        self._absolute_deadline = absolute_deadline
        self.last_hb_key = None
        self.deferred_deadline_failure: PollResult | None = None

    def _read_artifact(
        self, reader: TextArtifactReader, *, force: bool, read_deadline_at: float | None
    ) -> str | None:
        return reader(
            force=force,
            deadline_at=read_deadline_at,
        )

    def _done_is_fresh(self, content: str) -> bool:
        # done carries only a finite completion timestamp bound to this attempt and deadline.
        try:
            ts = float(content.strip())
        except (AttributeError, TypeError, ValueError):
            return False
        now = time.time()
        return bool(
            math.isfinite(ts)
            and math.isfinite(now)
            and ts > self._launch_ts - 120.0
            and ts <= now + 120.0
            and (self._absolute_deadline is None or ts <= self._absolute_deadline)
        )

    def _succeed(
        self, marker: dict, metrics: dict, *, read_deadline_at: float | None
    ) -> PollResult:
        """Stamp a marker-authorized success with the best completion timestamp available.

        A strict ok marker authorizes completion even if DONE is stale or absent, so DONE only
        refines the wall note. Adopt a timestamp only inside [launch, now].
        """
        d = self._read_artifact(
            self._adapter.done_reader,
            force=True,
            read_deadline_at=read_deadline_at,
        )
        hint = d if (d is not None and self._done_is_fresh(d)) else marker["ts"]
        end_ts = time.time()
        with contextlib.suppress(TypeError, ValueError):
            ts = float(hint)
            if self._launch_ts <= ts <= end_ts:
                end_ts = ts
        self._adapter.stamp_cost_and_notes(metrics, end_ts=end_ts, launch_ts=self._launch_ts)
        return PollResult(True, metrics=metrics)

    def _fail_from_marker(self, marker: dict) -> PollResult:
        # a real worker error fails fast unless flagged retriable in the marker or the worker heartbeat.
        # gate the heartbeat flag to this attempt so a stale prior-attempt flag cannot trigger a retry.
        if (
            self._adapter.signal_interruption_is_preemption
            and marker["retriable"]
            and SIGNAL_INTERRUPTION in str(marker.get("error") or "")
        ):
            # A gracefully stopped Spot VM delivers SIGTERM before it disappears; that worker
            # still writes a retriable marker. Treat it like the silent case: preemption.
            return PollResult(
                False, failure="job_preempted", detail=self._adapter.failure_detail(marker)
            )
        heartbeat = current_worker_heartbeat(
            self._heartbeat_reader,
            launch_ts=self._launch_ts,
            current_attempt=self._adapter.current_attempt,
        )
        retriable = marker["retriable"] or (
            heartbeat is not None and heartbeat.get("retriable") is True
        )
        return PollResult(
            False,
            # A worker-flagged transient fault is retried on the same shape (see retry_decision);
            # a vanished instance is preemption and keeps its own policy below. A CUDA OOM the
            # worker flagged retries on a strictly larger GPU.
            failure=_worker_failure(retriable, heartbeat),
            detail=with_worker_cause(self._adapter.failure_detail(marker), heartbeat),
        )

    def result(
        self,
        force: bool = True,
        *,
        read_deadline_at: float | None = _UNSET_DEADLINE,
        defer_deadline_failure: bool = False,
    ) -> PollResult | None:
        # the strict attempt marker is the sole terminal authority. done may help timestamp a
        # marker-authorized success, but it cannot complete a run by itself.
        if read_deadline_at is _UNSET_DEADLINE:
            read_deadline_at = self._absolute_deadline
        resolution = resolve_terminal_artifacts(
            AttemptIdentity(
                run_id=self._adapter.run_id,
                attempt=self._adapter.current_attempt,
                launch_floor=self._adapter.launch_ts,
            ),
            read_marker=lambda: self._read_artifact(
                self._adapter.marker_reader,
                force=force,
                read_deadline_at=read_deadline_at,
            ),
            read_metrics=lambda: self._read_artifact(
                self._adapter.metrics_reader,
                force=True,
                read_deadline_at=read_deadline_at,
            ),
            budget=ProbeBudget(
                tries=_METRICS_AFTER_SUCCESS_RETRIES,
                wait_s=_METRICS_AFTER_SUCCESS_WAIT_S,
                cutoff_at=read_deadline_at,
            ),
            say=self._say,
            metrics_message=(
                "DONE seen but metrics.json not visible yet; retrying the artifact read"
            ),
        )
        if resolution.kind is TerminalKind.ABSENT:
            return None
        if resolution.kind is TerminalKind.UNVERIFIABLE:
            return PollResult(False, failure="job_failed", detail=INVALID_MARKER_DETAIL)
        if resolution.kind is TerminalKind.SUCCESS:
            return self._succeed(
                resolution.marker,
                resolution.metrics,
                read_deadline_at=read_deadline_at,
            )
        if resolution.kind is TerminalKind.PENDING:
            # the strict success marker has authorized completion, so unreadable metrics are a
            # transient artifact read gap, not a worker error. return the infra-retryable poll_error so the
            # run gets its bounded infra budget instead of a hard terminal failure.
            return PollResult(
                False,
                failure="poll_error",
                detail=(
                    "DONE with unparseable metrics.json (transient artifact read)"
                    if resolution.metrics_unparseable
                    else "DONE without metrics.json (transient artifact read)"
                ),
            )
        marker = resolution.marker
        failure = self._fail_from_marker(marker)
        # the watchdog marker can race a successful final marker or lagging done upload. only the
        # deadline exit defers it; every other failure marker still terminates immediately.
        if defer_deadline_failure and marker["error"].startswith("run wall deadline exceeded"):
            self.deferred_deadline_failure = failure
            return None
        return failure

    def surface_final_heartbeat(self) -> None:
        # persist the latest metrics before any terminal give-up so `flash runs log -f` still shows the final
        # per-step metrics for runs that end via deadline / dead-host / poll-outage / stall, not only the
        # per-iteration terminal path below. deadline_at=None reads heartbeats already committed at the
        # boundary even though this runs past the compute deadline; capturing the returned key stops a
        # repeat (pre- vs post-reread) call from surfacing the same heartbeat twice.
        self.last_hb_key, _ = surface_heartbeat(self._forced_reader(), self.last_hb_key, self._say)

    def _forced_reader(self):
        if self._heartbeat_reader is None:
            return None
        return lambda: self._heartbeat_reader(force=True, deadline_at=None)

    def reread_before_giving_up(self, message: str) -> PollResult | None:
        """Bounded terminal reread shared by the dead-host, poll-outage, and stall give-up paths."""
        terminal = read_within(
            self.result,
            _reread_budget(self._absolute_deadline),
            say=self._say,
            message=message,
        )
        if terminal is not None:
            self.surface_final_heartbeat()
        return terminal

    def deadline_unless_terminal(self) -> PollResult:
        # the run deadline stops worker compute, not bounded observation of artifacts already committed
        # at the boundary. share one fixed reread budget across terminal and metrics visibility lag.
        self.deferred_deadline_failure = None
        self.surface_final_heartbeat()
        read_deadline = time.time() + (_TERMINAL_REREAD_RETRIES * _TERMINAL_REREAD_WAIT_S)
        terminal = read_within(
            lambda: self.result(
                read_deadline_at=read_deadline,
                defer_deadline_failure=True,
            ),
            _reread_budget(read_deadline),
            say=self._say,
            message="deadline reached; waiting for terminal DONE/marker artifacts before stalled",
        )
        if terminal is not None:
            self.surface_final_heartbeat()
            return terminal
        if self.deferred_deadline_failure is not None:
            return self.deferred_deadline_failure
        return PollResult(False, failure="stalled", detail="client-side deadline exceeded")

    def stalled_unless_terminal(self, detail: str, failure: str = "stalled") -> PollResult:
        # A stall exit still checks for terminal artifacts — the worker may have finished right at the
        # boundary. Use the BOUNDED read (like the deadline / dead-host / poll-error paths) so a fresh
        # DONE/marker not yet published or readable isn't missed and mis-classified stalled
        # (which would fail a max_retries=0 run that actually completed, or rent a second box for the seed).
        self.surface_final_heartbeat()
        terminal = self.reread_before_giving_up(
            "stall boundary; waiting for terminal DONE/marker artifacts before stalled"
        )
        if terminal is not None:
            return terminal
        return PollResult(False, failure=failure, detail=detail)


@dataclass(frozen=True)
class _PollContext:
    adapter: InstancePollAdapter
    say: Callable[[str], None]
    interval_s: float
    setup_grace_s: float
    stall_after_s: float
    first_liveness_s: float
    load_timeout_s: float
    absolute_deadline: float | None
    heartbeat_reader: Callable | None
    artifacts: _TerminalArtifacts
    terminal_artifact_result: Callable[..., PollResult | None]
    deadline_unless_terminal: Callable[[], PollResult]
    stalled_unless_terminal: Callable[..., PollResult]
    surface_final_heartbeat: Callable[[], None]
    reread_before_giving_up: Callable[[str], PollResult | None]


@dataclass
class _PollState:
    last_status: str | None
    last_progress: float
    became_running: bool
    running_since: float
    observed_running_since: float | None
    seen_training_hb: bool
    seen_fresh_hb: bool
    liveness_seen: bool
    liveness_absent_polls: int
    missing_streak: int
    boot_progress_key: tuple | None = None
    boot_progress_changed_at: float | None = None
    boot_progress_read_at: float | None = None
    boot_progress_record: dict | None = None
    boot_extension_announced: bool = False
    # staged training heartbeats this session: the longest gap between two of them scales the
    # training stall window to the run's own cadence (see _training_stall_limit).
    last_training_hb_ts: float | None = None
    longest_training_gap: float = 0.0


def _build_poll_context(
    adapter: InstancePollAdapter,
    *,
    log,
    interval_s: float,
    heartbeat_reader,
    setup_grace_s: float,
    stall_after_s: float,
    first_liveness_s: float,
    load_timeout_s: float,
    deadline_at: float | None,
) -> _PollContext:
    """validate fixed inputs and bind the terminal-artifact operations for one poll call."""
    say = make_say(log)
    launch_ts = adapter.launch_ts
    if (
        isinstance(launch_ts, bool)
        or not isinstance(launch_ts, (int, float))
        or not math.isfinite(launch_ts)
        or launch_ts <= 0
    ):
        raise ValueError("persisted instance launch timestamp is invalid")
    absolute_deadline = require_deadline_at(deadline_at) if deadline_at is not None else None
    artifacts = _TerminalArtifacts(
        adapter,
        say=say,
        heartbeat_reader=heartbeat_reader,
        launch_ts=launch_ts,
        absolute_deadline=absolute_deadline,
    )
    return _PollContext(
        adapter=adapter,
        say=say,
        interval_s=interval_s,
        setup_grace_s=setup_grace_s,
        stall_after_s=stall_after_s,
        first_liveness_s=first_liveness_s,
        load_timeout_s=load_timeout_s,
        absolute_deadline=absolute_deadline,
        heartbeat_reader=heartbeat_reader,
        artifacts=artifacts,
        terminal_artifact_result=artifacts.result,
        deadline_unless_terminal=artifacts.deadline_unless_terminal,
        stalled_unless_terminal=artifacts.stalled_unless_terminal,
        surface_final_heartbeat=artifacts.surface_final_heartbeat,
        reread_before_giving_up=artifacts.reread_before_giving_up,
    )


def _initial_poll_state(ctx: _PollContext) -> _PollState:
    """seed mutable clocks and liveness evidence from the persisted launch."""
    # Seed the load/stall clocks from LAUNCH, not this poll's start: a delayed reattach has been billing
    # since launch, so a still-loading box that already blew load_timeout_s fails over now.
    start = ctx.adapter.launch_ts
    # Anchored to launch so a reattach already-running measures first-liveness from the original launch.
    running_since = start
    # ...unless an earlier poll of this attempt saw the VM reach running. grep-astra flash-1795127872
    # (2026-11-19): a Spot VM ran from 23:44 after a 29 min boot; the plane that reattached it after a
    # rollover dated setup from the 23:14 launch and failed it at 00:05, 21 min into its start.
    seen_running = persisted_worker_start(ctx.adapter.run_id, ctx.adapter.current_attempt)
    if seen_running is not None and start <= seen_running <= time.time():
        running_since = seen_running
    # Wall-clock THIS session first saw it running (set once) — "how long WE have watched it", so a
    # reattach doesn't fast-fail a box that just came up.
    observed_running_since = None
    # Any FRESH heartbeat from this attempt proves the worker started -> clears the first-liveness
    # deadline (distinct from seen_training_hb, which gates the tighter training window).
    seen_fresh_hb = False
    # A positive early-liveness signal (non-empty container log / present boot.log) proves the bootstrap
    # is alive on a slow cold start (pip/code fetch can outlast first_liveness_s before the first
    # heartbeat), so we don't fast-fail a healthy box. Require silence across BOOT_LOG_ABSENT_POLLS so a
    # log-API blip can't burn a retry.
    liveness_seen = False
    liveness_absent_polls = 0
    return _PollState(
        last_status=None,
        last_progress=running_since,
        became_running=False,
        running_since=running_since,
        observed_running_since=observed_running_since,
        seen_training_hb=False,
        seen_fresh_hb=seen_fresh_hb,
        liveness_seen=liveness_seen,
        liveness_absent_polls=liveness_absent_polls,
        missing_streak=0,
    )


def _classify_deadline(ctx: _PollContext, _state: _PollState) -> PollResult | None:
    """decide whether the absolute run deadline ends polling on this boundary."""
    if ctx.absolute_deadline is not None and time.time() >= ctx.absolute_deadline:
        return ctx.deadline_unless_terminal()
    return None


def _classify_poll_error(
    ctx: _PollContext,
    _state: _PollState,
    poll_errors: PollErrorTracker,
    error: Exception,
) -> PollResult | None:
    """decide whether repeated provider read failures exhaust the poll budget."""
    # A transient status-fetch failure (api error, or a malformed 200 body that surfaces as a
    # decode / incomplete-read error rather than the api's own error type): count it against the
    # budget and keep polling — a read blip must not look like a gone instance.
    if not poll_errors.record(error, deadline_at=ctx.absolute_deadline):
        return None
    ctx.surface_final_heartbeat()
    # the status endpoint can fail while the worker publishes its artifacts. perform the same
    # bounded terminal-artifact reread used by deadline/dead-host paths so visibility lag
    # cannot relaunch completed work and double-bill it.
    terminal = ctx.reread_before_giving_up(
        "status-poll outage; waiting for terminal DONE/marker artifacts before poll_error"
    )
    if terminal is not None:
        return terminal
    return PollResult(
        False,
        failure="poll_error",
        detail="provider status polling failed repeatedly",
    )


def _classify_cancelled(ctx: _PollContext) -> PollResult | None:
    """end supervision on a user cancel before its teardown can read as host loss or preemption."""
    # the cancel persists `cancelled` before it tears the instance down, so a status read that
    # already shows the box stopping is always seen after this flag. without the check the poll would
    # log the teardown as the instance going away (`preempting`, `instance gone`) and the run would
    # look preempted when the user stopped it.
    if not run_cancel_requested(ctx.adapter.run_id):
        return None
    ctx.say(
        f"run cancelled by user request; instance {ctx.adapter.instance_id} is being torn down by "
        "the cancel (this is not a spot preemption); supervision stops here"
    )
    return PollResult(False, failure="job_failed", detail="cancelled by user request")


def _update_instance_state(
    ctx: _PollContext,
    state: _PollState,
    inst: dict | None,
) -> str:
    """record one provider status observation and return its normalized state."""
    # The instance-detail route can transiently answer as if the instance were absent for healthy
    # (and brand-new) boxes. One missing read means nothing — only a sustained streak is a real
    # disappearance.
    state.missing_streak = state.missing_streak + 1 if inst is None else 0

    status = (inst or {}).get(ctx.adapter.status_field) or (
        "missing" if inst is None else "unknown"
    )
    if status != state.last_status:
        ctx.say(f"instance {ctx.adapter.instance_id}: {status}")
        # Count a status TRANSITION as progress, but NOT the first observation (last_status starts
        # None, so the first read always "changes" — crediting it would hand a silent-since-launch
        # worker a fresh setup grace after every restart).
        if state.last_status is not None:
            state.last_progress = time.time()
            if status == ctx.adapter.running_status:
                state.running_since = time.time()  # genuine ->running: start the liveness clock
        state.last_status = status
    if status == ctx.adapter.running_status:
        started = (inst or {}).get("started_ts")
        if type(started) in (int, float) and ctx.adapter.launch_ts <= started <= time.time():
            state.running_since = started
            state.last_progress = max(state.last_progress, started)
        state.became_running = True
        if state.observed_running_since is None:
            state.observed_running_since = time.time()
    return status


def _classify_terminal_artifacts(
    ctx: _PollContext,
    _state: _PollState,
) -> PollResult | None:
    """decide whether this tick exposes an authoritative worker terminal marker."""
    # Per-iteration terminal check: the SAME detector every give-up path uses (force=False — the loop
    # paces its own reads). Folds the DONE and ok/err-marker checks into one call.
    terminal = ctx.terminal_artifact_result(force=False)
    if terminal is not None:
        ctx.surface_final_heartbeat()
    return terminal


def _classify_dead_host(
    ctx: _PollContext,
    state: _PollState,
    status: str,
) -> PollResult | None:
    """decide whether host-loss evidence requires failover or a deterministic failure."""
    # ``unknown`` = "host has no recent heartbeat and won't progress" (host loss) -> dead for fast
    # failover. Gate on ``became_running`` because ``unknown`` is ALSO this driver's no-status
    # fallback during provisioning; only a box that WAS running then goes unknown is genuine loss.
    dead = (
        state.missing_streak >= ctx.adapter.missing_dead_threshold
        or status in ctx.adapter.dead_states
        or (state.became_running and status == "unknown")
    )
    if not dead:
        return None
    ctx.surface_final_heartbeat()
    # The worker may have finished just before the box self-destroyed, with its DONE/marker not
    # yet readable from artifact storage. Re-read terminal artifacts a bounded number of
    # times before concluding loss.
    terminal = ctx.reread_before_giving_up(
        "instance gone; waiting for terminal DONE/marker artifacts before failover"
    )
    if terminal is not None:
        return terminal
    # Dead host, no ok-marker/DONE. Distinguish genuine host LOSS (retry on a fresh host) from a
    # worker that RAN and CRASHED early leaving error_{phase}_attempt<N>.txt (bad env/config/OOM):
    # that is DETERMINISTIC -> fail FAST. A crash the worker flagged retriable still retries.
    err = ctx.adapter.read_current_error()
    # error files are attempt-scoped, so a present file already belongs to this exact handle.
    errored = bool(err and err.strip())
    heartbeat = current_worker_heartbeat(
        ctx.heartbeat_reader,
        launch_ts=ctx.adapter.launch_ts,
        current_attempt=ctx.adapter.current_attempt,
    )
    flagged = heartbeat is not None and heartbeat.get("retriable") is True
    if errored and not flagged:
        failure = _worker_failure(False, heartbeat)
    elif errored or flagged:
        # the worker itself reported a transient fault: retried on the same shape, unlike a host
        # that vanished without a word (preemption), whose policy depends on Spot.
        failure = "worker_retriable"
    else:
        # The launcher shuts the VM down right after reporting a boot failure, so a stopped VM may
        # carry one even if this poller never saw it running: that is a boot stall, not preemption.
        reader = ctx.adapter.boot_progress
        detail = _launcher_failure(reader() if reader else None)
        if detail:
            return PollResult(False, failure=ctx.adapter.first_liveness_failure, detail=detail)
        failure = "job_preempted"
    return PollResult(
        False,
        failure=failure,
        detail=with_worker_cause(ctx.adapter.failure_detail(None), heartbeat),
    )


def _process_heartbeat(ctx: _PollContext, state: _PollState) -> None:
    """surface one heartbeat and advance only the clocks its evidence supports."""
    # keep the payload surface_heartbeat read: a liveness ping's progress_age_s is evidence too.
    captured: list = []
    reader = None
    if ctx.heartbeat_reader is not None:

        def reader():
            hb = ctx.heartbeat_reader()
            captured.append(hb)
            return hb

    new_key, stage = surface_heartbeat(
        reader,
        ctx.artifacts.last_hb_key,
        ctx.say,
    )
    if new_key != ctx.artifacts.last_hb_key:
        ctx.artifacts.last_hb_key = new_key
        # Credit the heartbeat's OWN ts (clamped to [launch, now]) so a pre-restart-stale heartbeat
        # buys no fresh window. ``fresh`` is False for a leftover prior-attempt heartbeat.
        hb_ts, fresh = heartbeat_progress_ts(
            new_key,
            ctx.adapter.launch_ts,
            ctx.adapter.current_attempt,
        )
        if fresh:
            state.seen_fresh_hb = True
            # Advance the stall clock ONLY on a STAGED heartbeat (stage is not None): a bare liveness
            # ping must not let a wedged worker keep resetting the setup/training stall window.
            # MONOTONIC: never regress on an out-of-order upload.
            if stage is not None:
                state.last_progress = max(state.last_progress, hb_ts)
                # Tighten setup_grace -> stall only once training genuinely begins (the shared helper
                # keeps cold-start pings, incl. the silent step=0 first rollout, under setup grace).
                if is_training_heartbeat(stage, new_key[1]):
                    state.seen_training_hb = True
                    _record_training_gap(state, hb_ts)
            else:
                _credit_liveness_ping(
                    ctx, state, captured[-1] if captured else None, new_key, hb_ts
                )


def _record_training_gap(state: _PollState, hb_ts: float) -> None:
    """Track the longest gap between consecutive staged training heartbeats of this session."""
    if state.last_training_hb_ts is not None and hb_ts > state.last_training_hb_ts:
        state.longest_training_gap = max(
            state.longest_training_gap, hb_ts - state.last_training_hb_ts
        )
    state.last_training_hb_ts = max(state.last_training_hb_ts or hb_ts, hb_ts)


def _credit_liveness_ping(
    ctx: _PollContext, state: _PollState, hb, key: tuple | None, hb_ts: float
) -> None:
    """Credit the worker's own last-progress time carried by a liveness ping.

    A ping reports ``progress_age_s``, the age of the worker's last genuine progress, so
    ``ts - progress_age_s`` is when that progress happened. A wedged worker's age grows with every
    ping, so this never extends its window; it only stops a reattached poll from dating progress
    from VM start when the newest heartbeat is a ping (flash-1796773708 attempt 0 failed 4 s after
    a reattach, ~990 s after its last real progress). A ping whose stage shows a training step also
    proves training began, which only tightens the window from setup grace to the stall limit.
    """
    if not isinstance(hb, dict):
        return
    age = hb.get("progress_age_s")
    if isinstance(age, bool) or not isinstance(age, (int, float)) or not math.isfinite(age):
        return
    if age < 0:
        return
    progress_ts = max(float(ctx.adapter.launch_ts), hb_ts - float(age))
    state.last_progress = max(state.last_progress, min(progress_ts, time.time()))
    if isinstance(key, tuple) and len(key) >= 2 and is_training_heartbeat(key[0], key[1]):
        state.seen_training_hb = True


def _training_stall_limit(ctx: _PollContext, state: _PollState) -> float:
    """The training stall window: the configured limit, widened for runs whose steps are slower.

    A healthy multi-turn run whose environment tool calls are slow can take longer than the flat
    limit between staged heartbeats (flash-1796773708: ~1540 s steps killed at 1500 s). Allow twice
    the longest gap this session has seen, capped so a wedged worker still fails in bounded time.
    """
    widened = TRAINING_STALL_GAP_FACTOR * state.longest_training_gap
    return max(ctx.stall_after_s, min(widened, TRAINING_STALL_MAX_FACTOR * ctx.stall_after_s))


def _classify_load_timeout(
    ctx: _PollContext,
    state: _PollState,
    status: str,
) -> PollResult | None:
    """decide whether a box that never started has exhausted its load window."""
    # a fresh heartbeat proves startup even if the detail api still says loading/unknown, so it
    # disarms load timeout. order matters: this check follows heartbeat processing so a heartbeat
    # arriving exactly at the boundary wins on the same tick. the absolute deadline still caps spend.
    if (
        not state.became_running
        and not state.seen_fresh_hb
        and time.time() - ctx.adapter.launch_ts > ctx.load_timeout_s
    ):
        return PollResult(
            False,
            failure=ctx.adapter.load_timeout_failure,
            detail=ctx.adapter.load_timeout_detail(
                status,
                time.time() - ctx.adapter.launch_ts,
            ),
        )
    return None


def _disk_used(record: dict) -> float | None:
    used = record.get("disk_used")
    return used if type(used) in (int, float) and math.isfinite(used) and used >= 0 else None


def _launcher_failure(record: dict | None) -> str | None:
    """The detail of a boot failure the host launcher reported, or None."""
    if not isinstance(record, dict) or record.get("stage") != "failed":
        return None
    reason = record.get("reason")
    detail = reason if isinstance(reason, str) and reason else "host launcher failed"
    return f"VM launcher reported failure before the worker started: {detail[:200]}"


def _observe_boot_progress(ctx: _PollContext, state: _PollState) -> dict | None:
    """Read the host launcher's progress (rate-limited) and date its last change by OUR clock.

    The host's own timestamp is not trusted (VM clocks drift); a change is credited when this poller
    first sees it, so a stale record cannot keep buying time.
    """
    reader = ctx.adapter.boot_progress
    if reader is None:
        return None
    now = time.time()
    if state.boot_progress_read_at is not None and (
        now - state.boot_progress_read_at < BOOT_PROGRESS_READ_S
    ):
        return state.boot_progress_record
    state.boot_progress_read_at = now
    record = reader()
    if not isinstance(record, dict) or not isinstance(record.get("stage"), str):
        return state.boot_progress_record
    used = _disk_used(record)
    key = (record["stage"], None if used is None else int(used) // BOOT_PROGRESS_BYTES_STEP)
    if key != state.boot_progress_key:
        state.boot_progress_key = key
        state.boot_progress_changed_at = now
    state.boot_progress_record = record
    return record


def _boot_still_progressing(ctx: _PollContext, state: _PollState) -> bool:
    """A VM whose launcher is still visibly moving (e.g. pulling the image) inside the hard cap."""
    if state.boot_progress_changed_at is None:
        return False
    now = time.time()
    if now - state.running_since > BOOT_PROGRESS_MAX_S:
        return False
    if now - state.boot_progress_changed_at > BOOT_PROGRESS_FRESH_S:
        return False
    if not state.boot_extension_announced:
        state.boot_extension_announced = True
        record = state.boot_progress_record
        used = _disk_used(record)
        size = "" if used is None else f"; {used / 2**30:.1f} GiB on the image disk"
        ctx.say(
            f"VM still booting the worker (launcher stage {record['stage']}{size}); keeping it "
            f"past the {int(ctx.first_liveness_s)}s first-liveness window while it makes progress "
            f"(up to {int(BOOT_PROGRESS_MAX_S)}s after running)"
        )
    return True


def _stalled_pull(state: _PollState) -> str | None:
    """The detail of a worker image pull that has stopped moving, or None.

    A pull whose image-disk bytes have not moved for BOOT_PROGRESS_FRESH_S will not finish: fail it
    then rather than at the first-liveness window, so the retry gets a fresh machine sooner.
    """
    record = state.boot_progress_record
    changed_at = state.boot_progress_changed_at
    if not isinstance(record, dict) or record.get("stage") != "pulling_image" or changed_at is None:
        return None
    still = time.time() - changed_at
    if still <= BOOT_PROGRESS_FRESH_S:
        return None
    used = _disk_used(record)
    size = "" if used is None else f", {used / 2**30:.1f} GiB on the image disk"
    return (
        f"worker image pull stalled: no progress for {int(still)}s{size}; "
        "the start stalled on this machine (not a capacity shortage), retrying on a new one"
    )


def _classify_running_stall(
    ctx: _PollContext,
    state: _PollState,
    status: str,
) -> PollResult | None:
    """decide whether a running worker lacks bootstrap or staged progress evidence."""
    if not state.became_running:
        return None
    if not state.seen_fresh_hb and not state.liveness_seen:
        # The launcher said it cannot start the worker (e.g. the image pull failed): waiting out
        # the first-liveness window would only burn the boot slot.
        detail = _launcher_failure(_observe_boot_progress(ctx, state))
        if detail:
            return ctx.stalled_unless_terminal(detail, ctx.adapter.first_liveness_failure)
        detail = _stalled_pull(state)
        # A stale `pulling_image` record is only telemetry: the launcher stops reporting once the
        # pull ends and drops failed uploads, so a finished pull can look stuck. Fail only while the
        # worker's bootstrap shows no life either; latch it when it does.
        if detail and ctx.adapter.early_liveness_alive():
            state.liveness_seen = True
        elif detail:
            return ctx.stalled_unless_terminal(detail, ctx.adapter.first_liveness_failure)
    # after running without a heartbeat, consult early-liveness before declaring a stall: slow
    # installs and fetches can be healthy. latch positive bootstrap evidence; require silence for
    # BOOT_LOG_ABSENT_POLLS and respect the observed-running floor on reattach.
    if (
        not state.seen_fresh_hb
        and not state.liveness_seen
        and time.time() - state.running_since > ctx.first_liveness_s
        and state.observed_running_since is not None
        and time.time() - state.observed_running_since > FIRST_LIVENESS_OBSERVED_FLOOR_S
    ):
        if not ctx.adapter.early_liveness_alive():
            if _boot_still_progressing(ctx, state):
                # The VM is slow, not dead (e.g. a congested image pull): killing it restarts the
                # pull from zero on a new VM after another queue wait and boot.
                state.liveness_absent_polls = 0
            else:
                # A lone absent read can be a transient log-API error -> require BOOT_LOG_ABSENT_POLLS.
                state.liveness_absent_polls += 1
            if state.liveness_absent_polls >= BOOT_LOG_ABSENT_POLLS:
                detail = ctx.adapter.first_liveness_detail(
                    time.time() - state.running_since,
                    ctx.first_liveness_s,
                )
                if state.boot_progress_changed_at is not None:
                    detail += (
                        f"; VM launcher last at stage {state.boot_progress_record['stage']}, "
                        f"no progress for {int(time.time() - state.boot_progress_changed_at)}s"
                    )
                return ctx.stalled_unless_terminal(detail, ctx.adapter.first_liveness_failure)
        else:
            # Bootstrap is producing output -> healthy slow cold start; setup/stall below backstop.
            state.liveness_seen = True
    limit = _training_stall_limit(ctx, state) if state.seen_training_hb else ctx.setup_grace_s
    if time.time() - state.last_progress > limit:
        phase = "training" if state.seen_training_hb else "setup (pre-training)"
        detail = (
            f"no worker progress for {int(time.time() - state.last_progress)}s during "
            f"{phase} (instance status {status}, limit {int(limit)}s)"
        )
        if not state.seen_fresh_hb:
            # The worker never sent a heartbeat (e.g. a worker image pull that never finished):
            # a fault of this machine like a first-liveness stall, not a memory signal, so it gets
            # the provider's boot classification (same-shape retry), never a raised VRAM floor.
            return ctx.stalled_unless_terminal(
                f"{detail}; the worker never sent a heartbeat", ctx.adapter.first_liveness_failure
            )
        return ctx.stalled_unless_terminal(detail)
    return None


def _sleep_until_next_poll(ctx: _PollContext) -> None:
    """sleep for one poll interval without crossing the absolute deadline."""
    delay = ctx.interval_s
    if ctx.absolute_deadline is not None:
        remaining = remaining_seconds(ctx.absolute_deadline)
        if remaining <= 0:
            return
        delay = min(delay, remaining)
    if delay > 0:
        pause(delay)


def poll_instance_job(
    adapter: InstancePollAdapter,
    *,
    log=None,
    interval_s: float = 15.0,
    heartbeat_reader=None,
    setup_grace_s: float,
    stall_after_s: float,
    first_liveness_s: float,
    load_timeout_s: float,
    deadline_at: float | None = None,
) -> PollResult:
    """poll instance status and Azure artifacts to a terminal result.

    completed requires a strict ok marker and metrics. worker markers fail fast; dead hosts, stalls,
    status outages, and unreadable signalled-success metrics remain infrastructure-retryable.
    """
    ctx = _build_poll_context(
        adapter,
        log=log,
        interval_s=interval_s,
        heartbeat_reader=heartbeat_reader,
        setup_grace_s=setup_grace_s,
        stall_after_s=stall_after_s,
        first_liveness_s=first_liveness_s,
        load_timeout_s=load_timeout_s,
        deadline_at=deadline_at,
    )
    poll_errors = PollErrorTracker(ctx.say, interval_s)
    state = _initial_poll_state(ctx)
    startup = StartupTracker(
        run_id=adapter.run_id,
        instance_id=adapter.instance_id,
        attempt=adapter.current_attempt,
        launch_ts=adapter.launch_ts,
        say=ctx.say,
    )

    while True:
        checkpoint()
        result = _classify_deadline(ctx, state)
        if result is not None:
            return result
        try:
            inst = adapter.fetch_instance()
            poll_errors.reset()
        except adapter.poll_error_exceptions as error:
            result = _classify_poll_error(ctx, state, poll_errors, error)
            if result is not None:
                return result
            continue
        result = _classify_deadline(ctx, state)
        if result is not None:
            return result
        result = _classify_cancelled(ctx)
        if result is not None:
            return result
        status = _update_instance_state(ctx, state, inst)
        startup.observe_instance(
            status,
            running=status == adapter.running_status,
            dead=status in adapter.dead_states or status == "missing",
        )
        result = _classify_terminal_artifacts(ctx, state)
        if result is not None:
            return result
        result = _classify_dead_host(ctx, state, status)
        if result is not None:
            return result
        _process_heartbeat(ctx, state)
        startup.observe_heartbeat(ctx.artifacts.last_hb_key)
        result = _classify_load_timeout(ctx, state, status)
        if result is not None:
            return result
        result = _classify_running_stall(ctx, state, status)
        if result is not None:
            return result
        startup.tick()
        _sleep_until_next_poll(ctx)
