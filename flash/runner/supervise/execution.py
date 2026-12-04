"""Supervised attempt submission and retry phases.

Split out of ``flash.runner.supervise.lifecycle`` to keep that module under the file-size limit.
"""

from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass, field

import flash.runner.supervise.recovery as attempt_recovery
from flash._internal.background import checkpoint, pause
from flash.core.spec import JobSpec
from flash.runner.lifecycle.attempts import AttemptLaunchClaim
from flash.runner.supervise.retry_decision import (
    QUOTA_EXHAUSTED_FAILURE,
    SPOT_CAPACITY_EXHAUSTED_FAILURE,
    UNRECONCILED_CREATE_FAILURE,
    FailureObservation,
    _candidate_usable_vram_gb,
    _drop_weight_cache,
    _managed_cache_mounted,
)

# Seconds between Spot requeues after a provider capacity refusal (the price queue polls at 60 s).
SPOT_CAPACITY_REQUEUE_SECONDS = 60.0
ACCOUNT_REFUSAL_BANNER = "!!! PROVIDER ACCOUNT PROBLEM !!!"
# The detail prefix of a create whose outcome is unknown (see CapacityUnavailableError.definitive).
UNKNOWN_CREATE_DETAIL = "provider create outcome unknown and no resource appeared"
SUBMIT_FAILED_DETAIL = "provider submit failed"


@dataclass
class _SubmitContext:
    spec: JobSpec
    log: object
    runtime_secrets: dict[str, str] | None
    source_snapshot: dict
    reserved_claim: AttemptLaunchClaim | None = None
    last_handle: dict = field(default_factory=dict)
    # tracks complete attempt-suffixed handles that registry-less gc cannot reconstruct by name.
    seen_sandboxes: dict[str, dict] = field(default_factory=dict)
    last_detail: str | None = None
    current_claim: AttemptLaunchClaim | None = None
    # the last attempt ended because Spot refused the create, so the next one is a queue requeue.
    last_requeue_refused: bool = False
    # an account or billing refusal was already logged loudly; later requeues stay one line.
    account_refusal_logged: bool = False

    def gc_seen_sandboxes(self) -> None:
        if not self.seen_sandboxes:
            return
        from flash.runner.lifecycle.cleanup import reconcile_cleanup

        for remote in self.seen_sandboxes.values():
            outcome = reconcile_cleanup(self.spec.run_id, remote)
            if not outcome.resource_deleted and not outcome.obligation_recorded:
                raise RuntimeError("unconfirmed cleanup target could not be persisted")

    def cancel(self):
        """Reap this run's tracked endpoints before unwinding on cancel."""
        from flash.runner.supervise.errors import _RunCancelled

        # a handle whose `running` write loses the terminal-stickiness race never lands in
        # status.remote, so only seen_sandboxes (rN walk endpoints _gc_run_sandboxes can't name)
        # can free it.
        self.gc_seen_sandboxes()
        return _RunCancelled(f"run {self.spec.run_id} was cancelled")

    def raise_if_cancelled(self) -> None:
        from flash.runner.lifecycle.status import get_status

        try:
            if get_status(self.spec.run_id).state == "cancelled":
                raise self.cancel()
        except FileNotFoundError:
            pass

    def return_completed_worker_metrics(self, metrics: dict) -> dict:
        self.raise_if_cancelled()
        _settle_terminal_remote(self)
        self.gc_seen_sandboxes()
        if self.last_handle.get("allocated_gpu"):
            metrics.setdefault("allocated_gpu", self.last_handle["allocated_gpu"])
        if self.last_handle.get("provider"):
            metrics.setdefault("allocated_provider", self.last_handle["provider"])
        if self.last_handle.get("allocated_gpu_count"):
            metrics.setdefault("allocated_gpu_count", int(self.last_handle["allocated_gpu_count"]))
        return metrics


def _build_context(
    spec: JobSpec,
    log,
    runtime_secrets: dict[str, str] | None,
    source_snapshot: dict | None,
    reserved_claim: AttemptLaunchClaim | None,
) -> _SubmitContext:
    from flash.runner.lifecycle.status import get_status, source_snapshot_from_status
    from flash.snapshot.archive import parse_descriptor

    source_snapshot = parse_descriptor(
        source_snapshot or source_snapshot_from_status(get_status(spec.run_id), required=True)
    ).to_dict()
    if reserved_claim is not None and not isinstance(reserved_claim, AttemptLaunchClaim):
        raise RuntimeError("reserved launch claim is invalid")
    return _SubmitContext(
        spec=spec,
        log=log,
        runtime_secrets=runtime_secrets,
        source_snapshot=source_snapshot,
        reserved_claim=reserved_claim,
    )


def _cleanup_previous_attempt(ctx: _SubmitContext, attempt: int) -> dict | None:
    if not ctx.last_handle:
        return None
    from flash.runner.lifecycle.cleanup import _compare_and_clear_remote, reconcile_cleanup
    from flash.runner.lifecycle.deadlines import _load_run_deadline_at

    metrics = attempt_recovery._await_completed_worker_metrics(
        ctx.last_handle,
        _load_run_deadline_at(ctx.spec.run_id),
        check_cancelled=ctx.raise_if_cancelled,
    )
    if metrics is not None:
        return metrics
    cleanup = reconcile_cleanup(ctx.spec.run_id, ctx.last_handle)
    if not cleanup.replacement_safe:
        raise RuntimeError(
            f"run {ctx.spec.run_id}: previous attempt teardown could not be confirmed or "
            "its cleanup target could not be persisted; refusing double-provisioning"
        )
    if not _compare_and_clear_remote(ctx.spec.run_id, ctx.last_handle):
        raise RuntimeError(
            f"run {ctx.spec.run_id}: previous attempt's persisted remote changed before clear; "
            "aborting replacement to avoid double-provisioning"
        )
    print(f"retry {attempt}: previous worker stopped; cleanup={cleanup}", file=ctx.log, flush=True)
    if cleanup.resource_deleted:
        ctx.seen_sandboxes.pop(ctx.last_handle.get("instance_id"), None)
    ctx.last_handle.clear()
    return None


def _mark_attempt_boundary(ctx: _SubmitContext, attempt: int) -> None:
    """Separate a replacement attempt from earlier append-only log output."""
    if attempt <= 0:
        return
    line = f"---- attempt {attempt} starts here; everything above it is from earlier attempts ----"
    if ctx.last_requeue_refused:
        # a refused create never ran anything; say so, so the counter is not read as a failure count.
        line = (
            f"---- attempt {attempt}: a new Spot create after the last one was refused or never "
            "appeared (queue requeue, not a training failure) ----"
        )
    with contextlib.suppress(Exception):
        print(line, file=ctx.log, flush=True)


def _prepare_attempt(ctx: _SubmitContext):
    from flash.providers.modal.auth import require_recorded_scope
    from flash.runner.lifecycle.attempts import reserve_verified_attempt_launch
    from flash.runner.lifecycle.deadlines import _spec_with_remaining_wall
    from flash.runner.lifecycle.status import get_status

    require_recorded_scope(get_status(ctx.spec.run_id))
    ctx.raise_if_cancelled()
    if ctx.last_handle:
        completed_metrics = _cleanup_previous_attempt(
            ctx, int(ctx.last_handle.get("attempt", -1)) + 1
        )
        if completed_metrics is not None:
            return None, completed_metrics
    try:
        attempt_spec = _spec_with_remaining_wall(ctx.spec, require_provider_minimum=True)
    except RuntimeError:
        ctx.gc_seen_sandboxes()
        raise
    claim = ctx.reserved_claim
    ctx.reserved_claim = None
    if claim is None:
        claim = reserve_verified_attempt_launch(ctx.spec.run_id)
        if claim is None:
            from flash.runner.supervise.errors import _LaunchOwnershipLost

            raise _LaunchOwnershipLost("attempt launch reservation lost ownership")
    from flash.runner.lifecycle.attempts import require_attempt_launch_current

    # own the claim before any call that can raise: an exception between reservation and this
    # assignment would leave the caller's cleanup with no claim to consume, stranding the lease.
    ctx.current_claim = claim
    retry_state = require_attempt_launch_current(ctx.spec.run_id, ctx.spec, claim)
    _mark_attempt_boundary(ctx, claim.attempt)
    attempt_runtime_secrets = dict(ctx.runtime_secrets or {})
    return (claim, attempt_spec, attempt_runtime_secrets, retry_state), None


def _queued_provider(spec) -> str | None:
    """The pinned live-capacity provider whose sold-out answer means "wait", not "fail"."""
    for name in ("spot", "lambda"):
        if spec.gpu.provider == name or spec.gpu.providers == (name,):
            return name
    return None


def _allocate_attempt(ctx: _SubmitContext, prepared):
    """Price/capacity waiting is queue time, not a failed training attempt."""
    from flash.runner.lifecycle.deadlines import _load_run_deadline_at
    from flash.runner.lifecycle.startup import record_startup_stage
    from flash.runner.lifecycle.status import _update

    spec = prepared[1]
    attempt = getattr(prepared[0], "attempt", None)
    record_startup_stage(ctx.spec.run_id, "allocating_gpu", attempt=attempt)
    queued = _queued_provider(spec)
    if queued is None:
        return _allocate_attempt_once(ctx, prepared)
    from flash.providers.core.base import PollResult

    label, waiting = (
        ("Spot", "Nebius capacity below the GPU price cap")
        if queued == "spot"
        else ("Lambda", "Lambda Cloud capacity for a fitting instance type")
    )
    while True:
        ctx.raise_if_cancelled()
        remaining = _load_run_deadline_at(ctx.spec.run_id) - time.time()
        if remaining <= 0:
            return None, PollResult(
                False, failure="stalled", detail=f"{label} queue reached run deadline"
            )
        allocation, failure = _allocate_attempt_once(ctx, prepared)
        if failure is None or failure.failure not in {"no_capacity", "poll_error"}:
            return allocation, failure
        _update(ctx.spec.run_id, "queued")
        record_startup_stage(ctx.spec.run_id, "waiting_for_gpu", attempt=attempt, extra=label)
        print(f"{label} queued: waiting for {waiting}", file=ctx.log, flush=True)
        until = min(time.time() + 60, _load_run_deadline_at(ctx.spec.run_id))
        while time.time() < until:
            ctx.raise_if_cancelled()
            time.sleep(max(0, min(1, until - time.time())))


def _allocate_attempt_once(ctx: _SubmitContext, prepared):
    _, attempt_spec, _, _ = prepared
    from flash.providers.core.allocator import allocate
    from flash.providers.core.base import CapacityUnavailableError, PollResult, UnsupportedGpuError
    from flash.runner.lifecycle.deadlines import _load_run_deadline_at
    from flash.runner.lifecycle.status import get_status

    with contextlib.suppress(FileNotFoundError):
        if get_status(ctx.spec.run_id).state == "cancelled":
            raise ctx.cancel()
    from flash.cost.spec import sft_ranking_overrides

    try:
        allocation = allocate(
            attempt_spec.model,
            attempt_spec.algorithm,
            train=attempt_spec.train,
            overrides=sft_ranking_overrides(attempt_spec),
            thinking=attempt_spec.thinking,
            disk_gb=float(getattr(attempt_spec.gpu, "disk_gb", 0.0) or 0.0),
            max_wall_seconds=max(
                float(getattr(attempt_spec.gpu, "max_wall_seconds", 0.0) or 0.0),
                max(0.0, _load_run_deadline_at(ctx.spec.run_id) - time.time()),
            ),
            provider=getattr(attempt_spec.gpu, "provider", ""),
            providers=getattr(attempt_spec.gpu, "providers", ()),
            gpu_type=getattr(attempt_spec.gpu, "type", ""),
            gpu_type_fallbacks=getattr(attempt_spec.gpu, "type_fallbacks", ()),
            model_revision=attempt_spec.model_revision,
            max_gpu_count=attempt_spec.gpu_count_ceiling,
        )
    except UnsupportedGpuError:
        raise  # config-shaped: no gpu anywhere can run this job
    except CapacityUnavailableError as exc:
        return None, PollResult(False, failure="no_capacity", detail=str(exc))
    except Exception as exc:
        return None, PollResult(
            False,
            failure="poll_error",
            detail=f"allocation failed ({type(exc).__name__})",
        )
    return allocation, None


def _build_candidate_plan(ctx: _SubmitContext, prepared, allocation):
    claim, _, _, retry_state = prepared
    from flash.providers.core.allocator import allocation_summary
    from flash.runner.lifecycle.deadlines import _spec_with_remaining_wall
    from flash.runner.supervise.lifecycle import _spec_with_gpu

    candidates, chosen = retry_state.select_candidate(allocation.candidates)
    if chosen is None:
        floor = retry_state.usable_vram_floor
        # Not a provider shortage: an earlier attempt's stall or OOM on this size raised the floor.
        ctx.last_detail = (
            f"no candidate has more than {floor:g} GB usable vram: an earlier attempt stalled "
            f"or ran out of memory on a {floor:g} GB GPU, so a retry needs a strictly larger one "
            "(see the attempt failures above; this is not a provider capacity shortage)"
        )
        return None

    summary = allocation_summary(allocation)
    if allocation.provider == "spot":
        # Spot allocation only picks the plan; the GPU comes when the queue's VM is created.
        summary = summary.replace("allocated ", "planned ", 1) + "; joining the Spot queue"
    print(summary, file=ctx.log, flush=True)
    if (chosen.provider, chosen.gpu, getattr(chosen, "gpu_count", 1)) != (
        allocation.provider,
        allocation.gpu,
        getattr(allocation, "gpu_count", 1),
    ):
        print(
            f"retry {claim.attempt}: selected strictly larger {chosen.gpu} "
            f"@ {chosen.provider} ${chosen.hourly_usd:.2f}/hr",
            file=ctx.log,
            flush=True,
        )
    effective_spec = _spec_with_gpu(ctx.spec, chosen.gpu, getattr(chosen, "gpu_count", 1))
    if retry_state.drop_weight_cache:
        effective_spec = _drop_weight_cache(effective_spec)
    try:
        run_spec = _spec_with_remaining_wall(effective_spec, require_provider_minimum=True)
    except RuntimeError:
        ctx.gc_seen_sandboxes()
        raise
    return candidates, chosen, effective_spec, run_spec


def _retry_delay(ctx: _SubmitContext, infra_retry_ordinal: int | None) -> float:
    from flash.runner.lifecycle.deadlines import _load_run_deadline_at

    if infra_retry_ordinal is None:
        return 0
    remaining = _load_run_deadline_at(ctx.spec.run_id) - time.time()
    return min(10 * infra_retry_ordinal, remaining) if remaining > 0 else 0


def _rented_candidate(chosen, remote):
    """``chosen`` restated as the class a Spot provider actually rented (from its handle's gpu).

    A Spot run may launch on an interchangeable class with more VRAM than allocation chose, so
    the persisted allocation, result metrics and OOM retry decisions must name the rented card.
    """
    if getattr(chosen, "provider", "") != "spot" or not isinstance(remote, dict):
        return chosen
    from dataclasses import replace

    from flash.providers.core.base import GPU_INFO, canonical_gpu

    try:
        gpu = canonical_gpu(remote.get("gpu") or "")
    except Exception:
        return chosen
    info = GPU_INFO.get(gpu)
    if info is None or gpu == chosen.gpu:
        return chosen
    return replace(chosen, gpu=gpu, vram_gb=info.vram_gb)


def _handle_callback(ctx: _SubmitContext, prepared, candidate_plan):
    """Bind provider handle persistence to one immutable reservation and candidate."""
    claim = prepared[0]
    _, chosen, _, _ = candidate_plan
    from flash.runner.lifecycle.attempts import persist_claimed_remote
    from flash.runner.lifecycle.cleanup import (
        _expected_remote_matches,
        _preserve_cleanup_remote,
        _record_cleanup_remote,
    )
    from flash.runner.lifecycle.status import get_status
    from flash.runner.supervise.errors import _TerminalHandleRace

    def on_handle(handle: dict) -> None:
        canonical = attempt_recovery._canonical_provider_handle(handle)
        remote = canonical.to_dict()
        if canonical.provider != chosen.provider:
            raise RuntimeError("provider handle identity does not match the selected provider")
        if remote["attempt"] != claim.attempt:
            raise RuntimeError("provider handle attempt does not match the reserved attempt")
        if remote.get("instance_id"):
            ctx.seen_sandboxes[remote["instance_id"]] = dict(remote)
        rented = _rented_candidate(chosen, remote)
        persisted = {
            **remote,
            "launch_claim_token": claim.token,
            "allocated_gpu": rented.gpu,
            "allocated_gpu_count": int(getattr(rented, "gpu_count", 1) or 1),
            "allocated_usable_vram_gb": _candidate_usable_vram_gb(rented),
        }
        try:
            claimed = persist_claimed_remote(ctx.spec.run_id, claim, persisted)
        except Exception:
            # a raise does not prove nothing landed: `_save_status_unlocked` runs `os.replace`
            # before its directory `fsync`, so the remote can already be durable and visible. read
            # what actually landed instead of assuming the write failed.
            landed = False
            with contextlib.suppress(Exception):
                landed = _expected_remote_matches(get_status(ctx.spec.run_id).remote, persisted)
            if landed:
                # the write won. adopt it exactly as the success path would, so `_handle_failure`
                # reports the real expected remote and keeps ownership of the attempt.
                ctx.last_handle.clear()
                ctx.last_handle.update(persisted)
                ctx.current_claim = None
                raise
            # nothing durable names the resource, and it exists the moment the provider returned it.
            # `_submit_provider` turns this into a retryable `poll_error`, so unless the handle is
            # torn down or recorded here it is unreachable: the retry provisions a second worker
            # against the same run artifacts while this one keeps running.
            #
            # record the identity WITHOUT writing `status.remote`. the run is still nonterminal and
            # the launch claim is still on disk, so setting a remote here would leave nobody able to
            # own the run: this caller loses the ownership check, attach cannot own a remote while an
            # active claim exists, and handleless recovery refuses a set remote.
            deleted = False
            with contextlib.suppress(Exception):
                deleted = attempt_recovery._destroy_and_confirm_worker(remote, ctx.spec.run_id)
            if not deleted:
                with contextlib.suppress(Exception):
                    _record_cleanup_remote(ctx.spec.run_id, persisted)
            raise
        if claimed:
            ctx.last_handle.clear()
            ctx.last_handle.update(persisted)
            ctx.current_claim = None
            return
        deleted = False
        with contextlib.suppress(Exception):
            deleted = attempt_recovery._destroy_and_confirm_worker(remote, ctx.spec.run_id)
        if deleted:
            ctx.last_handle.clear()
        else:
            _preserve_cleanup_remote(ctx.spec.run_id, persisted)
        raise _TerminalHandleRace(
            f"run {ctx.spec.run_id} became terminal while its provider handle was being persisted"
        )

    return on_handle


def _submit_provider(ctx: _SubmitContext, prepared, candidate_plan):
    claim, _, attempt_runtime_secrets, _ = prepared
    candidates, chosen, _, run_spec = candidate_plan
    from flash.providers.core.base import (
        CapacityUnavailableError,
        PollResult,
        SpotCapacityExhaustedError,
        UnreconciledCreateError,
    )
    from flash.providers.core.registry import get_provider
    from flash.runner.lifecycle.deadlines import _worker_deadline_at
    from flash.runner.supervise.errors import _TerminalHandleRace

    provider = get_provider(chosen.provider)
    try:
        submit_kwargs = {
            "log": ctx.log,
            "on_handle": _handle_callback(ctx, prepared, candidate_plan),
            "attempt": claim.attempt,
            "source_snapshot": ctx.source_snapshot,
            # bounded, not the raw run deadline: while a profile is unarmed the
            # persisted one still carries the queue allowance, and the bootstrap
            # enforces whatever absolute deadline it is handed regardless of
            # max_wall_seconds. see _worker_deadline_at.
            "_deadline_at": _worker_deadline_at(ctx.spec.run_id),
        }
        if attempt_runtime_secrets:
            submit_kwargs["runtime_secrets"] = attempt_runtime_secrets
        if chosen.provider == "spot":
            # spot picks the class when a VM comes up: offer it only what allocation kept (the
            # need fit and any retry vram floor), at the chosen card count.
            count = getattr(chosen, "gpu_count", 1)
            submit_kwargs["_admissible_gpus"] = tuple(
                dict.fromkeys(
                    c.gpu
                    for c in candidates or ()
                    if c.provider == "spot" and getattr(c, "gpu_count", 1) == count
                )
            )
        return provider.submit_attempt(run_spec, **submit_kwargs), False
    except _TerminalHandleRace:
        raise
    except SpotCapacityExhaustedError as exc:
        # nothing is running: every affordable Spot pair already failed this run twice.
        return PollResult(False, failure=SPOT_CAPACITY_EXHAUSTED_FAILURE, detail=str(exc)), True
    except CapacityUnavailableError as exc:
        if chosen.provider == "modal" and getattr(exc, "cause", "") == "ResourceExhaustedError":
            # the workspace GPU quota is full: a larger GPU hits the same quota, so requeue the
            # same shape (paced below) instead of failing or climbing.
            return (
                PollResult(
                    False,
                    failure=QUOTA_EXHAUSTED_FAILURE,
                    detail="Modal GPU quota is full; requeuing (nothing was provisioned)",
                ),
                True,
            )
        # Either the provider definitively refused the create (quota/capacity) and nothing was
        # provisioned, or the outcome is unknown and bounded reconciliation found nothing yet (the
        # next attempt cancels any late resource before it creates). Both requeue; only the first
        # may be described as "nothing provisioned". The retry plan decides whether to requeue.
        from flash.providers.nebius import queue_board

        if getattr(exc, "definitive", True) is False:
            lead = UNKNOWN_CREATE_DETAIL
        elif queue_board.is_account_refusal(getattr(exc, "cause", "")):
            lead = "provider refused the create for an account problem"
        else:
            lead = "provider refused the create for capacity"
        return (
            PollResult(
                False,
                failure="no_capacity",
                detail=(
                    f"{lead} ({type(exc).__name__}"
                    + (f" after {exc.cause}" if getattr(exc, "cause", "") else "")
                    + ")"
                ),
            ),
            True,
        )
    except Exception as exc:
        if isinstance(exc, UnreconciledCreateError):
            return (
                PollResult(
                    False,
                    failure=UNRECONCILED_CREATE_FAILURE,
                    detail=(
                        f"provider create could not be reconciled ({type(exc).__name__}"
                        + (f" after {exc.cause}" if getattr(exc, "cause", "") else "")
                        + ")"
                    ),
                ),
                False,
            )
        # every other provider exception keeps its class name only. the text can quote a request
        # body, and this detail is persisted into the run record.
        return (
            PollResult(
                False,
                failure="poll_error",
                detail=f"{SUBMIT_FAILED_DETAIL} ({type(exc).__name__})",
            ),
            True,
        )


def _submit_candidate(ctx: _SubmitContext, prepared, candidate_plan):
    claim = prepared[0]
    effective_spec = candidate_plan[2]
    from flash.runner.lifecycle.attempts import require_attempt_launch_current
    from flash.runner.lifecycle.state import TERMINAL_STATES
    from flash.runner.lifecycle.status import get_status
    from flash.runner.lifecycle.submit import _persist_effective_worker_spec
    from flash.runner.supervise.errors import _RunCancelled

    try:
        require_attempt_launch_current(ctx.spec.run_id, ctx.spec, claim)
    except RuntimeError as exc:
        raise _RunCancelled(
            f"run {ctx.spec.run_id} attempt {claim.attempt} lost provider launch authorization"
        ) from exc
    # the accepted customer quote was frozen during preparation and is exactly the amount shown
    # by `flash train --cost`. allocation persists only the effective worker spec; live provider
    # rates and topology must never rewrite estimated_cost_usd after submission.
    if not _persist_effective_worker_spec(effective_spec):
        raise ctx.cancel()
    if get_status(ctx.spec.run_id).state in TERMINAL_STATES:
        raise ctx.cancel()
    return _submit_provider(ctx, prepared, candidate_plan)


def _run_attempt(ctx: _SubmitContext, prepared):
    from flash.providers.core.base import PollResult

    allocation, result = _allocate_attempt(ctx, prepared)
    if allocation is None:
        return result, None, (), True
    ctx.raise_if_cancelled()
    candidate_plan = _build_candidate_plan(ctx, prepared, allocation)
    if candidate_plan is None:
        result = PollResult(
            False, failure="no_capacity", detail=ctx.last_detail or "no eligible candidate"
        )
        return result, None, allocation.candidates, True
    result, candidate_not_started = _submit_candidate(ctx, prepared, candidate_plan)
    candidates, chosen, _, _ = candidate_plan
    return result, chosen, candidates, candidate_not_started


def _settle_terminal_remote(ctx: _SubmitContext) -> None:
    """settle through the same resource policy used by restart and cancellation."""
    from flash.runner.lifecycle.cleanup import reconcile_cleanup

    if ctx.last_handle and reconcile_cleanup(ctx.spec.run_id, ctx.last_handle).resource_deleted:
        ctx.seen_sandboxes.pop(ctx.last_handle.get("instance_id"), None)


def _return_success_metrics(ctx: _SubmitContext, outcome) -> dict:
    # a late worker success must not resurrect a cancelled run.
    ctx.raise_if_cancelled()
    _settle_terminal_remote(ctx)
    result, chosen, _, _ = outcome
    chosen = _rented_candidate(chosen, ctx.last_handle)
    metrics = result.metrics
    if chosen is not None and isinstance(metrics, dict):
        metrics.setdefault("allocated_gpu", chosen.gpu)
        metrics.setdefault("allocated_provider", chosen.provider)
        # and how many cards of it. `hourly_rate(gpu_type)` is per card, so a fallback that
        # prices the wall once records a 2x/4x run at half or a quarter of its real spend.
        # the spec's own gpu.count cannot stand in: it is a ceiling, and allocation
        # routinely picks fewer (see training.md, "a ceiling, not an exact count").
        metrics.setdefault("allocated_gpu_count", int(getattr(chosen, "gpu_count", 1)))
    return metrics


def _gpu_never_assigned(candidate_not_started: bool, last_handle: dict, attempt: int) -> bool:
    """Whether a failed submit provisioned nothing for ``attempt``.

    submit_attempt also polls and tears down after on_handle persisted a GPU, so a generic
    exception only proves nothing was provisioned while this attempt recorded no handle.
    """
    return bool(candidate_not_started) and last_handle.get("attempt") != attempt


def _handle_failure(ctx: _SubmitContext, prepared, outcome):
    claim, attempt_spec, _, _ = prepared
    result, chosen, candidates, candidate_not_started = outcome
    from flash.runner.lifecycle.deadlines import _load_run_deadline_at

    ctx.raise_if_cancelled()
    completed_metrics = attempt_recovery._await_completed_worker_metrics(
        ctx.last_handle,
        _load_run_deadline_at(ctx.spec.run_id),
        check_cancelled=ctx.raise_if_cancelled,
    )
    if completed_metrics is not None:
        return ctx.return_completed_worker_metrics(completed_metrics), False, 0.0, False

    ctx.last_detail = f"{result.failure}: {result.detail}"
    # an OOM on a substituted (larger) Spot card must not authorize "larger" than what ran.
    chosen = _rented_candidate(chosen, ctx.last_handle)
    from flash.runner.lifecycle.attempts import decide_attempt_failure

    gpu_never_assigned = _gpu_never_assigned(candidate_not_started, ctx.last_handle, claim.attempt)
    plan = decide_attempt_failure(
        ctx.spec.run_id,
        claim_token=claim.token,
        expected_remote=dict(ctx.last_handle) if ctx.last_handle else None,
        observation=FailureObservation(
            result.failure,
            chosen=chosen,
            candidates=candidates,
            managed_cache_mounted=_managed_cache_mounted(
                attempt_spec,
                chosen,
            ),
            not_started=gpu_never_assigned,
        ),
        attempt=claim.attempt,
    )
    ctx.current_claim = None
    if plan is None:
        return None, False, 0.0, True
    retry_delay = (
        _retry_delay(ctx, plan.infra_retry_ordinal) if plan.retry and candidate_not_started else 0.0
    )
    requeued = result.failure in ("no_capacity", QUOTA_EXHAUSTED_FAILURE) or (
        result.failure == "poll_error" and gpu_never_assigned
    )
    paced = getattr(chosen, "provider", "") in ("spot", "lambda") or (
        result.failure == QUOTA_EXHAUSTED_FAILURE
    )
    if plan.retry and requeued and paced:
        # Wait like the Spot price queue instead of hammering a provider that just said no.
        remaining = _load_run_deadline_at(ctx.spec.run_id) - time.time()
        retry_delay = max(retry_delay, min(SPOT_CAPACITY_REQUEUE_SECONDS, max(0.0, remaining)))
    ctx.last_requeue_refused = bool(
        plan.retry
        and candidate_not_started
        and requeued
        and getattr(chosen, "provider", "") == "spot"
    )
    if ctx.last_requeue_refused:
        line = _spot_requeue_line(
            ctx.spec.run_id, claim.attempt, result.detail, loud=not ctx.account_refusal_logged
        )
        ctx.account_refusal_logged |= line.startswith(ACCOUNT_REFUSAL_BANNER)
        print(line, file=ctx.log, flush=True)
        return None, plan.retry, retry_delay, False
    print(
        f"attempt={claim.attempt} failed ({result.failure}); {plan.action}"
        f"\n--- failure detail ---\n{(result.detail or '')[:2000]}\n---",
        file=ctx.log,
        flush=True,
    )
    return None, plan.retry, retry_delay, False


def _spot_requeue_line(run_id: str, attempt: int, detail: str | None, *, loud=True) -> str:
    """A refused Spot create is a step back into the queue, not a failed training attempt.

    An account or billing refusal is logged loudly once (``loud``), then as one line per requeue.
    """
    from flash.providers.nebius import queue_board

    view = queue_board.view(run_id)
    where = (
        f"back in the queue at position {view.position} of {view.waiting}"
        if view is not None
        else "back in the queue"
    )
    if (detail or "").startswith(SUBMIT_FAILED_DETAIL):
        head = f"Spot attempt {attempt}: submit failed before a GPU was assigned; {where}"
    elif (detail or "").startswith(UNKNOWN_CREATE_DETAIL):
        # a timeout or transport failure: a VM may still appear late, so promise nothing about billing.
        head = (
            f"Spot attempt {attempt}: create outcome unknown and no VM has appeared; {where}; any "
            "late VM will be deleted before the next attempt creates one"
        )
    elif queue_board.is_account_refusal(detail):
        start = detail.index(queue_board.ACCOUNT_REFUSAL_PREFIX)
        problem = detail[start:].split("; an operator", 1)[0]
        head = (
            f"Spot attempt {attempt}: {problem}; an operator must fix the provider account; {where}; "
            "nothing was provisioned or billed; retrying until the account is fixed"
        )
        if not loud:
            return head
        return f"{ACCOUNT_REFUSAL_BANNER} {head}\n--- provider detail ---\n{detail[:2000]}\n---"
    else:
        cause = "quota full" if queue_board.is_quota_refusal(detail) else "capacity"
        head = (
            f"Spot attempt {attempt}: provider refused ({cause}); {where}; nothing was provisioned "
            "or billed"
        )
    return f"{head}\n--- provider detail ---\n{(detail or '')[:2000]}\n---"


def run_attempts_supervised(
    spec: JobSpec,
    log,
    runtime_secrets: dict[str, str] | None = None,
    source_snapshot: dict | None = None,
    reserved_claim: AttemptLaunchClaim | None = None,
) -> dict:
    """Run one run's attempts with bounded auto-retry on infra-shaped failures."""
    ctx = None
    try:
        ctx = _build_context(
            spec,
            log,
            runtime_secrets,
            source_snapshot,
            reserved_claim,
        )
        while True:
            checkpoint()
            prepared, completed_metrics = _prepare_attempt(ctx)
            if completed_metrics is not None:
                return ctx.return_completed_worker_metrics(completed_metrics)
            outcome = _run_attempt(ctx, prepared)
            if outcome[0].ok:
                metrics = _return_success_metrics(ctx, outcome)
                ctx.gc_seen_sandboxes()
                return metrics
            metrics, retry, retry_delay, lost_ownership = _handle_failure(ctx, prepared, outcome)
            if metrics is not None:
                return metrics
            if lost_ownership:
                from flash.runner.supervise.errors import _LaunchOwnershipLost

                raise _LaunchOwnershipLost(f"run {spec.run_id} lost retry decision ownership")
            if not retry:
                break
            if retry_delay:
                pause(retry_delay)
        _settle_terminal_remote(ctx)
        ctx.gc_seen_sandboxes()
        from flash.runner.supervise.errors import RunAttemptsFailed

        raise RunAttemptsFailed(spec.run_id, ctx.last_detail)
    finally:
        claim = reserved_claim if ctx is None else ctx.current_claim or ctx.reserved_claim
        if claim is not None:
            from flash.runner.lifecycle.attempts import consume_active_launch_claim

            with contextlib.suppress(Exception):
                consume_active_launch_claim(spec.run_id, claim)
            if ctx is not None:
                ctx.current_claim = None
                ctx.reserved_claim = None
