"""Atomic persisted retry authorization for supervised training attempts."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from flash.core.checkpoint_policy import is_spot_spec
from flash.core.spec import JobSpec

INFRA_RETRY_FLOOR = 5
INFRA_RETRY_FAILURES = frozenset({"stalled", "no_capacity", "poll_error"})
# The worker itself reported a transient infrastructure fault (RetriableInfraError: a GPU fault, an
# artifact-store stall). Distinct from preemption, whose non-Spot handling stays terminal.
WORKER_RETRIABLE_FAILURE = "worker_retriable"
# A Spot VM was rented but never booted within its window: a provider fault on that machine, not
# a memory signal, so retry the same shape within the infrastructure budget.
BOOT_TIMEOUT_FAILURE = "boot_timeout"
# A VM reached running but its worker never showed liveness (e.g. a stuck image pull): also a fault
# of that machine, so retry the same shape rather than raising the usable-VRAM floor.
BOOT_STALL_FAILURE = "boot_stalled"
# The provider refused the create because the account's GPU quota is full (Modal
# ResourceExhaustedError) and nothing was provisioned. A larger GPU hits the same quota, so the run
# requeues the same shape, bounded by cancellation and the run deadline, not the failure budget.
QUOTA_EXHAUSTED_FAILURE = "quota_exhausted"
# The provider may have accepted a create whose outcome cannot be reconciled. Never retried (a
# second create could run beside an unseen first one), but the provider failed, not the run.
UNRECONCILED_CREATE_FAILURE = "unreconciled_create"
# Every affordable Spot region and GPU class failed the run twice (preempted, never booted or
# refused). Never retried: the run fails saying there is no Spot capacity.
SPOT_CAPACITY_EXHAUSTED_FAILURE = "spot_capacity_exhausted"
CANDIDATE_RETRY_FAILURES = INFRA_RETRY_FAILURES | {
    QUOTA_EXHAUSTED_FAILURE,
    "oom",
    "job_preempted",
    WORKER_RETRIABLE_FAILURE,
    BOOT_TIMEOUT_FAILURE,
    BOOT_STALL_FAILURE,
}
CACHE_FALLBACK_FAILURES = frozenset({"no_capacity", "poll_error"})
# failures the run did not cause: the provider, the machine, or a service the run depends on. a run
# that ends on one of these (its infrastructure budget spent) reports `failure_class="infra"`, so a
# client can tell "the platform failed this run" from "this run's code or config failed".
INFRA_FAILURE_CLASS_FAILURES = INFRA_RETRY_FAILURES | {
    "job_preempted",
    UNRECONCILED_CREATE_FAILURE,
    QUOTA_EXHAUSTED_FAILURE,
    SPOT_CAPACITY_EXHAUSTED_FAILURE,
    WORKER_RETRIABLE_FAILURE,
    BOOT_TIMEOUT_FAILURE,
    BOOT_STALL_FAILURE,
}


def failure_class(failure: str | None) -> str:
    """`infra` for a failure outside the run's control, `job` for everything else."""
    return "infra" if failure in INFRA_FAILURE_CLASS_FAILURES else "job"


_STATE_KEYS = frozenset(
    {
        "version",
        "usable_vram_floor",
        "infra_used",
        "oom_used",
        "drop_weight_cache",
        "cache_retry_shape",
        "last_decision",
    }
)
_DECISION_KEYS = frozenset({"attempt", "failure", "plan"})
_PLAN_KEYS = frozenset({"retry", "action", "infra_retry_ordinal"})


@dataclass(frozen=True)
class _PersistedCandidate:
    provider: str
    gpu: str
    gpu_count: int
    usable_vram_gb: float


@dataclass(frozen=True)
class RetryPlan:
    retry: bool
    action: str
    infra_retry_ordinal: int | None = None


@dataclass(frozen=True)
class PersistedRetryDecision:
    attempt: int
    failure: str
    plan: RetryPlan


@dataclass(frozen=True)
class FailureObservation:
    failure: str
    chosen: object | None = None
    candidates: tuple | None = None
    managed_cache_mounted: bool = False
    # the provider create failed before anything was provisioned (no GPU was ever assigned).
    not_started: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "failure", self.failure or "unknown")
        if self.candidates is not None:
            object.__setattr__(self, "candidates", tuple(self.candidates))


@dataclass(frozen=True)
class RetryState:
    infra_retries: int
    oom_retries: int
    cache_retries: int
    infra_used: int = 0
    oom_used: int = 0
    usable_vram_floor: float = 0.0
    drop_weight_cache: bool = False
    cache_retry_shape: tuple[str, str, int] | None = None
    last_decision: PersistedRetryDecision | None = None

    @classmethod
    def initial_for_spec(cls, spec: JobSpec) -> RetryState:
        retries = int(spec.gpu.max_retries)
        if spec.algorithm == "custom":
            # Custom pins max_retries = 0 (no OOM/cache retries). On Spot an infrastructure retry
            # resumes from the run's newest checkpoint and the controller reconnects exactly as
            # after a preemption; other providers restore neither, so they keep no retries.
            return cls(INFRA_RETRY_FLOOR if is_spot_spec(spec) else 0, 0, 0)
        return cls(max(retries, INFRA_RETRY_FLOOR) if retries else 0, retries, int(retries > 0))

    @classmethod
    def from_snapshot(cls, spec: JobSpec, raw: object) -> RetryState:
        if not isinstance(raw, dict) or set(raw) != _STATE_KEYS or raw.get("version") != 1:
            raise ValueError("persisted retry state has an invalid shape or version")
        maxima = cls.initial_for_spec(spec)
        floor = raw["usable_vram_floor"]
        if (
            isinstance(floor, bool)
            or not isinstance(floor, (int, float))
            or not math.isfinite(float(floor))
            or floor < 0
        ):
            raise ValueError("persisted retry state has invalid usable vram floor")
        counters = {
            key: _bounded_count(raw[key], label, maximum)
            for key, label, maximum in (
                ("infra_used", "infra retry count", maxima.infra_retries),
                ("oom_used", "oom retry count", maxima.oom_retries),
            )
        }
        drop = raw["drop_weight_cache"]
        shape = _restore_cache_shape(raw["cache_retry_shape"])
        if type(drop) is not bool:
            raise ValueError("persisted retry state has invalid cache-drop state")
        if drop and maxima.cache_retries == 0:
            raise ValueError("persisted retry state exceeds cache retry budget")
        if shape is not None and not drop:
            raise ValueError("persisted retry state has an unarmed cache retry shape")
        decision = _restore_last_decision(raw["last_decision"], counters, spot=spec.gpu.spot)
        return cls(
            maxima.infra_retries,
            maxima.oom_retries,
            maxima.cache_retries,
            **counters,
            usable_vram_floor=float(floor),
            drop_weight_cache=drop,
            cache_retry_shape=shape,
            last_decision=decision,
        )

    def to_snapshot(self) -> dict:
        return {
            "version": 1,
            "usable_vram_floor": float(self.usable_vram_floor),
            "infra_used": self.infra_used,
            "oom_used": self.oom_used,
            "drop_weight_cache": self.drop_weight_cache,
            "cache_retry_shape": list(self.cache_retry_shape) if self.cache_retry_shape else None,
            "last_decision": _decision_snapshot(self.last_decision),
        }

    def persisted_plan(self, attempt: int) -> RetryPlan | None:
        decision = self.last_decision
        return decision.plan if decision is not None and decision.attempt == attempt else None

    def select_candidate(self, candidates):
        eligible = _strictly_larger_candidates(candidates, self.usable_vram_floor)
        if not eligible or self.cache_retry_shape is None:
            return eligible, eligible[0] if eligible else None
        return eligible, next(
            (
                candidate
                for candidate in eligible
                if _candidate_shape(candidate) == self.cache_retry_shape
            ),
            None,
        )


def _bounded_count(value: object, label: str, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= maximum:
        raise ValueError(f"persisted retry state has invalid {label}")
    return value


def _restore_plan(raw: object, counters: dict) -> RetryPlan:
    if not isinstance(raw, dict) or set(raw) != _PLAN_KEYS:
        raise ValueError("persisted retry state has an invalid last decision plan")
    retry, action, ordinal = raw["retry"], raw["action"], raw["infra_retry_ordinal"]
    if type(retry) is not bool or not isinstance(action, str) or not action:
        raise ValueError("persisted retry state has an invalid last decision plan")
    if ordinal is not None and (
        isinstance(ordinal, bool)
        or not isinstance(ordinal, int)
        or not 1 <= ordinal <= counters["infra_used"]
        or retry is not True
    ):
        raise ValueError("persisted retry state has invalid infrastructure retry ordinal")
    return RetryPlan(retry, action, ordinal)


def _restore_last_decision(
    raw: object, counters: dict, *, spot: bool
) -> PersistedRetryDecision | None:
    if raw is None:
        if any(counters.values()):
            raise ValueError("persisted retry state has an incomplete last decision")
        return None
    if not isinstance(raw, dict) or set(raw) != _DECISION_KEYS:
        raise ValueError("persisted retry state has an invalid last decision")
    attempt, failure = raw["attempt"], raw["failure"]
    if (
        isinstance(attempt, bool)
        or not isinstance(attempt, int)
        or attempt < 0
        or not isinstance(failure, str)
        or not failure
    ):
        raise ValueError("persisted retry state has an invalid last decision")
    plan = _restore_plan(raw["plan"], counters)
    # an older saved decision cannot authorize a failure the current policy no longer retries.
    if plan.retry and (
        failure not in CANDIDATE_RETRY_FAILURES or (failure == "job_preempted" and not spot)
    ):
        plan = RetryPlan(False, "not retrying")
    return PersistedRetryDecision(attempt, failure, plan)


def _decision_snapshot(decision: PersistedRetryDecision | None) -> dict | None:
    if decision is None:
        return None
    return {
        "attempt": decision.attempt,
        "failure": decision.failure,
        "plan": {
            "retry": decision.plan.retry,
            "action": decision.plan.action,
            "infra_retry_ordinal": decision.plan.infra_retry_ordinal,
        },
    }


def _restore_cache_shape(value: object) -> tuple[str, str, int] | None:
    if value is None:
        return None
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError("persisted retry state has invalid cache retry shape")
    provider, gpu, count = value
    if (
        not isinstance(provider, str)
        or not provider.strip()
        or not isinstance(gpu, str)
        or not gpu.strip()
        or isinstance(count, bool)
        or not isinstance(count, int)
        or count < 1
    ):
        raise ValueError("persisted retry state has invalid cache retry shape")
    return provider, gpu, count


def _candidate_shape(candidate) -> tuple[str, str, int]:
    return candidate.provider, candidate.gpu, int(getattr(candidate, "gpu_count", 1) or 1)


def _candidate_usable_vram_gb(candidate) -> float:
    persisted = getattr(candidate, "usable_vram_gb", None)
    if persisted is not None:
        return float(persisted)
    from flash.providers.core.sharding import combined_vram_gb

    rented = int(getattr(candidate, "gpu_count", 1) or 1)
    executed = getattr(candidate, "executed_gpu_count", None)
    return combined_vram_gb(
        candidate.vram_gb, executed if type(executed) is int and executed > 0 else rented
    )


def _strictly_larger_candidates(candidates, usable_vram_floor: float):
    return tuple(
        candidate
        for candidate in candidates
        if _candidate_usable_vram_gb(candidate) > usable_vram_floor
    )


def _drop_weight_cache(spec: JobSpec) -> JobSpec:
    """Remove only the shared cache for a retry; preserve custom volumes."""
    from flash.runner.accounting.weight_cache import WEIGHT_CACHE_VOLUME_NAME

    if spec.gpu.network_volume != WEIGHT_CACHE_VOLUME_NAME:
        return spec
    data = spec.to_internal_dict()
    data["gpu"] = {**data["gpu"], "network_volume": None}
    return JobSpec.from_dict(data)


def _managed_cache_mounted(spec: JobSpec, chosen) -> bool:
    import os

    if chosen is None or os.environ.get("FLASH_WEIGHT_CACHE_DISABLED", "").strip() == "1":
        return False
    from flash.providers.core.registry import get_provider
    from flash.runner.accounting.weight_cache import WEIGHT_CACHE_VOLUME_NAME

    return bool(
        spec.gpu.network_volume == WEIGHT_CACHE_VOLUME_NAME
        and getattr(get_provider(chosen.provider), "supports_weight_cache", False)
    )


def _finish(
    state: RetryState,
    plan: RetryPlan,
    observation: FailureObservation,
    attempt: int,
) -> tuple[RetryState, RetryPlan]:
    return replace(
        state,
        last_decision=PersistedRetryDecision(attempt, observation.failure, plan),
    ), plan


def _finish_requeue(
    state: RetryState,
    plan: RetryPlan,
    observation: FailureObservation,
    attempt: int,
) -> tuple[RetryState, RetryPlan]:
    """``_finish`` for a requeue that provisioned nothing, keeping a consumed stall retry visible.

    The stall check reads only the previous decision; recording a quota or capacity requeue in its
    place would let the next stall retry again. Such a requeue inherits ``stalled`` instead, so
    stall -> requeue(s) -> stall still stops (no new snapshot field, so older planes read it).
    """
    prior = state.last_decision
    if prior is not None and prior.failure == "stalled" and prior.plan.retry:
        observation = replace(observation, failure="stalled")
    return _finish(state, plan, observation, attempt)


def transition_takeover(state: RetryState, *, attempt: int) -> tuple[RetryState, RetryPlan]:
    """Settle an attempt whose owning control plane died mid-launch, without spending budget.

    Its replacement is always a new attempt (the dead owner's launch may have reached the provider
    and published its own terminal marker). A plane rollover is not a failure of the run: a Spot
    run can sit in the queue across several, so the takeover consumes no retry budget; cancellation
    and the run deadline bound it. A consumed stall retry stays visible, as for any requeue.
    """
    return _finish_requeue(
        state,
        RetryPlan(True, "relaunching after a control-plane takeover (resume from last checkpoint)"),
        FailureObservation("poll_error"),
        attempt,
    )


def _spot_preemption_plan(state: RetryState, chosen) -> tuple[RetryState, RetryPlan]:
    if chosen is None or chosen.provider != "spot":
        return state, RetryPlan(False, "not retrying")
    # Spot eviction is expected, including when the running price cap is hit.
    # Fresh prices gate the replacement worker; cancellation and the run deadline
    # bound the wait rather than the failure budget. Keep the same shape eligible.
    return replace(state, cache_retry_shape=None), RetryPlan(
        True, "requeuing spot capacity (resume from last checkpoint)"
    )


def _worker_retriable_plan(
    state: RetryState, chosen, reason: str = "a retriable worker fault"
) -> tuple[RetryState, RetryPlan]:
    """Retry a worker-flagged transient fault on the same shape, within the infrastructure budget.

    A GPU fault or a storage stall says nothing about memory needs, so the usable-VRAM floor is not
    raised (unlike stalls and OOMs); the budget bounds a fault that turns out to be deterministic.
    """
    if chosen is None:
        return state, RetryPlan(False, "not retrying")
    if state.infra_used >= state.infra_retries:
        return state, RetryPlan(False, "not retrying: infrastructure retry budget exhausted")
    ordinal = state.infra_used + 1
    return replace(state, infra_used=ordinal, cache_retry_shape=None), RetryPlan(
        True,
        f"retrying on {chosen.gpu} @ {chosen.provider} after {reason} "
        "(resume from last checkpoint)",
        ordinal,
    )


def transition_failure(
    state: RetryState,
    observation: FailureObservation,
    *,
    attempt: int,
) -> tuple[RetryState, RetryPlan]:
    """Return the pure retry transition for one failure observation."""
    failure = observation.failure
    chosen = observation.chosen
    candidates = observation.candidates
    if failure == "job_preempted":
        state, plan = _spot_preemption_plan(state, chosen)
        return _finish(state, plan, observation, attempt)
    if failure == WORKER_RETRIABLE_FAILURE:
        state, plan = _worker_retriable_plan(state, chosen)
        return _finish(state, plan, observation, attempt)
    if failure == BOOT_TIMEOUT_FAILURE:
        state, plan = _worker_retriable_plan(state, chosen, "a VM that never booted")
        return _finish(state, plan, observation, attempt)
    if failure == BOOT_STALL_FAILURE:
        state, plan = _worker_retriable_plan(state, chosen, "a worker that never became live")
        return _finish(state, plan, observation, attempt)
    if failure == "no_capacity" and chosen is not None and chosen.provider in ("spot", "lambda"):
        # Spot or Lambda refused the create for quota/capacity before provisioning anything. Like
        # an eviction, wait for the same shape: cancellation and the run deadline bound it, not the
        # failure budget, and a larger (pricier) GPU is never substituted.
        return _finish_requeue(
            replace(state, cache_retry_shape=None),
            RetryPlan(True, f"requeuing {chosen.provider} capacity (provider refused the create)"),
            observation,
            attempt,
        )
    if failure == QUOTA_EXHAUSTED_FAILURE and chosen is not None:
        return _finish_requeue(
            replace(state, cache_retry_shape=None),
            RetryPlan(True, f"requeuing {chosen.provider} capacity (GPU quota is full)"),
            observation,
            attempt,
        )
    if (
        failure == "poll_error"
        and observation.not_started
        and chosen is not None
        and chosen.provider in ("spot", "lambda")
    ):
        # A submit that timed out or errored before any GPU was assigned is queue time, not a
        # failed training attempt: requeue like a refused create, bounded by cancellation and the
        # run deadline rather than the failure budget (custom runs have none).
        return _finish_requeue(
            replace(state, cache_retry_shape=None),
            RetryPlan(True, f"requeuing {chosen.provider} capacity (submit failed before a GPU)"),
            observation,
            attempt,
        )
    if failure == "stalled" and chosen is not None:
        # a stall (worker went silent) says nothing about memory, so retry once on the SAME shape
        # from the last checkpoint. climbing to larger GPUs only re-runs a deterministic hang on
        # pricier hardware: replayed 2026-12-03, a 9B sft hang went L40S->A100->RTX Pro->H200->B200
        # for $12.05 / ~2.9 h; one same-shape retry stops at 2 attempts, $2.83 / ~70 min.
        prior = state.last_decision
        repeated = prior is not None and prior.failure == "stalled" and prior.plan.retry
        if repeated or state.infra_used >= state.infra_retries:
            plan = RetryPlan(False, "not retrying: the same-shape stall retry also stalled")
        else:
            state = replace(state, infra_used=state.infra_used + 1, cache_retry_shape=None)
            plan = RetryPlan(
                True,
                f"retrying stall on the same {chosen.gpu} @ {chosen.provider} "
                "(resume from last checkpoint)",
                state.infra_used,
            )
        return _finish(state, plan, observation, attempt)
    if failure not in CANDIDATE_RETRY_FAILURES:
        return _finish(state, RetryPlan(False, "not retrying"), observation, attempt)
    if chosen is None:
        if failure == "no_capacity":
            plan = RetryPlan(False, "not retrying: allocation reported no capacity")
        elif failure == "poll_error" and state.infra_used < state.infra_retries:
            ordinal = state.infra_used + 1
            state = replace(state, infra_used=ordinal)
            plan = RetryPlan(True, "retrying allocation (resume from last checkpoint)", ordinal)
        else:
            plan = RetryPlan(False, "not retrying")
        return _finish(state, plan, observation, attempt)
    if (
        failure in CACHE_FALLBACK_FAILURES
        and observation.managed_cache_mounted
        and not state.drop_weight_cache
        and state.cache_retries > 0
    ):
        state = replace(
            state,
            drop_weight_cache=True,
            cache_retry_shape=_candidate_shape(chosen),
        )
        return _finish(
            state,
            RetryPlan(
                True,
                f"retrying cacheless on the same {chosen.gpu} @ {chosen.provider} (resume from last checkpoint)",
            ),
            observation,
            attempt,
        )
    floor = max(state.usable_vram_floor, _candidate_usable_vram_gb(chosen))
    state = replace(state, usable_vram_floor=floor, cache_retry_shape=None)
    if candidates is not None and not any(
        _candidate_usable_vram_gb(candidate) > floor for candidate in candidates
    ):
        plan = RetryPlan(
            False, f"not retrying: no candidate has more than {floor:g} GB usable vram"
        )
    elif failure == "oom":
        if state.oom_used >= state.oom_retries:
            plan = RetryPlan(False, "not retrying: oom retry budget exhausted")
        else:
            state = replace(state, oom_used=state.oom_used + 1)
            plan = RetryPlan(
                True,
                f"retrying on a strictly larger GPU (> {floor:g} GB usable vram; resume from last checkpoint)",
            )
    elif state.infra_used >= state.infra_retries:
        plan = RetryPlan(False, "not retrying: infrastructure retry budget exhausted")
    else:
        ordinal = state.infra_used + 1
        state = replace(state, infra_used=ordinal)
        plan = RetryPlan(
            True,
            f"retrying on a strictly larger GPU (> {floor:g} GB usable vram; resume from last checkpoint)",
            ordinal,
        )
    return _finish(state, plan, observation, attempt)


def retry_candidate_from_remote(remote: object) -> _PersistedCandidate:
    if not isinstance(remote, dict):
        raise ValueError("persisted retry candidate is missing")
    provider, gpu = remote.get("provider"), remote.get("allocated_gpu")
    count, usable = remote.get("allocated_gpu_count"), remote.get("allocated_usable_vram_gb")
    if (
        not isinstance(provider, str)
        or not provider.strip()
        or not isinstance(gpu, str)
        or not gpu.strip()
        or isinstance(count, bool)
        or not isinstance(count, int)
        or count < 1
        or isinstance(usable, bool)
        or not isinstance(usable, (int, float))
        or not math.isfinite(float(usable))
        or usable <= 0
    ):
        raise ValueError("persisted retry candidate is missing or invalid")
    return _PersistedCandidate(provider, gpu, count, float(usable))


def require_retry_authorization_from_raw(spec: JobSpec, raw: dict, attempt: int) -> RetryState:
    from flash.runner.lifecycle import state

    if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 0:
        raise RuntimeError("attempt identity is invalid")
    try:
        retry_state = RetryState.from_snapshot(spec, raw[state._RETRY_STATE_KEY])
    except (KeyError, ValueError) as exc:
        raise RuntimeError("persisted retry state is missing or invalid") from exc
    decision = retry_state.last_decision
    if attempt > 0 and (
        decision is None or decision.attempt != attempt - 1 or decision.plan.retry is not True
    ):
        raise RuntimeError(
            f"attempt {attempt} lacks exact persisted retry authorization for attempt {attempt - 1}"
        )
    return retry_state
