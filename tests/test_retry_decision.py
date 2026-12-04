"""Focused retry policy, snapshot, and atomic decision tests."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace

import pytest

from flash.core.spec import GpuSpec, JobSpec
from flash.providers.core.base import Candidate
from flash.runner.lifecycle import attempts, state, status
from flash.runner.lifecycle.attempts import decide_attempt_failure
from flash.runner.supervise.retry_decision import (
    FailureObservation,
    PersistedRetryDecision,
    RetryPlan,
    RetryState,
    _candidate_usable_vram_gb,
    _strictly_larger_candidates,
    transition_failure,
)


def _spec(run_id: str = "retry-decision", *, max_retries: int = 2) -> JobSpec:
    return JobSpec(
        run_id=run_id,
        model="Qwen/Qwen3.5-9B",
        algorithm="sft",
        gpu=GpuSpec(max_retries=max_retries),
    )


def _candidate(provider: str, gpu: str, vram: float, count: int = 1) -> Candidate:
    return Candidate(provider, gpu, 1.0, vram, count)


def _observe(failure: str, chosen=None, candidates=(), *, cache=False) -> FailureObservation:
    return FailureObservation(failure, chosen, candidates, cache)


@pytest.mark.parametrize("failure", ["poll_error", "no_capacity", "oom"])
def test_candidate_bound_failures_select_only_strictly_larger_candidates(failure):
    small = _candidate("modal", "A100 SXM", 80)
    equal = _candidate("modal", "H100", 80)
    larger = _candidate("modal", "RTX Pro 6000", 96)
    retry_state, plan = transition_failure(
        RetryState(2, 2, 1),
        _observe(failure, small, (small, equal, larger)),
        attempt=0,
    )

    survivors, chosen = retry_state.select_candidate((equal, larger))

    assert plan.retry
    assert survivors == (larger,)
    assert chosen is larger
    assert retry_state.usable_vram_floor == 80
    assert retry_state.oom_used == (1 if failure == "oom" else 0)
    assert retry_state.infra_used == (0 if failure == "oom" else 1)
    restored = RetryState.from_snapshot(_spec(), retry_state.to_snapshot())
    assert restored.select_candidate((equal, larger)) == ((larger,), larger)


@pytest.mark.parametrize(
    ("requeue", "provider"),
    [("quota_exhausted", "modal"), ("no_capacity", "spot"), ("no_capacity", "lambda")],
)
def test_a_requeue_between_stalls_does_not_grant_a_second_stall_retry(requeue, provider):
    """stalled -> quota/capacity requeue (nothing provisioned) -> stalled: the second stall stops,
    and the requeue itself still retries."""
    chosen = _candidate(provider, "H100", 80)
    retry_state, plan = transition_failure(
        RetryState(5, 2, 1), _observe("stalled", chosen, (chosen,)), attempt=0
    )
    assert plan.retry
    for attempt in (1, 2):  # repeated refusals between the two paid attempts
        retry_state, plan = transition_failure(
            retry_state, _observe(requeue, chosen, (chosen,)), attempt=attempt
        )
        assert plan.retry
        assert retry_state.infra_used == 1
    retry_state, plan = transition_failure(
        retry_state, _observe("stalled", chosen, (chosen,)), attempt=3
    )
    assert not plan.retry
    assert "also stalled" in plan.action


def test_a_requeue_without_a_prior_stall_is_recorded_as_itself():
    chosen = _candidate("modal", "H100", 80)
    retry_state, _ = transition_failure(
        RetryState(5, 2, 1), _observe("quota_exhausted", chosen, (chosen,)), attempt=0
    )
    assert retry_state.last_decision.failure == "quota_exhausted"
    retry_state, plan = transition_failure(
        retry_state, _observe("stalled", chosen, (chosen,)), attempt=1
    )
    assert plan.retry


def test_candidate_bound_failure_stops_when_only_equal_vram_remains():
    failed = _candidate("modal", "A100 SXM", 80)
    equal = _candidate("modal", "H100", 80)
    retry_state, plan = transition_failure(
        RetryState(2, 2, 1),
        _observe("poll_error", failed, (failed, equal)),
        attempt=0,
    )

    assert not plan.retry
    assert retry_state.select_candidate((equal,))[1] is None


def test_stall_retries_once_on_the_same_shape():
    failed = _candidate("modal", "L40S", 48)
    larger = _candidate("modal", "A100 SXM", 80)
    retry_state, plan = transition_failure(
        RetryState(2, 2, 1),
        _observe("stalled", failed, (failed, larger)),
        attempt=0,
    )

    assert plan.retry
    assert "same L40S" in plan.action
    assert retry_state.infra_used == 1
    # the VRAM floor is not raised: the failed shape stays eligible and keeps allocator order.
    assert retry_state.select_candidate((failed, larger)) == ((failed, larger), failed)

    retry_state, plan = transition_failure(
        retry_state,
        _observe("stalled", failed, (failed, larger)),
        attempt=1,
    )
    assert not plan.retry
    assert "also stalled" in plan.action


def test_retry_selection_preserves_allocator_order_among_larger_candidates():
    failed = _candidate("modal", "L4", 24)
    first = _candidate("modal", "H100", 80)
    second = _candidate("modal", "RTX Pro 6000", 96)
    retry_state, _ = transition_failure(
        RetryState(2, 2, 1),
        _observe("stalled", failed, (failed, first, second)),
        attempt=0,
    )

    assert retry_state.select_candidate((first, second)) == ((first, second), first)


def test_candidate_less_poll_error_retries_but_no_capacity_stops():
    state_after_poll, poll_plan = transition_failure(
        RetryState(2, 2, 1),
        _observe("poll_error", None, None),
        attempt=0,
    )
    state_after_capacity, capacity_plan = transition_failure(
        RetryState(2, 2, 1),
        _observe("no_capacity", None, None),
        attempt=0,
    )

    assert poll_plan.retry
    assert state_after_poll.infra_used == 1
    assert not capacity_plan.retry
    assert state_after_capacity.infra_used == 0


def test_cache_fallback_is_exact_one_shot_and_consumption_is_derived():
    chosen = _candidate("modal", "H100", 80, 2)
    retry_state, plan = transition_failure(
        RetryState(2, 2, 1),
        _observe("poll_error", chosen, (chosen,), cache=True),
        attempt=0,
    )

    assert plan.retry
    assert retry_state.drop_weight_cache
    assert retry_state.cache_retry_shape == ("modal", "H100", 2)
    assert "cache_used" not in retry_state.to_snapshot()
    assert retry_state.select_candidate((chosen,))[1] is chosen


def test_cache_retry_shape_does_not_fall_through_when_exact_shape_disappears():
    exact = _candidate("modal", "H100", 80, 2)
    larger = _candidate("modal", "B200", 180)
    retry_state = replace(
        RetryState(2, 2, 1),
        drop_weight_cache=True,
        cache_retry_shape=("modal", "H100", 2),
    )

    assert retry_state.select_candidate((larger,)) == ((larger,), None)
    assert retry_state.select_candidate((exact, larger)) == ((exact, larger), exact)


def test_retry_floor_uses_executed_width_scale():
    failed = _candidate("modal", "L4", 24, 2)
    larger = _candidate("modal", "A100 SXM 40GB", 40)
    retry_state, plan = transition_failure(
        RetryState(0, 1, 0),
        _observe("oom", failed, (failed, larger)),
        attempt=0,
    )

    assert plan.retry
    assert retry_state.usable_vram_floor == pytest.approx(_candidate_usable_vram_gb(failed))
    assert _strictly_larger_candidates((larger,), retry_state.usable_vram_floor) == (larger,)


def test_snapshot_round_trip_uses_one_nested_decision_and_is_frozen():
    spec = _spec()
    decision = PersistedRetryDecision(0, "job_failed", RetryPlan(False, "not retrying"))
    retry_state = replace(RetryState.initial_for_spec(spec), last_decision=decision)

    snapshot = retry_state.to_snapshot()
    restored = RetryState.from_snapshot(spec, snapshot)

    assert snapshot["last_decision"] == {
        "attempt": 0,
        "failure": "job_failed",
        "plan": {"retry": False, "action": "not retrying", "infra_retry_ordinal": None},
    }
    assert restored.persisted_plan(0) == decision.plan
    with pytest.raises(FrozenInstanceError):
        restored.infra_used = 1


@pytest.mark.parametrize(
    "mutation",
    [
        lambda snapshot: snapshot.update(last_decision=[]),
        lambda snapshot: snapshot["last_decision"].update(attempt=True),
        lambda snapshot: snapshot["last_decision"]["plan"].update(retry=1),
        lambda snapshot: snapshot.update(cache_retry_shape=["modal", "H100"]),
        lambda snapshot: snapshot.update(drop_weight_cache="yes"),
    ],
)
def test_snapshot_validation_rejects_invalid_typed_state(mutation):
    spec = _spec()
    snapshot = replace(
        RetryState.initial_for_spec(spec),
        last_decision=PersistedRetryDecision(0, "job_failed", RetryPlan(False, "not retrying")),
    ).to_snapshot()
    mutation(snapshot)

    with pytest.raises(ValueError, match="persisted retry state"):
        RetryState.from_snapshot(spec, snapshot)


def test_atomic_retry_cas_has_one_owner_and_reuses_persisted_plan(monkeypatch, tmp_path):
    monkeypatch.setattr(state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = _spec("atomic-retry-cas")
    state._save_status(state.RunStatus(spec.run_id, "running", spec.to_dict()))
    claim = attempts.reserve_verified_attempt_launch(spec.run_id)
    assert claim is not None
    chosen = _candidate("modal", "L4", 24)

    winner = decide_attempt_failure(
        spec.run_id,
        claim_token=claim.token,
        expected_remote=None,
        observation=_observe("stalled", chosen, (chosen, _candidate("modal", "H100", 80))),
        attempt=0,
    )
    stale = decide_attempt_failure(
        spec.run_id,
        claim_token=claim.token,
        expected_remote=None,
        observation=_observe("job_failed", chosen, (chosen,)),
        attempt=0,
    )

    assert winner is not None
    assert winner.retry
    assert stale is None
    persisted = RetryState.from_snapshot(
        spec,
        status._load_status_json(spec.run_id)[state._RETRY_STATE_KEY],
    )
    assert persisted.last_decision is not None
    assert persisted.last_decision.failure == "stalled"


@pytest.mark.parametrize("budget", [0, 2, 5])
def test_preemption_is_terminal_without_spending_retry_budget(budget):
    chosen = _candidate("modal", "L4", 24)
    larger = _candidate("modal", "H100", 80)
    original = replace(RetryState(budget, 2, 1), usable_vram_floor=12)
    updated, plan = transition_failure(
        original, _observe("job_preempted", chosen, (chosen, larger)), attempt=0
    )
    assert not plan.retry
    assert updated.infra_used == original.infra_used
    assert updated.oom_used == original.oom_used
    assert updated.usable_vram_floor == original.usable_vram_floor
    assert updated.last_decision.failure == "job_preempted"


def test_saved_preemption_retry_cannot_authorize_a_replacement_worker():
    from flash.runner.supervise.retry_decision import require_retry_authorization_from_raw

    spec = _spec()
    old_state = replace(
        RetryState.initial_for_spec(spec),
        infra_used=1,
        last_decision=PersistedRetryDecision(
            0, "job_preempted", RetryPlan(True, "retrying after preemption", 1)
        ),
    ).to_snapshot()
    restored = RetryState.from_snapshot(spec, old_state)
    assert not restored.persisted_plan(0).retry
    assert restored.infra_used == 1
    with pytest.raises(RuntimeError, match="lacks exact persisted retry authorization"):
        require_retry_authorization_from_raw(spec, {state._RETRY_STATE_KEY: old_state}, 1)


@pytest.mark.parametrize("budget", [0, 2, 5])
def test_spot_preemption_reuses_shape_without_spending_infrastructure_budget(budget):
    chosen = _candidate("spot", "H100", 80)
    current = replace(RetryState(budget, 2, 1), usable_vram_floor=24)
    for attempt in range(budget + 1):
        current, plan = transition_failure(
            current, _observe("job_preempted", chosen, (chosen,)), attempt=attempt
        )
        assert plan.retry
        assert current.infra_used == 0
        assert current.oom_used == 0
        assert current.usable_vram_floor == 24
        assert current.select_candidate((chosen,))[1] == chosen


@pytest.mark.parametrize("cache", [False, True])
@pytest.mark.parametrize("budget", [0, 2, 5])
def test_spot_capacity_refusal_requeues_same_shape_without_spending_budget(budget, cache):
    # Spot refusing a create for quota/capacity used to end the run (UnreconciledCreateError).
    chosen = _candidate("spot", "H100", 80)
    larger = _candidate("spot", "H200", 141)
    current = replace(RetryState(budget, 2, 1), usable_vram_floor=24)
    for attempt in range(budget + 3):
        current, plan = transition_failure(
            current, _observe("no_capacity", chosen, (chosen, larger), cache=cache), attempt=attempt
        )
        assert plan.retry
        assert plan.infra_retry_ordinal is None
        assert "requeuing spot capacity" in plan.action
        assert current.infra_used == 0
        assert not current.drop_weight_cache
        assert current.usable_vram_floor == 24
        assert current.select_candidate((chosen, larger))[1] == chosen


def test_modal_no_capacity_keeps_existing_policy():
    chosen = _candidate("modal", "H100", 80)
    larger = _candidate("modal", "H200", 141)
    current, plan = transition_failure(
        RetryState(2, 2, 1), _observe("no_capacity", chosen, (chosen, larger)), attempt=0
    )
    assert plan.retry
    assert plan.infra_retry_ordinal == 1
    assert current.infra_used == 1
    assert "strictly larger" in plan.action


def test_spot_preemption_persists_authorization_for_replacement(monkeypatch, tmp_path):
    from flash.runner.supervise.retry_decision import require_retry_authorization_from_raw

    monkeypatch.setattr(state, "RUNS_DIR", str(tmp_path / "runs"))
    spec = _spec("spot-preemption")
    spec = replace(spec, gpu=replace(spec.gpu, spot=True))
    state._save_status(state.RunStatus(spec.run_id, "running", spec.to_dict()))
    claim = attempts.reserve_verified_attempt_launch(spec.run_id)
    chosen = _candidate("spot", "H100", 80)
    plan = decide_attempt_failure(
        spec.run_id,
        claim_token=claim.token,
        expected_remote=None,
        observation=_observe("job_preempted", chosen, (chosen,)),
        attempt=0,
    )
    assert plan.retry
    restored = require_retry_authorization_from_raw(spec, status._load_status_json(spec.run_id), 1)
    assert restored.last_decision.failure == "job_preempted"
    assert restored.infra_used == 0
    assert restored.select_candidate((chosen,))[1] == chosen


@pytest.mark.parametrize("budget", [0, 2])
def test_spot_preemption_requeues_after_retry_budget_exhaustion(budget):
    spec = replace(_spec(max_retries=budget), gpu=GpuSpec(provider="spot", max_retries=budget))
    chosen = _candidate("spot", "H100", 80, 8)
    initial = RetryState.initial_for_spec(spec)
    retry_state = replace(initial, infra_used=initial.infra_retries, usable_vram_floor=40)
    for attempt in range(10):
        retry_state, plan = transition_failure(
            retry_state, _observe("job_preempted", chosen, (chosen,)), attempt=attempt
        )
        retry_state = RetryState.from_snapshot(spec, retry_state.to_snapshot())
        assert plan.retry
        assert plan.infra_retry_ordinal is None
        assert retry_state.persisted_plan(attempt) == plan
        assert retry_state.infra_used == initial.infra_retries
        assert retry_state.oom_used == 0
        assert retry_state.usable_vram_floor == 40
        assert retry_state.select_candidate((chosen,)) == ((chosen,), chosen)


def test_spot_worker_failure_is_not_treated_as_preemption():
    chosen = _candidate("spot", "H100", 80)
    _, plan = transition_failure(
        RetryState.initial_for_spec(_spec()),
        _observe("job_failed", chosen, (chosen,)),
        attempt=0,
    )
    assert not plan.retry


@pytest.mark.parametrize("provider", ["modal", "spot"])
def test_worker_retriable_fault_retries_same_shape_within_infra_budget(provider):
    """A worker-flagged GPU fault or storage stall retries on the same shape, unlike preemption."""
    chosen = _candidate(provider, "H100", 80, 2)
    current = replace(RetryState(2, 2, 1), usable_vram_floor=40)
    for attempt in range(2):
        current, plan = transition_failure(
            current, _observe("worker_retriable", chosen, (chosen,)), attempt=attempt
        )
        assert plan.retry
        assert plan.infra_retry_ordinal == attempt + 1
        assert current.infra_used == attempt + 1
        assert current.usable_vram_floor == 40
        assert current.select_candidate((chosen,))[1] == chosen
    current, plan = transition_failure(
        current, _observe("worker_retriable", chosen, (chosen,)), attempt=2
    )
    assert not plan.retry
    assert "budget exhausted" in plan.action


@pytest.mark.parametrize(
    ("failure", "reason"),
    [("boot_timeout", "never booted"), ("boot_stalled", "never became live")],
)
def test_spot_vm_that_never_booted_retries_same_shape_within_infra_budget(failure, reason):
    """An H200 (the largest Spot class) that never boots is rebid, not escalated past every GPU."""
    chosen = _candidate("spot", "H200", 141)
    current = RetryState(2, 2, 1)
    for attempt in range(2):
        current, plan = transition_failure(
            current, _observe(failure, chosen, (chosen,)), attempt=attempt
        )
        assert plan.retry
        assert reason in plan.action
        assert current.infra_used == attempt + 1
        assert current.usable_vram_floor == 0
        assert current.select_candidate((chosen,))[1] == chosen
    current, plan = transition_failure(current, _observe(failure, chosen, (chosen,)), attempt=2)
    assert not plan.retry
    assert "budget exhausted" in plan.action


def test_custom_spot_runs_get_infrastructure_retries_but_no_oom_or_cache_retries():
    spec = replace(
        _spec(max_retries=0), algorithm="custom", gpu=GpuSpec(provider="spot", max_retries=0)
    )
    initial = RetryState.initial_for_spec(spec)
    assert (initial.infra_retries, initial.oom_retries, initial.cache_retries) == (5, 0, 0)
    # without Spot's checkpoint restore and controller reconnect, a retry would lose progress.
    modal = replace(spec, gpu=GpuSpec(provider="modal", max_retries=0))
    assert RetryState.initial_for_spec(modal).infra_retries == 0
    chosen = _candidate("spot", "H100", 80)
    current, plan = transition_failure(
        initial, _observe("boot_stalled", chosen, (chosen,)), attempt=0
    )
    assert plan.retry
    assert RetryState.from_snapshot(spec, current.to_snapshot()).persisted_plan(0) == plan
    _, plan = transition_failure(
        initial, _observe("oom", chosen, (chosen, _candidate("spot", "H200", 141))), attempt=0
    )
    assert not plan.retry


def test_worker_retriable_authorization_survives_restore():
    spec = _spec(max_retries=2)
    chosen = _candidate("modal", "H100", 80, 2)
    current, plan = transition_failure(
        RetryState.initial_for_spec(spec),
        _observe("worker_retriable", chosen, (chosen,)),
        attempt=0,
    )
    assert plan.retry
    restored = RetryState.from_snapshot(spec, current.to_snapshot())
    assert restored.persisted_plan(0) == plan


def test_non_spot_preemption_stays_terminal_while_worker_faults_retry():
    chosen = _candidate("modal", "H100", 80)
    state0 = RetryState(2, 2, 1)
    _, preempted = transition_failure(
        state0, _observe("job_preempted", chosen, (chosen,)), attempt=0
    )
    _, flagged = transition_failure(
        state0, _observe("worker_retriable", chosen, (chosen,)), attempt=0
    )
    assert not preempted.retry
    assert flagged.retry


@pytest.mark.parametrize("provider", ["spot", "lambda"])
@pytest.mark.parametrize("budget", [0, 2])
def test_pre_gpu_submit_failure_requeues_without_spending_budget(provider, budget):
    chosen = _candidate(provider, "H100", 80)
    observation = FailureObservation("poll_error", chosen, (chosen,), not_started=True)
    retry_state, plan = transition_failure(RetryState(budget, budget, 0), observation, attempt=3)

    assert plan.retry
    assert "submit failed before a GPU" in plan.action
    assert plan.infra_retry_ordinal is None
    assert retry_state.infra_used == 0
    assert retry_state.usable_vram_floor == 0
    restored = RetryState.from_snapshot(_spec(max_retries=budget), retry_state.to_snapshot())
    assert restored.persisted_plan(3) == plan


def test_poll_error_after_a_gpu_started_keeps_the_retry_budget():
    chosen = _candidate("spot", "H100", 80)
    _, plan = transition_failure(
        RetryState(0, 0, 0), FailureObservation("poll_error", chosen, (chosen,)), attempt=0
    )
    assert not plan.retry
    modal = _candidate("modal", "H100", 80)
    _, plan = transition_failure(
        RetryState(0, 0, 0),
        FailureObservation("poll_error", modal, (modal,), not_started=True),
        attempt=0,
    )
    assert not plan.retry


def test_pre_gpu_requeue_requires_that_this_attempt_recorded_no_handle():
    from flash.runner.supervise.execution import _gpu_never_assigned

    assert _gpu_never_assigned(True, {}, 3)
    assert _gpu_never_assigned(True, {"attempt": 2}, 3)  # an earlier attempt's handle
    # a GPU was provisioned for this attempt, then polling or teardown raised: not pre-GPU.
    assert not _gpu_never_assigned(True, {"attempt": 3}, 3)
    assert not _gpu_never_assigned(False, {}, 3)


@pytest.mark.parametrize("budget", [0, 2])
def test_modal_quota_refusal_requeues_same_shape_without_spending_budget(budget):
    # Modal's workspace GPU quota refusing a create used to end the run as unreconciled_create.
    chosen = _candidate("modal", "H100", 80)
    larger = _candidate("modal", "H200", 141)
    current = RetryState(budget, 2, 1)
    for attempt in range(budget + 3):
        current, plan = transition_failure(
            current, _observe("quota_exhausted", chosen, (chosen, larger)), attempt=attempt
        )
        assert plan.retry
        assert plan.infra_retry_ordinal is None
        assert "GPU quota is full" in plan.action
        assert current.infra_used == 0
        assert current.select_candidate((chosen, larger))[1] == chosen


def test_quota_exhausted_is_an_infra_failure():
    from flash.runner.supervise.retry_decision import failure_class

    assert failure_class("quota_exhausted") == "infra"
