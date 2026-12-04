"""Spot offers a queued run only the classes allocation kept; no paid resources."""

from __future__ import annotations

import io
import time
from types import SimpleNamespace

import pytest

import flash.runner.lifecycle.state as runner_state
from flash.core.spec import GpuSpec, JobSpec, TrainSpec
from flash.providers.core.base import Candidate
from flash.providers.nebius import jobs, queue
from flash.runner.supervise.retry_decision import RetryState
from tests.test_nebius_api import configure

RUN_ID = "flash-admissible-test"


class _Offered(Exception):
    pass


@pytest.fixture(autouse=True)
def _setup(monkeypatch, tmp_path):
    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path))
    configure(monkeypatch)
    monkeypatch.setattr(jobs, "scope_fingerprint", lambda *_: "scope")


def _spec(gpu: str = "H200") -> JobSpec:
    return JobSpec(
        run_id=RUN_ID,
        model="Qwen/Qwen3.5-9B",
        algorithm="sft",
        gpu=GpuSpec(type=gpu, provider="spot"),
        train=TrainSpec(hf_repo="org/artifacts"),
    )


def _offered_classes(monkeypatch, **kwargs) -> tuple[str, ...]:
    seen = {}

    def wait_for_price(classes, *_a, **_kw):
        seen["classes"] = tuple(classes)
        raise _Offered

    monkeypatch.setattr(queue, "wait_for_price", wait_for_price)
    with pytest.raises(_Offered):
        jobs.submit_attempt(_spec(), log=io.StringIO(), deadline_at=time.time() + 3600, **kwargs)
    return seen["classes"]


def test_queue_offers_exactly_the_classes_allocation_kept(monkeypatch):
    offered = _offered_classes(monkeypatch, admissible_gpus=("H100", "H200", "H100"))
    assert offered == ("H100", "H200")


def test_unknown_or_wrong_count_classes_are_dropped(monkeypatch):
    offered = _offered_classes(monkeypatch, admissible_gpus=("not-a-gpu", "H200"))
    assert offered == ("H200",)


def test_without_a_list_only_classes_at_least_the_allocated_size_compete(monkeypatch):
    offered = _offered_classes(monkeypatch)
    assert "H100" not in offered
    assert "H200" in offered


def _submit_kwargs(monkeypatch, candidates, retry_state):
    from flash.runner.lifecycle import attempts
    from flash.runner.supervise import execution

    runner_state._save_status(
        runner_state.RunStatus(run_id=RUN_ID, state="provisioning", spec=_spec().to_dict())
    )
    claim = attempts.reserve_verified_attempt_launch(RUN_ID)
    eligible, chosen = retry_state.select_candidate(candidates)
    captured = {}

    class Provider:
        def submit_attempt(self, spec, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(handle="h")

    monkeypatch.setattr("flash.providers.core.registry.get_provider", lambda _name: Provider())
    monkeypatch.setattr(execution, "_handle_callback", lambda *a: None)
    monkeypatch.setattr(
        "flash.runner.lifecycle.deadlines._worker_deadline_at", lambda _r: time.time() + 3600
    )
    ctx = execution._SubmitContext(
        spec=_spec(), log=io.StringIO(), runtime_secrets=None, source_snapshot={}
    )
    execution._submit_provider(
        ctx, (claim, None, None, retry_state), (eligible, chosen, None, _spec(chosen.gpu))
    )
    return chosen, captured


CANDIDATES = [
    Candidate("spot", "H100", 2.0, 80, 1),
    Candidate("spot", "RTX Pro 6000", 1.5, 96, 1),
    Candidate("spot", "H200", 2.5, 141, 1),
    Candidate("spot", "H100", 4.0, 80, 2),
    Candidate("modal", "H100", 4.8, 80, 1),
]


def test_supervisor_hands_spot_its_single_count_spot_candidates(monkeypatch):
    state = RetryState(infra_retries=3, oom_retries=2, cache_retries=1)
    chosen, kwargs = _submit_kwargs(monkeypatch, CANDIDATES, state)
    assert chosen.gpu == "H100"
    assert kwargs["_admissible_gpus"] == ("H100", "RTX Pro 6000", "H200")


def test_an_oom_vram_floor_keeps_the_smaller_card_out_of_the_spot_queue(monkeypatch):
    """Regression: a Spot run that OOMed on an H100 must not be re-offered an H100."""
    state = RetryState(infra_retries=3, oom_retries=2, cache_retries=1, usable_vram_floor=80.0)
    chosen, kwargs = _submit_kwargs(monkeypatch, CANDIDATES, state)
    assert chosen.gpu != "H100"
    assert "H100" not in kwargs["_admissible_gpus"]


def test_non_spot_providers_get_no_class_list(monkeypatch):
    state = RetryState(infra_retries=3, oom_retries=2, cache_retries=1)
    modal_only = [Candidate("modal", "H100", 4.8, 80, 1)]
    _, kwargs = _submit_kwargs(monkeypatch, modal_only, state)
    assert "_admissible_gpus" not in kwargs
