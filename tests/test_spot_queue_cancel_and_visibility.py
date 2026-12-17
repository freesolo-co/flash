"""Queued-run cancellation, cancel-vs-create races and Spot queue visibility; no paid resources."""

from __future__ import annotations

import io
import time

import pytest

import flash.runner.lifecycle.state as runner_state
import flash.runner.lifecycle.status as runner_status
import flash.runner.supervise.deploy as runner_deploy
from flash.core.spec import GpuSpec, JobSpec, TrainSpec
from flash.providers.nebius import api, client, jobs, queue, queue_board
from flash.providers.nebius.prices import Offer
from flash.runner.lifecycle.startup import record_startup_stage
from flash.runner.supervise.errors import _RunCancelled
from tests.test_nebius_api import FakeNebius, configure, labels, launch, owned_vm

RUN_ID = "flash-queue-test"


@pytest.fixture(autouse=True)
def runs_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(runner_state, "RUNS_DIR", str(tmp_path))
    configure(monkeypatch)
    monkeypatch.setattr(api, "CREATE_RECHECK_SECONDS", 0)
    return tmp_path


def _spec(run_id: str = RUN_ID) -> JobSpec:
    return JobSpec(
        run_id=run_id,
        model="Qwen/Qwen3.5-9B",
        algorithm="sft",
        gpu=GpuSpec(type="H100", provider="spot"),
        train=TrainSpec(hf_repo="org/artifacts"),
    )


def _save_run(state: str = "queued", run_id: str = RUN_ID) -> None:
    runner_state._save_status(
        runner_state.RunStatus(run_id=run_id, state=state, spec=_spec(run_id).to_dict())
    )


def _cancel_on_disk(run_id: str = RUN_ID) -> None:
    runner_status._update(run_id, "cancelled", cancel_reason="test cancel")


# --- fix 1: a queued run's cancel is immediate -------------------------------------------------


def test_queued_cancel_is_persisted_before_any_provider_cleanup(monkeypatch):
    from flash.runner.supervise import recovery

    _save_run("queued")
    seen = []

    def slow_provider_sweep(_spec):
        # the provider sweep is where minutes went; the state must already be terminal here.
        seen.append(runner_status.get_status(RUN_ID).state)

    monkeypatch.setattr(recovery, "_gc_run_sandboxes", slow_provider_sweep)
    status = runner_deploy.cancel_run(RUN_ID)
    assert seen == ["cancelled"]
    assert status.state == "cancelled"
    assert status.to_dict()["state"] == "cancelled"
    assert status.cancel_reason.startswith("cancelled by user request at ")


def test_queued_cancel_is_visible_while_cancel_waits_on_a_held_lock(monkeypatch):
    import threading

    from flash.runner.supervise import recovery
    from flash.server.platform.locks import _deploy_lock

    _save_run("queued")
    monkeypatch.setattr(recovery, "_gc_run_sandboxes", lambda _spec: None)
    lock = _deploy_lock(RUN_ID)
    lock.acquire()
    result = {}
    worker = threading.Thread(target=lambda: result.update(status=runner_deploy.cancel_run(RUN_ID)))
    try:
        worker.start()
        deadline = time.monotonic() + 10
        while runner_status.get_status(RUN_ID).state != "cancelled":
            assert time.monotonic() < deadline, "cancel was not visible while the lock was held"
            time.sleep(0.01)
        assert worker.is_alive()  # still waiting on the lock, yet already cancelled
    finally:
        lock.release()
        worker.join(10)
    assert result["status"].state == "cancelled"


def test_run_cleanup_deletes_only_that_runs_vms(monkeypatch):
    """A run's cancel lists the project's VMs once and deletes only its own."""
    fake = FakeNebius()
    monkeypatch.setattr(client, "call", fake)
    monkeypatch.setattr(api, "call", fake)
    project = next(iter(fake.instances))
    fake.instances[project] = [
        owned_vm(id=f"computeinstance-other{index}") for index in range(50)
    ] + [owned_vm(id="computeinstance-mine", labels=labels(run_id=RUN_ID))]
    found = api.list_instances(run_id=RUN_ID)
    assert [item["metadata"]["id"] for item in found] == ["computeinstance-mine"]

    terminated = []
    monkeypatch.setattr(api, "terminate", terminated.append)
    from flash.providers.core.registry import get_provider

    get_provider("spot").terminate_run(RUN_ID)
    assert terminated == ["computeinstance-mine"]


# --- fix 2: no VM once a run is cancelled ------------------------------------------------------


def test_cancel_during_payload_build_creates_no_vm(monkeypatch):
    """Regression: flash-1794908910-4696240d logged its cancel, then still launched and booted."""
    _save_run("provisioning")
    from flash import runtime_capsule

    def capsule_while_cancelled(*_a):
        _cancel_on_disk()
        return b"capsule", None

    def create(**_kw):
        pytest.fail("a cancelled run must never create a Spot VM")

    monkeypatch.setattr(runtime_capsule, "build_capsule", capsule_while_cancelled)
    offer = Offer("H100", 1, 1.0, "eu-north1")
    monkeypatch.setattr(queue, "wait_for_price", lambda *a, **kw: offer)
    monkeypatch.setattr(jobs, "scope_fingerprint", lambda *_: "scope")
    monkeypatch.setattr(jobs, "build_payload", lambda *a, **kw: {"payload": True})
    monkeypatch.setattr(jobs, "worker_image_for_gpu", lambda gpu: "worker")
    monkeypatch.setattr(api, "create", create)
    with pytest.raises(_RunCancelled):
        jobs.submit_attempt(_spec(), log=io.StringIO(), deadline_at=time.time() + 3600)


def _supervisor_callback(monkeypatch):
    """The real handle callback the supervisor passes to ``submit_attempt``."""
    from flash.providers.core.base import Candidate
    from flash.providers.nebius import handles, provider
    from flash.runner.lifecycle import attempts
    from flash.runner.supervise import execution

    monkeypatch.setattr(handles, "require_scope", lambda _h: None)
    monkeypatch.setattr(provider, "require_scope", lambda _h: None)
    claim = attempts.reserve_verified_attempt_launch(RUN_ID)
    assert claim is not None
    ctx = execution._SubmitContext(
        spec=_spec(), log=io.StringIO(), runtime_secrets=None, source_snapshot={}
    )
    chosen = Candidate("spot", "H100", 1.2, 80, 1)
    return execution._handle_callback(ctx, (claim, None, None, None), (None, chosen, None, None))


def _late_vm_after_cancel(monkeypatch, *, terminate):
    from flash import runtime_capsule
    from flash.runner.supervise.errors import _TerminalHandleRace

    _save_run("provisioning")
    on_handle = _supervisor_callback(monkeypatch)
    offer = Offer("H100", 1, 1.0, "eu-north1")
    monkeypatch.setattr(queue, "wait_for_price", lambda *a, **kw: offer)
    monkeypatch.setattr(jobs, "scope_fingerprint", lambda *_: "scope")
    monkeypatch.setattr(jobs, "build_payload", lambda *a, **kw: {"payload": True})
    monkeypatch.setattr(jobs, "worker_image_for_gpu", lambda gpu: "worker")
    monkeypatch.setattr(runtime_capsule, "build_capsule", lambda *_a: (b"capsule", None))

    def create(**_kw):
        _cancel_on_disk()  # the cancel lands while the create request is in flight
        return "computeinstance-late"

    monkeypatch.setattr(api, "create", create)
    monkeypatch.setattr(api, "terminate", terminate)
    monkeypatch.setattr(api, "get_instance", lambda *_a, **_kw: None)
    with pytest.raises((_TerminalHandleRace, client.NebiusApiError)):
        jobs.submit_attempt(
            _spec(), log=io.StringIO(), on_handle=on_handle, deadline_at=time.time() + 3600
        )
    status = runner_status.get_status(RUN_ID)
    assert status.state == "cancelled"
    return status


def test_vm_created_while_cancel_lands_is_terminated(monkeypatch):
    from flash.runner.lifecycle.cleanup import _snapshot_cleanup_remotes

    terminated = []
    status = _late_vm_after_cancel(monkeypatch, terminate=terminated.append)
    assert "computeinstance-late" in terminated
    assert status.remote is None  # confirmed gone: nothing left to clean up
    assert _snapshot_cleanup_remotes(RUN_ID) == []


def test_late_vm_whose_teardown_fails_stays_a_durable_cleanup_target(monkeypatch):
    from flash.runner.lifecycle.cleanup import _snapshot_cleanup_remotes

    def terminate(_vm):
        raise client.NebiusApiError("Nebius deletion is not confirmed")

    status = _late_vm_after_cancel(monkeypatch, terminate=terminate)
    # the unconfirmed VM stays named twice over: as a cleanup obligation and as the remote a
    # re-issued cancel tears down.
    targets = _snapshot_cleanup_remotes(RUN_ID)
    assert [target.get("instance_id") for target in targets] == ["computeinstance-late"]
    assert status.remote["instance_id"] == "computeinstance-late"


def test_queue_never_returns_an_offer_once_cancelled(monkeypatch):
    _save_run("queued")
    offer = Offer("H100", 1, 1.0, "eu-north1")

    def offers_while_cancelled(**_kw):
        _cancel_on_disk()
        return [offer]

    monkeypatch.setattr(queue, "affordable_offers", offers_while_cancelled)
    monkeypatch.setattr(queue, "slot_available", lambda *a, **kw: True)
    with pytest.raises(_RunCancelled):
        queue.wait_for_price("H100", RUN_ID, deadline_at=time.time() + 600, log=io.StringIO())
    assert runner_status.get_status(RUN_ID).state == "cancelled"


def test_handle_persistence_refuses_a_cancelled_run():
    """The last line of defence: a VM whose handle arrives after the cancel is never adopted."""
    from flash.runner.lifecycle import attempts

    _save_run("provisioning")
    claim = attempts.reserve_verified_attempt_launch(RUN_ID)
    assert claim is not None
    _cancel_on_disk()
    assert not attempts.persist_claimed_remote(RUN_ID, claim, {"provider": "spot"})
    assert runner_status.get_status(RUN_ID).remote is None


# --- fix 3: queue reason, position and ETA ------------------------------------------------------


def _wait_once(monkeypatch, *, offers=(), quota=True, run_id=RUN_ID):
    """Run one queue pass, then cancel during the pause so the call returns."""
    now = [10_000.0]
    monkeypatch.setattr(queue.time, "time", lambda: now[0])
    monkeypatch.setattr(queue_board.time, "time", lambda: now[0])

    def sleep(seconds):
        now[0] += seconds
        _cancel_on_disk(run_id)

    monkeypatch.setattr(queue.time, "sleep", sleep)
    monkeypatch.setattr(queue, "affordable_offers", lambda **kw: list(offers))

    def slot_available(*_a, **_kw):
        if quota is None:  # the instance listing is down
            raise client.NebiusApiError("Nebius operation failed or timed out")
        return quota

    monkeypatch.setattr(queue, "slot_available", slot_available)
    seen = {}

    real_record = record_startup_stage

    def record(run, stage, **kw):
        real_record(run, stage, **kw)
        seen["startup"] = runner_status.get_status(run).to_dict()["startup"]

    import flash.runner.lifecycle.startup as startup

    monkeypatch.setattr(startup, "record_startup_stage", record)
    log = io.StringIO()
    with pytest.raises(_RunCancelled):
        queue.wait_for_price(("H100", "H200"), run_id, deadline_at=now[0] + 3600, log=log)
    return log.getvalue(), seen["startup"]


def test_quota_refusal_is_the_queue_reason_with_position_and_unknown_eta(monkeypatch):
    _save_run("queued")
    now = [9_500.0]
    monkeypatch.setattr(queue_board.time, "time", lambda: now[0])
    queue_board.join("flash-earlier", ("H100",))  # an earlier H100 run is ahead of us
    queue_board.join("flash-h200-only", ("H200",))  # overlaps via H200
    queue_board.join("flash-other-class", ("A100",))  # does not compete
    queue_board.record_quota_refusal("H100")
    text, startup = _wait_once(monkeypatch)

    assert "Spot queued (GPU quota full: Nebius refused a Flash create for GPU quota" in text
    assert "position 3 of 3 among Flash Spot runs waiting for these GPUs" in text
    assert "ETA unknown" in text
    queue_view = startup["queue"]
    assert queue_view["reason"] == "gpu_quota_full"
    assert queue_view["position"] == 3
    assert queue_view["waiting"] == 3
    assert queue_view["eta_seconds"] is None
    assert queue_view["eta"].startswith("ETA unknown")
    assert startup["stage"] == "waiting_for_gpu"
    assert "GPU quota full; position 3 of 3; ETA unknown" in startup["detail"]
    # still queued: no cold-start expectation yet
    assert "typical_cold_start" not in startup
    # the cancel removed the run from the board
    assert queue_board.view(RUN_ID) is None


def test_no_affordable_offer_is_reported_as_price_cap(monkeypatch):
    _save_run("queued")
    text, startup = _wait_once(monkeypatch)
    assert "Spot queued (waiting for a lower Spot price: no Nebius Spot price is listed" in text
    assert "position 1 of 1" in text
    assert startup["queue"]["reason"] == "no_gpu_below_price_cap"


def test_affordable_offer_without_a_free_slot_is_reported_as_quota(monkeypatch):
    _save_run("queued")
    offer = Offer("H100", 1, 1.0, "eu-north1")
    text, startup = _wait_once(monkeypatch, offers=[offer], quota=False)
    assert "Spot queued (GPU quota full: every Nebius region" in text
    assert startup["queue"]["reason"] == "gpu_quota_full"


def test_quota_lookup_failure_is_not_reported_as_quota_full(monkeypatch):
    _save_run("queued")
    offer = Offer("H100", 1, 1.0, "eu-north1")
    text, startup = _wait_once(monkeypatch, offers=[offer], quota=None)
    assert "Spot queued (Spot market temporarily unreadable:" in text
    assert "GPU quota full" not in text
    assert startup["queue"]["reason"] == "capacity_lookup_failed"


def test_eta_comes_from_recent_allocations_and_stays_coarse(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(queue_board.time, "time", lambda: now[0])
    for run_id, joined_at in (("a", 0.0), ("b", 1.0), ("me", 2.0), ("later", 3.0)):
        now[0] = joined_at
        queue_board.join(run_id, ("H100",))
    now[0] = 100.0
    queue_board.leave("a", allocated=True, gpu="H100")
    now[0] = 1800.0
    queue_board.leave("b", allocated=True, gpu="H100")
    queue_board.leave("later", allocated=False)  # a cancel is not an allocation
    now[0] = 3700.0
    view = queue_board.join("me", ("H100",))
    assert (view.position, view.waiting, view.recent_allocations) == (1, 1, 2)
    # 2 allocations over the last 3600 s, position 1 -> 1800 s
    assert view.eta_seconds() == pytest.approx(1800.0)
    assert view.eta_short() == "ETA roughly 30 min"
    assert "rough: 2 queued Flash Spot runs got a GPU in the last 60 min" in view.eta_text()
    public = view.public("no_gpu_below_price_cap", "detail")
    assert public["eta_seconds"] == 1800


def test_stale_waiters_do_not_hold_positions(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(queue_board.time, "time", lambda: now[0])
    queue_board.join("crashed", ("H100",))
    now[0] = queue_board.STALE_AFTER_S + 10
    view = queue_board.join("me", ("H100",))
    assert (view.position, view.waiting) == (1, 1)


def test_cold_start_hint_only_after_a_gpu_is_assigned():
    from flash.cli.ui.render import run_status

    _save_run("queued")
    record_startup_stage(
        RUN_ID,
        "waiting_for_gpu",
        extra="Spot: GPU quota full; position 2 of 4; ETA unknown",
        queue={"reason": "gpu_quota_full", "reason_detail": "x", "eta": "ETA unknown"},
    )
    queued = runner_status.get_status(RUN_ID).to_dict()
    assert "typical_cold_start" not in queued["startup"]
    panel = run_status(queued)
    assert "position 2 of 4" in panel
    assert "cold start typically" not in panel
    assert "ETA unknown" in panel

    record_startup_stage(RUN_ID, "allocating_gpu")
    assert "typical_cold_start" not in runner_status.get_status(RUN_ID).to_dict()["startup"]

    record_startup_stage(RUN_ID, "booting_instance", attempt=0)
    booting = runner_status.get_status(RUN_ID).to_dict()
    assert booting["startup"]["typical_cold_start"] == "10-12 minutes"
    assert "queue" not in booting["startup"]
    assert "cold start typically takes 10-12 minutes" in run_status(booting)


def test_created_vm_leaves_the_queue_and_counts_as_an_allocation(monkeypatch):
    _save_run("provisioning")
    queue_board.join(RUN_ID, ("H100",))
    from flash import runtime_capsule

    offer = Offer("H100", 1, 1.0, "eu-north1")
    monkeypatch.setattr(queue, "wait_for_price", lambda *a, **kw: offer)
    monkeypatch.setattr(jobs, "scope_fingerprint", lambda *_: "scope")
    monkeypatch.setattr(jobs, "build_payload", lambda *a, **kw: {"payload": True})
    monkeypatch.setattr(jobs, "worker_image_for_gpu", lambda gpu: "worker")
    monkeypatch.setattr(runtime_capsule, "build_capsule", lambda *_a: (b"capsule", None))
    monkeypatch.setattr(api, "create", lambda **kw: "computeinstance-ok")
    monkeypatch.setattr(api, "terminate", lambda _vm: None)

    class _Stop(Exception):
        pass

    def poll(*_a, **_kw):
        raise _Stop

    def on_handle(_handle):
        return None

    monkeypatch.setattr(jobs, "poll", poll)
    log = io.StringIO()
    with pytest.raises(_Stop):
        jobs.submit_attempt(_spec(), log=log, on_handle=on_handle, deadline_at=time.time() + 3600)
    assert "Spot: Nebius created 1x H100 in eu-north1 (computeinstance-ok)" in log.getvalue()
    assert queue_board.view(RUN_ID) is None
    assert [gpu for _, gpu in queue_board._load(queue_board._path())["allocations"]] == ["H100"]


def test_quota_refusal_is_recorded_and_logged_as_a_requeue(monkeypatch):
    from flash.providers.core.base import CapacityUnavailableError
    from flash.runner.supervise import execution

    fake = FakeNebius()
    fake.create_error = client.NebiusApiError(
        code="ResourceExhausted", exhausted=client.EXHAUSTED_QUOTA
    )
    monkeypatch.setattr(client, "call", fake)
    monkeypatch.setattr(api, "call", fake)
    with pytest.raises(CapacityUnavailableError) as error:
        launch(monkeypatch)
    assert "quota" in error.value.cause.lower()
    assert queue_board._load(queue_board._path())["quota_refusals"].keys() == {"H200"}

    queue_board.join("flash-ahead", ("H100",))
    queue_board.join(RUN_ID, ("H100", "H200"))
    detail = f"provider refused the create for capacity (CapacityUnavailableError after {error.value.cause})"
    line = execution._spot_requeue_line(RUN_ID, 3, detail)
    assert line.startswith(
        "Spot attempt 3: provider refused (quota full); back in the queue at position 2 of 2; "
        "nothing was provisioned or billed"
    )
    assert "failed" not in line.splitlines()[0]


def test_stockout_is_queued_and_logged_as_out_of_stock_not_quota(monkeypatch):
    """2026-12-16: Nebius stock-outs read "GPU quota full" while every account had quota to spare."""
    from flash.providers.core.base import CapacityUnavailableError
    from flash.runner.supervise import execution

    fake = FakeNebius()
    fake.create_error = client.NebiusApiError(
        code="ResourceExhausted", exhausted=client.EXHAUSTED_STOCK
    )
    monkeypatch.setattr(client, "call", fake)
    monkeypatch.setattr(api, "call", fake)
    with pytest.raises(CapacityUnavailableError) as error:
        launch(monkeypatch)
    assert "quota" not in error.value.cause.lower()
    board = queue_board._load(queue_board._path())
    assert board["quota_refusals"] == {}
    assert board["stockouts"].keys() == {"H200"}

    detail = f"provider refused the create for capacity (CapacityUnavailableError after {error.value.cause})"
    line = execution._spot_requeue_line(RUN_ID, 3, detail)
    assert line.startswith("Spot attempt 3: provider refused (capacity);")
    assert "quota" not in line.lower()

    queue_board.join(RUN_ID, ("H200",))
    reason, text = queue._queue_reason(False, False, queue_board.view(RUN_ID))
    assert reason == queue_board.REASON_STOCK == "spot_out_of_stock"
    assert "in stock" in text
    assert "not a quota limit" in text
    assert queue_board.status_extra(None, reason) == "Spot: Spot GPUs out of stock"


def test_account_refusal_is_a_distinct_visible_requeue_not_capacity(monkeypatch):
    """An account refusal must never read as "capacity" or "no GPU below the price cap"."""
    from flash.providers.core import registry
    from flash.providers.core.base import Candidate, CapacityUnavailableError
    from flash.runner.lifecycle import deadlines
    from flash.runner.supervise import execution

    run_id = "test"  # the run tests.test_nebius_api.launch creates for
    _save_run("provisioning", run_id=run_id)
    fake = FakeNebius()
    fake.create_error = client.NebiusApiError(code="PermissionDenied")
    monkeypatch.setattr(client, "call", fake)
    monkeypatch.setattr(api, "call", fake)
    with pytest.raises(CapacityUnavailableError) as error:
        launch(monkeypatch)
    expected = (
        "provider refused: account billing problem (account permission or authentication "
        "refused); an operator must fix the provider account"
    )
    assert error.value.cause.startswith(expected)
    assert error.value.definitive is True
    assert queue_board._load(queue_board._path())["quota_refusals"] == {}
    assert runner_status.get_status(run_id).error.startswith(expected)

    class _Provider:
        def submit_attempt(self, *_a, **_kw):
            raise error.value

    monkeypatch.setattr(registry, "get_provider", lambda _name: _Provider())
    monkeypatch.setattr(execution, "_handle_callback", lambda *a: None)
    monkeypatch.setattr(deadlines, "_worker_deadline_at", lambda *a: time.time() + 3600)
    ctx = execution._SubmitContext(
        spec=_spec(run_id), log=io.StringIO(), runtime_secrets=None, source_snapshot={}
    )
    claim = type("Claim", (), {"attempt": 2})()
    result, not_started = execution._submit_provider(
        ctx, (claim, None, {}, None), (None, Candidate("spot", "H100", 1.2, 80, 1), None, _spec())
    )
    # still a requeued infra refusal: never a model failure, never charged
    assert (result.failure, not_started) == ("no_capacity", True)
    assert "for capacity" not in result.detail
    loud = execution._spot_requeue_line(run_id, 2, result.detail)
    assert loud.startswith(execution.ACCOUNT_REFUSAL_BANNER)
    assert expected in loud.splitlines()[0]
    assert "(capacity)" not in loud
    quiet = execution._spot_requeue_line(run_id, 3, result.detail, loud=False)
    assert "\n" not in quiet
    assert expected in quiet

    text, startup = _wait_once(monkeypatch, run_id=run_id)
    assert "price cap" not in text
    assert "Spot queued (provider account billing problem: provider refused: account" in text
    assert startup["queue"]["reason"] == queue_board.REASON_ACCOUNT

    # a created VM clears it; the run then shows no stale account error
    _save_run("provisioning", run_id=run_id)
    runner_status._update(run_id, "provisioning", error=error.value.cause)
    from flash.providers.nebius.queue import set_account_error

    set_account_error(run_id, None)
    assert runner_status.get_status(run_id).error is None


def test_unknown_create_outcome_never_claims_nothing_was_billed(monkeypatch):
    from flash.providers.core.base import CapacityUnavailableError
    from flash.runner.supervise import execution

    fake = FakeNebius()
    fake.create_error = client.NebiusApiError("Nebius operation failed or timed out")
    monkeypatch.setattr(client, "call", fake)
    monkeypatch.setattr(api, "call", fake)
    with pytest.raises(CapacityUnavailableError) as error:
        launch(monkeypatch)
    assert error.value.definitive is False

    class _Provider:
        def submit_attempt(self, *_a, **_kw):
            raise error.value

    from flash.providers.core import registry
    from flash.providers.core.base import Candidate

    monkeypatch.setattr(registry, "get_provider", lambda _name: _Provider())
    ctx = execution._SubmitContext(
        spec=_spec(), log=io.StringIO(), runtime_secrets=None, source_snapshot={}
    )
    monkeypatch.setattr(execution, "_handle_callback", lambda *a: None)
    from flash.runner.lifecycle import deadlines

    monkeypatch.setattr(deadlines, "_worker_deadline_at", lambda *a: time.time() + 3600)
    claim = type("Claim", (), {"attempt": 2})()
    chosen = Candidate("spot", "H100", 1.2, 80, 1)
    result, not_started = execution._submit_provider(
        ctx, (claim, None, {}, None), (None, chosen, None, _spec())
    )
    assert result.failure == "no_capacity"
    assert not_started
    assert result.detail.startswith(execution.UNKNOWN_CREATE_DETAIL)
    line = execution._spot_requeue_line(RUN_ID, 2, result.detail)
    head = line.splitlines()[0]
    assert head.startswith("Spot attempt 2: create outcome unknown and no VM has appeared; ")
    assert "any late VM will be deleted before the next attempt creates one" in head
    assert "nothing was provisioned" not in line
    assert "billed" not in head


def test_definitive_refusal_keeps_the_nothing_billed_assurance():
    from flash.providers.core.base import CapacityUnavailableError
    from flash.runner.supervise import execution

    refusal = CapacityUnavailableError(
        "Nebius refused the Spot create (nebius InvalidArgument); requeuing"
    )
    assert refusal.definitive is True
    line = execution._spot_requeue_line(
        RUN_ID,
        1,
        "provider refused the create for capacity (CapacityUnavailableError after nebius InvalidArgument)",
    )
    assert line.startswith("Spot attempt 1: provider refused (capacity); back in the queue")
    assert "nothing was provisioned or billed" in line.splitlines()[0]


def _eta_for(monkeypatch, allocated_gpus, waiter_gpus):
    now = [0.0]
    monkeypatch.setattr(queue_board.time, "time", lambda: now[0])
    for index, gpu in enumerate(allocated_gpus):
        now[0] = float(index)
        queue_board.join(f"done-{index}", (gpu,))
        now[0] = 600.0 * (index + 1)
        queue_board.leave(f"done-{index}", allocated=True, gpu=gpu)
    now[0] = 3600.0
    return queue_board.join("waiter", waiter_gpus)


def test_h100_allocations_say_nothing_about_an_h200_only_wait(monkeypatch):
    view = _eta_for(monkeypatch, ["H100", "H100", "H100"], ("H200",))
    assert view.recent_allocations == 0
    assert view.eta_seconds() is None
    assert view.eta_short() == "ETA unknown"


def test_h200_allocations_estimate_an_h200_wait(monkeypatch):
    view = _eta_for(monkeypatch, ["H200", "H100", "H200"], ("H200",))
    assert view.recent_allocations == 2
    assert view.eta_seconds() is not None


def test_a_wait_for_h100_or_h200_uses_both_classes(monkeypatch):
    view = _eta_for(monkeypatch, ["H100", "H200", "A100"], ("H100", "H200"))
    assert view.recent_allocations == 2
    assert view.eta_seconds() is not None
