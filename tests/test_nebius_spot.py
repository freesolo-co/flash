"""Spot pricing, recovery and ownership contracts; no paid resources."""

import io
import time
from types import SimpleNamespace

import pytest

from flash.providers.core.registry import get_provider, validated_provider_preferences
from flash.providers.nebius import api, prices, queue
from flash.providers.nebius.pricing import accepts_price


@pytest.mark.parametrize(
    ("gpu", "value", "accepted"),
    [
        ("H100", "0.79", True),
        ("H100", "1.27", True),  # the customer rate is not a cap: the market decides admission
        ("H100", "2.10", True),
        ("H200", "3.20", True),
        ("L40S", "1.00", False),
        ("H100", "NaN", False),
        ("H100", "Infinity", False),
        ("H100", "-1", False),
        ("H100", True, False),
    ],
)
def test_price_caps(gpu, value, accepted):
    assert accepts_price(gpu, value, currency="usd", unit="GPU hour") is accepted


def test_an_explicit_fixed_cap_still_bounds_admission(monkeypatch):
    from dataclasses import replace
    from decimal import Decimal

    from flash.providers.nebius import pricing

    monkeypatch.setattr(pricing, "SPOT_GPUS", dict(pricing.SPOT_GPUS))
    pricing.SPOT_GPUS["H100"] = replace(pricing.SPOT_GPUS["H100"], keep_running_usd=Decimal("1.00"))
    assert accepts_price("H100", "1.00", currency="usd", unit="GPU hour")  # inclusive
    assert not accepts_price("H100", "1.01", currency="usd", unit="GPU hour")
    assert not accepts_price("H100", "0.50", currency="eur", unit="GPU hour")


def test_spot_cannot_fall_back_to_modal():
    with pytest.raises(ValueError, match="cannot fall back"):
        validated_provider_preferences(["spot", "modal"])
    assert get_provider("spot").name == "spot"
    assert not get_provider("spot").supports_weight_cache


def test_spot_structural_fit_is_one_card_only():
    from flash.providers.core.allocator import _structurally_fits

    # Spot never rents more than one card, however wide the ceiling.
    assert not _structurally_fits(("spot",), 200, 8, lambda n: n, ("H100",))
    assert not _structurally_fits(("spot",), 200, 8, lambda n: n)  # > 180 GB B200
    assert _structurally_fits(("spot",), 150, 8, lambda n: n)  # one B200


def test_queue_is_cancellable(monkeypatch):
    from flash.runner.lifecycle import status
    from flash.runner.supervise.errors import _RunCancelled

    monkeypatch.setattr(status, "get_status", lambda run: SimpleNamespace(state="cancelled"))
    with pytest.raises(_RunCancelled):
        queue.wait_for_price("H100", "run", deadline_at=time.time() + 100)


def test_queue_deadline_does_not_provision():
    with pytest.raises(TimeoutError, match="deadline"):
        queue.wait_for_price("H100", "run", deadline_at=0)


def test_spot_handle_roundtrips_through_cleanup_identity():
    from flash.providers.nebius.handles import SpotJobHandle
    from flash.runner.lifecycle.cleanup import _remote_resource_identity

    handle = SpotJobHandle(
        instance_id="computeinstance-test",
        gpu="H200",
        hourly_usd=1,
        attempt=0,
        started_ts=100,
        name="flash-test-a0",
        run_id="flash-test",
        hf_repo="org/artifacts",
        phase="sft",
        scope="test",
    )
    assert _remote_resource_identity(handle.to_dict()) == (
        "spot",
        0,
        "computeinstance-test",
        "flash-test-a0",
        "flash-test",
    )


def test_spot_estimate_is_offline_and_uses_fixed_cap(monkeypatch):
    from flash.cost import RunConfig, estimate_cost

    def no_network(region):
        pytest.fail("offline quote must not query spot market")

    monkeypatch.setattr(prices, "affordable_offers", no_network)
    config = {"model_id": "Qwen/Qwen3.5-9B", "method": "sft", "steps": 100, "gpu_type": "H100"}
    spot = estimate_cost(RunConfig(**config, provider="spot"))
    modal = estimate_cost(RunConfig(**config, provider="modal"))
    assert spot.gpu_hourly_usd == 2.66  # quoted at the costliest class an H100 run may take
    assert spot.total_usd < modal.total_usd
    assert spot.provider == "spot"


def test_spot_preference_never_quotes_modal_when_unconfigured(monkeypatch):
    from flash.cost import RunConfig, estimate_cost
    from flash.providers.core import registry

    monkeypatch.setattr(registry, "available_providers", lambda: ("modal",))
    result = estimate_cost(RunConfig("Qwen/Qwen3.5-9B", "sft", 10, providers=("spot",)))
    assert result.provider == "spot"


def test_allocation_price_wait_does_not_consume_attempts(monkeypatch):
    from flash.providers.core.base import PollResult
    from flash.runner.lifecycle import deadlines, status
    from flash.runner.supervise import execution as supervision

    now = [100.0]
    states = []
    checks = []
    ctx = SimpleNamespace(
        spec=SimpleNamespace(run_id="run"),
        log=io.StringIO(),
        raise_if_cancelled=lambda: checks.append(1),
    )
    prepared = (None, SimpleNamespace(gpu=SimpleNamespace(provider="spot", providers=())))
    answers = iter([(None, PollResult(False, failure="no_capacity")), ("allocation", None)])
    monkeypatch.setattr(supervision, "_allocate_attempt_once", lambda *args: next(answers))
    monkeypatch.setattr(supervision.time, "time", lambda: now[0])
    monkeypatch.setattr(
        supervision.time, "sleep", lambda seconds: now.__setitem__(0, now[0] + seconds)
    )
    monkeypatch.setattr(deadlines, "_load_run_deadline_at", lambda run: 500)
    monkeypatch.setattr(status, "_update", lambda run, state: states.append(state))
    assert supervision._allocate_attempt(ctx, prepared) == ("allocation", None)
    assert now[0] == 160
    assert states == ["queued"]
    assert len(checks) >= 60


@pytest.mark.parametrize("algorithm", ["sft", "grpo"])
def test_spot_automatic_checkpoint_policy_survives_worker_roundtrip(algorithm):
    from flash.core.spec import GpuSpec, JobSpec

    spec = JobSpec(algorithm=algorithm, gpu=GpuSpec(provider="spot"))
    assert spec.train.save_every is None
    assert spec.train.save_at_steps == ()
    assert JobSpec.from_json(spec.to_json()).train.save_every is None


def test_exact_model_exports_cannot_disable_spot_recovery_saves():
    from flash.core.spec import GpuSpec, JobSpec, TrainSpec

    spec = JobSpec(gpu=GpuSpec(provider="spot"), train=TrainSpec(max_steps=35, save_at_steps=(17,)))
    assert spec.train.save_at_steps == (17,)
    assert JobSpec.from_json(spec.to_json()).train == spec.train


def test_spot_rejects_manual_interval_but_modal_keeps_it():
    from flash.core.spec import GpuSpec, JobSpec, TrainSpec

    train = TrainSpec(save_every=100)
    with pytest.raises(ValueError, match="time-based and automatic"):
        JobSpec(gpu=GpuSpec(provider="spot"), train=train)
    assert JobSpec(gpu=GpuSpec(provider="modal"), train=train).train.save_every == 100


@pytest.mark.parametrize("enabled", [True, False])
def test_toml_editable_spot_field(enabled):
    import tomllib

    from flash.core.spec import JobSpec
    from flash.schema import spec_from_dict

    raw = tomllib.loads(f"[gpu]\nspot = {str(enabled).lower()}")
    raw.update(model="Qwen/Qwen3.5-9B", algorithm="sft", environment={"id": "test/project/env"})
    spec = spec_from_dict(raw, project_required=False)
    assert spec.gpu.spot is enabled
    assert (spec.gpu.provider == "spot") is enabled
    assert JobSpec.from_json(spec.to_json()).gpu.spot is enabled


def test_spot_toml_rejects_conflicting_provider_and_non_boolean():
    from flash.schema import ConfigError, spec_from_dict

    for gpu in [
        {"spot": "true"},
        {"spot": True, "provider": "modal"},
        {"spot": False, "provider": "spot"},
    ]:
        with pytest.raises(ConfigError, match="spot"):
            spec_from_dict(
                {
                    "model": "Qwen/Qwen3.5-9B",
                    "algorithm": "sft",
                    "environment": {"id": "test/project/env"},
                    "gpu": gpu,
                },
                project_required=False,
            )


@pytest.mark.parametrize("run_id", ["custom-run", "flash-" + "x" * 60])
@pytest.mark.parametrize("callbacks", [False, True])
def test_orphan_sweep_compares_original_run_ids(monkeypatch, run_id, callbacks):
    instances = [
        {"metadata": {"id": name, "labels": {"flash-run": label}}}
        for name, label in (
            ("terminal", run_id),
            ("active", run_id + "-active"),
            ("unknown", "another-run"),
        )
    ]
    monkeypatch.setattr(api, "list_instances", lambda: instances)
    deleted = []
    monkeypatch.setattr(api, "terminate", deleted.append)
    active = {run_id + "-active"}
    known = {run_id, *active}
    provider = get_provider("spot")
    result = provider.sweep_orphans(
        (lambda: active) if callbacks else active,
        (lambda: known) if callbacks else known,
    )
    assert result == deleted == ["terminal"]


def test_orphan_sweep_deletes_preempted_vms_of_active_runs(monkeypatch):
    owner = {"flash-owner": "flash-training"}

    def vm(name, run, state, *, labels=owner, preemptible=True, reconciling=None):
        return {
            "metadata": {
                "id": f"computeinstance-{name}",
                "labels": {**labels, "flash-run": run},
                "created_at": "2026-12-07T00:00:00Z",
            },
            "spec": {"preemptible": {"on_preemption": "STOP"}} if preemptible else {},
            "status": {"state": state, "reconciling": reconciling},
        }

    instances = [
        vm("preempted", "active", "STOPPED"),  # a requeued run's preempted VM
        vm("running", "active", "RUNNING"),
        vm("starting", "active", "STARTING"),
        vm("creating", "active", "STOPPED", reconciling=True),  # just created, not preempted
        vm("foreign", "active", "STOPPED", labels={"owner": "someone"}),
        vm("ondemand", "active", "STOPPED", preemptible=False),
        vm("finished", "terminal", "STOPPED"),  # a finished run's VM: the normal sweep owns it
    ]
    monkeypatch.setattr(api, "list_instances", lambda: instances)
    monkeypatch.setattr(api, "_delete_requested", {})
    terminated, requested = [], []
    monkeypatch.setattr(api, "terminate", terminated.append)
    monkeypatch.setattr(api, "call", lambda *args, **kw: requested.append(args[4]) or {})
    result = get_provider("spot").sweep_orphans({"active"}, {"active", "terminal"})
    assert terminated == ["computeinstance-finished"]
    assert requested == ["computeinstance-preempted"]
    assert result == ["computeinstance-finished", "computeinstance-preempted"]


def test_orphan_sweep_survives_a_failed_preempted_vm_delete(monkeypatch):
    item = {
        "metadata": {
            "id": "computeinstance-preempted",
            "labels": {"flash-owner": "flash-training", "flash-run": "active"},
        },
        "spec": {"preemptible": {}},
        "status": {"state": "STOPPED"},
    }
    monkeypatch.setattr(api, "list_instances", lambda: [item])
    monkeypatch.setattr(api, "_delete_requested", {})

    def refuse(*args, **kwargs):
        raise api.NebiusApiError(code="FailedPrecondition")

    monkeypatch.setattr(api, "call", refuse)
    assert get_provider("spot").sweep_orphans({"active"}, {"active"}) == []
    accepted = []
    monkeypatch.setattr(api, "call", lambda *args, **kw: accepted.append(args[4]) or {})
    assert get_provider("spot").sweep_orphans({"active"}, {"active"}) == [
        "computeinstance-preempted"
    ]


def test_capsule_rejects_public_container_before_using_worker_sas(monkeypatch):
    from contextlib import contextmanager

    from flash.providers.nebius import bootstrap

    @contextmanager
    def container(token=None):
        assert token is None, "must reject public storage before using the worker capability"
        yield SimpleNamespace(
            get_container_properties=lambda: SimpleNamespace(public_access="blob")
        )

    monkeypatch.setattr(bootstrap, "open_container", container)
    with pytest.raises(ValueError, match="must be private"):
        bootstrap.publish_capsule(
            {"hf_repo": "test/artifacts", "env": {"FLASH_ARTIFACT_BLOB_SAS_URL": "worker-sas"}},
            b"capsule",
            deadline_at=time.time() + 60,
        )


def test_stopped_spot_worker_requeues_until_price_recovers(monkeypatch):
    from flash.core.spec import GpuSpec, JobSpec, TrainSpec
    from flash.providers.core.base import Candidate
    from flash.providers.nebius import jobs
    from flash.providers.nebius.handles import SpotJobHandle
    from flash.runner.lifecycle import status
    from flash.runner.supervise.retry_decision import (
        FailureObservation,
        RetryState,
        transition_failure,
    )

    now = [100.0]
    monkeypatch.setattr(time, "time", lambda: now[0])
    monkeypatch.setattr(time, "sleep", lambda seconds: now.__setitem__(0, now[0] + seconds))
    spec = JobSpec(
        run_id="flash-test",
        gpu=GpuSpec(provider="spot", max_retries=0),
        train=TrainSpec(hf_repo="org/artifacts"),
    )
    handle = SpotJobHandle(
        instance_id="computeinstance-test",
        gpu="H100",
        hourly_usd=1,
        attempt=0,
        started_ts=90,
        name="flash-test-a0",
        run_id=spec.run_id,
        hf_repo=spec.train.hf_repo,
        phase=spec.phase,
        scope="test",
    )
    monkeypatch.setattr(jobs, "require_scope", lambda handle: None)
    monkeypatch.setattr(jobs, "make_artifact_text_reader", lambda *a, **kw: lambda **kw: None)
    monkeypatch.setattr(jobs, "heartbeat_reader_for", lambda *a, **kw: None)
    monkeypatch.setattr(api, "get_instance", lambda *a, **kw: {"status": "stopped"})
    result = jobs.poll(handle, spec, log=io.StringIO(), deadline_at=500)
    assert result.failure == "job_preempted"
    chosen = Candidate("spot", "H100", 1, 80, 1)
    _, plan = transition_failure(
        RetryState.initial_for_spec(spec),
        FailureObservation(result.failure, chosen, (chosen,)),
        attempt=0,
    )
    assert plan.retry

    states = []
    prices_to_check = iter([[], [], [prices.Offer("H100", 1, 0.9, "test")]])
    monkeypatch.setattr(queue, "slot_available", lambda *a, **kw: True)
    monkeypatch.setattr(queue, "affordable_offers", lambda **kw: next(prices_to_check))
    monkeypatch.setattr(status, "get_status", lambda run: SimpleNamespace(state="queued"))
    monkeypatch.setattr(status, "_update", lambda run, state: states.append(state))
    queued_at = now[0]
    queue.wait_for_price("H100", spec.run_id, deadline_at=500, log=io.StringIO())
    assert now[0] == queued_at + 120
    assert states == ["queued", "queued", "provisioning"]


def test_poll_deletes_the_preempted_vm_as_soon_as_it_stops(monkeypatch):
    from flash.core.spec import GpuSpec, JobSpec, TrainSpec
    from flash.providers.nebius import jobs
    from flash.providers.nebius.handles import SpotJobHandle

    now = [100.0]
    monkeypatch.setattr(time, "time", lambda: now[0])
    monkeypatch.setattr(time, "sleep", lambda seconds: now.__setitem__(0, now[0] + seconds))
    spec = JobSpec(
        run_id="flash-test",
        gpu=GpuSpec(provider="spot", max_retries=0),
        train=TrainSpec(hf_repo="org/artifacts"),
    )
    handle = SpotJobHandle(
        instance_id="computeinstance-test",
        gpu="H100",
        hourly_usd=1,
        attempt=0,
        started_ts=90,
        name="flash-test-a0",
        run_id=spec.run_id,
        hf_repo=spec.train.hf_repo,
        phase=spec.phase,
        scope="test",
    )
    vm = {
        "metadata": {
            "id": "computeinstance-test",
            "labels": {"flash-owner": "flash-training", "flash-run": spec.run_id},
        },
        "spec": {"preemptible": {"on_preemption": "STOP"}},
        "status": {"state": "STOPPED"},
    }
    deletes = []
    monkeypatch.setattr(jobs, "require_scope", lambda handle: None)
    monkeypatch.setattr(jobs, "make_artifact_text_reader", lambda *a, **kw: lambda **kw: None)
    monkeypatch.setattr(jobs, "heartbeat_reader_for", lambda *a, **kw: None)
    monkeypatch.setattr(api, "_delete_requested", {})
    monkeypatch.setattr(api, "_instance", lambda instance_id, **kw: vm)
    monkeypatch.setattr(api, "call", lambda *args, **kw: deletes.append(args) or {})
    result = jobs.poll(handle, spec, log=io.StringIO(), deadline_at=500)
    assert result.failure == "job_preempted"
    assert deletes == [("compute", "instance", "delete", "--id", "computeinstance-test")]


@pytest.mark.parametrize(
    ("spot", "error", "failure"),
    [
        # a gracefully stopped Spot VM: SIGTERM reaches the worker before the host disappears
        (True, "WorkerInterrupted: worker interrupted by signal 15", "job_preempted"),
        # other transient worker faults keep the bounded infrastructure retry
        (True, "RetriableBootstrapError: train phase exited non-zero", "worker_retriable"),
        # Modal (no flag) keeps its existing classification
        (False, "WorkerInterrupted: worker interrupted by signal 15", "worker_retriable"),
    ],
)
def test_spot_signal_interruption_is_preemption(spot, error, failure):
    from flash.providers._lifecycle.instances.poll_instance import _TerminalArtifacts

    adapter = SimpleNamespace(
        signal_interruption_is_preemption=spot,
        current_attempt=2,
        failure_detail=lambda marker: (marker or {}).get("error") or "",
    )
    artifacts = _TerminalArtifacts(
        adapter, say=print, heartbeat_reader=None, launch_ts=0.0, absolute_deadline=None
    )
    result = artifacts._fail_from_marker({"retriable": True, "error": error})
    assert result.failure == failure
    assert result.detail == error


@pytest.mark.parametrize("algorithm", ["sft", "grpo", "custom"])
def test_nebius_signal_preemption_requeues_without_retry_budget(monkeypatch, algorithm):
    from flash.core.spec import GpuSpec, JobSpec, TrainSpec
    from flash.providers._lifecycle.instances.poll_instance import _TerminalArtifacts
    from flash.providers.core.base import Candidate
    from flash.providers.nebius import jobs
    from flash.providers.nebius.handles import SpotJobHandle
    from flash.runner.supervise.retry_decision import (
        FailureObservation,
        RetryState,
        transition_failure,
    )

    spec = JobSpec(
        algorithm=algorithm,
        run_id="run",
        gpu=GpuSpec(provider="spot", max_retries=0),
        train=TrainSpec(hf_repo="org/repo"),
    )
    handle = SpotJobHandle(
        instance_id="computeinstance-test",
        gpu="H100",
        hourly_usd=1,
        attempt=0,
        started_ts=100,
        name="test",
        run_id="run",
        hf_repo="org/repo",
        phase=spec.phase,
        scope="test",
    )
    monkeypatch.setattr(jobs, "require_scope", lambda _: None)
    monkeypatch.setattr(jobs, "make_artifact_text_reader", lambda *a, **kw: lambda **kw: None)
    monkeypatch.setattr(jobs, "heartbeat_reader_for", lambda *a, **kw: None)

    def interrupted(adapter, **kwargs):
        artifacts = _TerminalArtifacts(
            adapter, say=print, heartbeat_reader=None, launch_ts=100, absolute_deadline=None
        )
        return artifacts._fail_from_marker(
            {"retriable": True, "error": "WorkerInterrupted: worker interrupted by signal 15"}
        )

    monkeypatch.setattr(jobs, "poll_instance_job", interrupted)
    result = jobs.poll(handle, spec)
    assert result.failure == "job_preempted"
    chosen = Candidate("spot", "H100", 1, 80, 1)
    state, plan = transition_failure(
        RetryState.initial_for_spec(spec),
        FailureObservation(result.failure, chosen, (chosen,)),
        attempt=0,
    )
    assert plan.retry
    assert state.infra_used == 0


def test_entry_and_running_caps_do_not_change_fixed_customer_rates():
    from flash.providers.nebius.pricing import SPOT_GPUS, hourly_rate

    assert list(SPOT_GPUS) == ["H100", "H200", "B200", "RTX Pro 6000"]  # priority order
    assert [hourly_rate(gpu) for gpu in SPOT_GPUS] == [1.26, 2.06, 2.66, 1.56]
    # no class has a fixed cap: the entry threshold and the bid follow the market
    assert all(shape.keep_running_usd is None for shape in SPOT_GPUS.values())
    assert not any(hasattr(shape, "entry_below_usd") for shape in SPOT_GPUS.values())


def test_runs_may_take_a_bigger_class_but_not_a_smaller_one():
    from flash.providers.nebius.pricing import interchangeable

    assert interchangeable("H100", 1) == ("H100", "H200", "B200", "RTX Pro 6000")
    assert interchangeable("H100", 8) == ()  # Spot rents one card per run
    assert interchangeable("H200", 1) == ("H200", "B200")  # an 80 GB card cannot host 141 GB
    assert interchangeable("B200", 1) == ("B200",)
    assert interchangeable("RTX Pro 6000", 1) == ("H200", "B200", "RTX Pro 6000")
    assert interchangeable("RTX Pro 6000", 8) == ()


def test_rtx_pro_6000_is_one_card_and_names_its_platform_per_region():
    from flash.providers.nebius.pricing import SPOT_GPUS

    shape = SPOT_GPUS["RTX Pro 6000"]
    assert shape.counts == (1,)
    assert shape.preset(1) == "1gpu-24vcpu-218gb"
    assert shape.platform_in("us-central1") == "gpu-rtx6000"
    assert shape.platform_in("uk-south2") == "gpu-rtx6000-a"
    assert shape.platform_in("eu-south1") == "gpu-rtx6000-a"


def test_b200_quotes_at_its_rate_and_names_its_platform_per_region():
    from flash.providers.nebius.pricing import SPOT_GPUS, quote_rate

    assert quote_rate() == 2.66  # quotes use the costliest class a run may land on
    b200 = SPOT_GPUS["B200"]
    assert b200.platform_in("us-central1") == "gpu-b200-sxm"
    assert b200.platform_in("me-west1") == "gpu-b200-sxm-a"
    assert b200.preset(1) == "1gpu-20vcpu-224gb"
    with pytest.raises(ValueError, match="unsupported Nebius GPU count"):
        b200.preset(8)  # Spot rents one card per run
    assert SPOT_GPUS["H200"].platform_in("me-west1") == "gpu-h200-sxm"


@pytest.mark.parametrize(
    ("live", "expected"),
    [
        (["H200"], "H200"),  # whichever comes up first
        (["H100"], "H100"),
        (["H200", "H100"], "H100"),  # both at once: class priority
    ],
)
def test_queue_takes_whichever_acceptable_class_comes_up_first(monkeypatch, live, expected):
    from flash.runner.lifecycle import status

    offers = [prices.Offer(gpu, 1, 1.5, "r") for gpu in live]
    answers = iter([[], offers])
    now = [0.0]
    monkeypatch.setattr(queue.time, "time", lambda: now[0])
    monkeypatch.setattr(queue.time, "sleep", lambda s: now.__setitem__(0, now[0] + s))
    monkeypatch.setattr(queue, "slot_available", lambda *a, **kw: True)
    monkeypatch.setattr(queue, "affordable_offers", lambda **kw: next(answers))
    monkeypatch.setattr(status, "get_status", lambda run: SimpleNamespace(state="queued"))
    monkeypatch.setattr(status, "_update", lambda run, state: None)
    log = io.StringIO()
    offer = queue.wait_for_price(("H100", "H200"), "test", deadline_at=500, log=log)
    assert offer.gpu == expected
    assert "H100 or H200" in log.getvalue()


def test_attempt_spec_names_the_class_that_came_up(monkeypatch):
    from flash.core.spec import GpuSpec, JobSpec
    from flash.providers.nebius import jobs
    from flash.providers.nebius import queue as spot_queue

    spec = JobSpec(
        run_id="r", model="Qwen/Qwen3.5-9B-Base", gpu=GpuSpec(type="H100", provider="spot")
    )
    seen = {}
    monkeypatch.setattr(jobs, "scope_fingerprint", lambda: "scope")

    def wait(gpus, run_id, **kw):
        seen["waited_for"] = gpus
        return prices.Offer("H200", 1, 1.5, "r")

    monkeypatch.setattr(spot_queue, "wait_for_price", wait)

    def build_payload(spec, attempt, **kw):
        seen["gpu"] = spec.gpu.type
        raise RuntimeError("stop before launch")

    monkeypatch.setattr(jobs, "build_payload", build_payload)
    with pytest.raises(RuntimeError, match="stop before launch"):
        jobs.submit_attempt(spec, deadline_at=time.time() + 600, log=io.StringIO())
    assert seen == {"waited_for": ("H100", "H200", "B200", "RTX Pro 6000"), "gpu": "H200"}


def test_nebius_boot_window_and_failure(monkeypatch):
    """A VM gets 30 minutes to boot; a VM that never boots is a boot_timeout, not a stall."""
    from flash.providers.core.base import PollResult
    from flash.providers.nebius import jobs as nebius_jobs

    captured = {}
    polled = PollResult(True)

    def fake_poll(adapter, **kwargs):
        captured.update(
            kwargs,
            failure=adapter.load_timeout_failure,
            first_liveness_failure=adapter.first_liveness_failure,
        )
        return polled

    monkeypatch.setattr(nebius_jobs, "poll_instance_job", fake_poll)
    monkeypatch.setattr(nebius_jobs, "require_scope", lambda _: None)
    handle = SimpleNamespace(
        to_dict=lambda: {
            "provider": "spot",
            "instance_id": "computeinstance-test",
            "name": "run-a0",
            "run_id": "run",
            "phase": "custom",
            "hf_repo": "org/repo",
            "attempt": 0,
            "gpu": "H200",
            "gpu_count": 1,
            "hourly_usd": 2.5,
            "scope": "x",
            "started_ts": 1.0,
        }
    )
    spec = SimpleNamespace(run_id="run", phase="custom", train=SimpleNamespace(hf_repo="org/repo"))
    assert nebius_jobs.poll(handle, spec, deadline_at=10_000) is polled
    assert captured["load_timeout_s"] == nebius_jobs.BOOT_TIMEOUT_S == 1800
    assert captured["failure"] == "boot_timeout"
    # a running VM whose worker never became live is a same-shape retry, not a memory stall.
    assert captured["first_liveness_failure"] == "boot_stalled"


def test_spot_allocation_prefers_cheaper_1x_h200_over_8x_h100():
    """Regression: a >80 GB plan took 8x H100 ($16/hr, never under cap) over a fitting 1x H200."""
    from flash.providers.core.allocator import _cheapest_allocation
    from flash.providers.core.base import Candidate

    allocation = _cheapest_allocation(
        [Candidate("spot", "H100", 2.0, 80, 8), Candidate("spot", "H200", 2.5, 141, 1)],
        need=85,
        cost_per_step=None,
        provider_rank={},
    )
    assert (allocation.gpu, allocation.gpu_count) == ("H200", 1)


def test_spot_allocation_prefers_cheaper_1x_h100_over_1x_h200():
    from flash.providers.core.allocator import _cheapest_allocation
    from flash.providers.core.base import Candidate

    allocation = _cheapest_allocation(
        [Candidate("spot", "H200", 2.5, 141, 1), Candidate("spot", "H100", 2.0, 80, 1)],
        need=40,
        cost_per_step=None,
        provider_rank={},
    )
    assert (allocation.gpu, allocation.gpu_count) == ("H100", 1)


def test_spot_plan_line_prints_each_class_at_its_own_rate(monkeypatch):
    """Regression: "planned H200 on spot at $8.38/hr; next-best: H100@spot $8.38/hr" printed the
    costliest class's quote rate (B200) for both, for a run that then billed the H200 rate."""
    from decimal import Decimal

    from flash.providers.core.allocator import _cheapest_allocation, allocation_summary
    from flash.providers.core.base import Candidate
    from flash.providers.nebius import market

    rates = {"H100": Decimal("2.10"), "H200": Decimal("3.54"), "B200": Decimal("8.38")}
    monkeypatch.setattr(market, "tariff_usd", lambda gpu, now=None: rates.get(gpu))
    allocation = _cheapest_allocation(
        [Candidate("spot", "H200", 3.54, 141, 1), Candidate("spot", "H100", 2.10, 80, 1)],
        need=40,
        cost_per_step=lambda c: c.hourly_usd * (0.5 if c.gpu == "H200" else 1.0),
        provider_rank={},
    )
    assert allocation.gpu == "H200"
    assert allocation.hourly_usd == 8.38  # quotes stay an upper bound

    summary = allocation_summary(allocation)
    assert summary.startswith("allocated H200 on spot at $3.54/hr"), summary
    assert "next-best: H100@spot $2.10/hr" in summary, summary
    assert "quoted at up to $8.38/hr" in summary, summary


def test_spot_quote_prefers_one_card_over_eight_h100s(monkeypatch):
    from flash.cost import RunConfig, analytical

    monkeypatch.setattr(analytical, "required_vram_gb", lambda *a, **k: 85)
    gpu, _need, count, provider, _hourly = analytical._offline_gpu_shape(
        RunConfig("Qwen/Qwen3.5-9B", "grpo", 10, provider="spot")
    )
    # 85 GB fits one 96 GB RTX Pro 6000 or one H200. Job cost at the fixed rates decides:
    # $1.56/hr x ~364 s/step beats $2.06/hr x ~300 s/step; the queue may still take an H200.
    assert (provider, gpu, count) == ("spot", "RTX Pro 6000", 1)


def test_spot_quote_ranks_on_job_cost_not_hourly_rate(monkeypatch):
    from flash.cost import RunConfig, analytical
    from flash.providers.nebius import pricing

    monkeypatch.setattr(analytical, "required_vram_gb", lambda *a, **k: 85)
    # an RTX Pro 6000 cheaper per hour than an H200 but slow enough to cost more per job loses.
    monkeypatch.setitem(
        pricing.SPOT_GPUS,
        "RTX Pro 6000",
        pricing.SpotGpu("gpu-rtx6000", 24, 218, pricing.Decimal("1.98"), counts=(1,)),
    )
    gpu, _need, count, provider, _hourly = analytical._offline_gpu_shape(
        RunConfig("Qwen/Qwen3.5-9B", "grpo", 10, provider="spot")
    )
    assert (provider, gpu, count) == ("spot", "H200", 1)


def test_spot_quote_names_spot_as_unsupported_when_no_shape_fits(monkeypatch):
    from flash.cost import RunConfig, analytical

    monkeypatch.setattr(analytical, "required_vram_gb", lambda *a, **k: 5000)
    with pytest.raises(
        ValueError, match=r"Spot is not supported for Qwen/Qwen3.5-9B with algorithm 'grpo'"
    ):
        analytical._offline_gpu_shape(RunConfig("Qwen/Qwen3.5-9B", "grpo", 10, provider="spot"))


def test_spot_shape_price_is_class_rate_times_cards():
    from decimal import Decimal

    from flash.providers.nebius.pricing import shape_price

    assert shape_price("H100", 1) == Decimal("1.26")
    assert shape_price("H200", 1) == Decimal("2.06")
    assert shape_price("H100", 8) == Decimal("10.08")
    assert shape_price("H200", 8) == Decimal("16.48")


def test_spot_quote_refuses_a_run_no_single_card_holds(monkeypatch):
    """Spot rents one card per run: past the 180 GB B200 the run is unsupported, not widened."""
    from flash.cost import RunConfig, analytical

    monkeypatch.setattr(analytical, "required_vram_gb", lambda *a, **k: 200)
    with pytest.raises(ValueError, match=r"Spot is not supported.*1x B200 \(180 GB\)"):
        analytical._offline_gpu_shape(RunConfig("Qwen/Qwen3.5-9B", "grpo", 10, provider="spot"))


def _spot_only_allocate(monkeypatch, need, **kwargs):
    from flash.providers.core import allocator

    monkeypatch.setattr(allocator, "required_vram_gb", lambda *a, **k: need)
    monkeypatch.setattr(allocator, "available_providers", lambda: ("spot",))
    return allocator.allocate("Qwen/Qwen3.5-9B", "grpo", provider="spot", **kwargs)


def test_spot_allocate_names_spot_as_unsupported_when_no_shape_fits(monkeypatch):
    """Review: the public allocate() path must reach the Spot diagnostic, not the generic one."""
    from flash.providers.core.base import UnsupportedGpuError

    with pytest.raises(
        UnsupportedGpuError,
        match=r"Spot is not supported for Qwen/Qwen3.5-9B with algorithm 'grpo'.*5000 GB.*1x B200",
    ):
        _spot_only_allocate(monkeypatch, 5000)


def test_spot_allocate_never_widens_past_one_card(monkeypatch):
    from flash.providers.core.base import UnsupportedGpuError

    with pytest.raises(UnsupportedGpuError, match=r"Spot is not supported.*200 GB"):
        _spot_only_allocate(monkeypatch, 200)


def _launch_with_poll(monkeypatch, poll, on_handle):
    """Launch one VM offline whose supervision raises; return what it raised and terminated."""
    import flash.runtime_capsule
    from flash.core.spec import GpuSpec, JobSpec
    from flash.providers.nebius import jobs
    from flash.providers.nebius import queue as spot_queue

    spec = JobSpec(
        run_id="r", model="Qwen/Qwen3.5-9B-Base", gpu=GpuSpec(type="H100", provider="spot")
    )
    offer = prices.Offer("H100", 1, 1.5, "r")
    monkeypatch.setattr(jobs, "scope_fingerprint", lambda: "scope")
    monkeypatch.setattr(spot_queue, "wait_for_price", lambda *a, **k: offer)
    monkeypatch.setattr(jobs, "build_payload", lambda *a, **k: {"env": {}})
    monkeypatch.setattr(flash.runtime_capsule, "build_capsule", lambda *a: ("capsule", None))
    monkeypatch.setattr(jobs, "worker_image_for_gpu", lambda gpu: "image")
    monkeypatch.setattr(api, "create", lambda **kw: "computeinstance-live")
    terminated = []
    monkeypatch.setattr(api, "terminate", terminated.append)
    monkeypatch.setattr(jobs, "poll", poll)
    try:
        jobs.submit_attempt(
            spec, on_handle=on_handle, deadline_at=time.time() + 600, log=io.StringIO()
        )
    except BaseException as exc:  # TaskStopped is a BaseException
        return type(exc), terminated
    raise AssertionError("supervision was expected to raise")


@pytest.mark.parametrize("persistence", ["recorded", "missing", "interrupted"])
def test_shutdown_keeps_only_a_durably_recorded_vm(monkeypatch, persistence):
    """A redeploy stops supervision; the next plane re-attaches to the recorded live VM."""
    from flash._internal.background import TaskStopped

    def stop(*args, **kwargs):
        raise TaskStopped

    persisted = []
    callback = {"recorded": persisted.append, "missing": None, "interrupted": stop}[persistence]
    raised, terminated = _launch_with_poll(monkeypatch, stop, callback)
    assert raised is TaskStopped
    if persistence == "recorded":
        assert len(persisted) == 1
        assert terminated == []
    else:
        assert terminated == ["computeinstance-live"]


def test_failed_supervision_still_terminates_the_vm(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("poll failed")

    assert _launch_with_poll(monkeypatch, fail, lambda handle: None) == (
        RuntimeError,
        ["computeinstance-live"],
    )


def _queue_offline(monkeypatch, answers):
    from flash.runner.lifecycle import status

    now = [0.0]
    monkeypatch.setattr(queue.time, "time", lambda: now[0])
    monkeypatch.setattr(queue.time, "sleep", lambda s: now.__setitem__(0, now[0] + s))
    monkeypatch.setattr(queue, "slot_available", lambda *a, **kw: True)
    monkeypatch.setattr(queue, "affordable_offers", lambda **kw: next(answers))
    monkeypatch.setattr(status, "get_status", lambda run: SimpleNamespace(state="queued"))
    monkeypatch.setattr(status, "_update", lambda run, state: None)


def test_offer_failures_count_per_run_and_pair():
    from flash.providers.nebius import offer_failures

    assert offer_failures.record("run", "eu-north1", "H100") == 1
    assert offer_failures.ruled_out("run") == frozenset()
    assert offer_failures.record("run", "eu-north1", "H100") == 2
    assert offer_failures.record("run", "eu-north1", "H200") == 1
    assert offer_failures.ruled_out("run") == {("eu-north1", "H100")}
    assert offer_failures.ruled_out("other") == frozenset()


def test_cheapest_live_price_first_whatever_the_class_each_pair_retried_once(monkeypatch):
    """Every pair is tried twice in live-price order: a B200 under an H200 comes first."""
    from flash.providers.nebius import offer_failures

    offers = [
        prices.Offer("H200", 1, 1.35, "us-central1"),
        prices.Offer("B200", 1, 0.99, "me-west1"),
        prices.Offer("H200", 1, 1.2, "eu-north1"),
        prices.Offer("H100", 1, 0.89, "eu-north1"),
        prices.Offer("B200", 1, 0.95, "us-central1"),
    ]
    gpus = ("H100", "H200", "B200")
    _queue_offline(monkeypatch, iter([offers] * 50))

    def pick():
        offer = queue.wait_for_price(gpus, "run", deadline_at=500, log=io.StringIO())
        offer_failures.record("run", offer.region, offer.gpu)
        return offer.gpu, offer.region

    assert [pick() for _ in range(10)] == [
        ("H100", "eu-north1"),
        ("H100", "eu-north1"),
        ("B200", "us-central1"),
        ("B200", "us-central1"),
        ("B200", "me-west1"),
        ("B200", "me-west1"),
        ("H200", "eu-north1"),
        ("H200", "eu-north1"),
        ("H200", "us-central1"),
        ("H200", "us-central1"),
    ]
    # out of pairs: the run waits out the pause, then starts a new round from the cheapest pair.
    log = io.StringIO()
    start = queue.time.time()
    offer = queue.wait_for_price(gpus, "run", deadline_at=10_000, log=log)
    assert (offer.gpu, offer.region) == ("H100", "eu-north1")
    assert queue.time.time() - start >= offer_failures.CYCLE_PAUSE_S
    assert "trying them all again in" in log.getvalue()  # the queue line while it waits
    assert "trying them all again" in log.getvalue().splitlines()[-1]


def test_a_b200_cheaper_than_the_h100_is_taken_first(monkeypatch):
    offers = [prices.Offer("H100", 1, 1.1, "eu-north1"), prices.Offer("B200", 1, 0.99, "me-west1")]
    _queue_offline(monkeypatch, iter([offers] * 5))
    offer = queue.wait_for_price(
        ("H100", "H200", "B200"), "run", deadline_at=500, log=io.StringIO()
    )
    assert (offer.gpu, offer.region) == ("B200", "me-west1")


def test_unaffordable_prices_still_wait_rather_than_fail(monkeypatch):
    """Only failed pairs end a run; no price under the cap keeps it queued as before."""
    _queue_offline(monkeypatch, iter([[]] * 10))
    with pytest.raises(TimeoutError):
        queue.wait_for_price("H100", "run", deadline_at=150, log=io.StringIO())


@pytest.mark.parametrize(
    ("failure", "region", "counted"),
    [
        ("job_preempted", "eu-north1", 1),
        ("boot_timeout", "eu-north1", 1),  # Nebius never gave the VM hardware
        ("job_preempted", "", 0),  # a handle persisted before regions were recorded
        ("job_failed", "eu-north1", 0),  # the run's fault, not the pair's
        ("boot_stalled", "eu-north1", 0),  # a live VM whose worker never started
        (None, "eu-north1", 0),
    ],
)
def test_vm_losses_count_against_the_attempts_region_and_class(
    monkeypatch, failure, region, counted
):
    from flash.providers.core.base import PollResult
    from flash.providers.nebius import jobs as nebius_jobs
    from flash.providers.nebius import offer_failures

    monkeypatch.setattr(
        nebius_jobs, "poll_instance_job", lambda adapter, **kw: PollResult(False, failure=failure)
    )
    monkeypatch.setattr(nebius_jobs, "require_scope", lambda _: None)
    data = {
        "provider": "spot",
        "instance_id": "computeinstance-test",
        "name": "run-a0",
        "run_id": "run",
        "phase": "sft",
        "hf_repo": "org/repo",
        "attempt": 0,
        "gpu": "H100",
        "gpu_count": 1,
        "hourly_usd": 1.26,
        "scope": "x",
        "started_ts": 1.0,
        **({"region": region} if region else {}),
    }
    handle = SimpleNamespace(to_dict=lambda: data)
    spec = SimpleNamespace(run_id="run", phase="sft", train=SimpleNamespace(hf_repo="org/repo"))
    log = io.StringIO()
    nebius_jobs.poll(handle, spec, deadline_at=10_000, log=log)
    assert offer_failures.record("run", "eu-north1", "H100") == counted + 1
    if counted:
        assert "H100 in eu-north1" in log.getvalue()


def test_spot_capacity_exhausted_is_terminal_and_infra():
    from flash.runner.supervise.retry_decision import (
        CANDIDATE_RETRY_FAILURES,
        SPOT_CAPACITY_EXHAUSTED_FAILURE,
        failure_class,
    )

    assert SPOT_CAPACITY_EXHAUSTED_FAILURE not in CANDIDATE_RETRY_FAILURES
    assert failure_class(SPOT_CAPACITY_EXHAUSTED_FAILURE) == "infra"


def test_spot_handle_keeps_its_region():
    from flash.providers.nebius.handles import SpotJobHandle

    handle = SpotJobHandle(
        instance_id="computeinstance-test",
        gpu="H100",
        hourly_usd=1.26,
        attempt=0,
        started_ts=100,
        name="flash-test-a0",
        run_id="flash-test",
        hf_repo="org/artifacts",
        phase="sft",
        scope="test",
        region="eu-north1",
    )
    assert SpotJobHandle.from_dict(handle.to_dict()).region == "eu-north1"
    legacy = handle.to_dict()
    del legacy["region"]
    assert SpotJobHandle.from_dict(legacy).region == ""


def test_no_capacity_clock_restarts_after_a_vm_that_had_real_capacity():
    from flash.providers.nebius import offer_failures

    for _ in range(2):
        offer_failures.record("run", "eu-north1", "H100")
    first = offer_failures.out_of_pairs("run")
    assert first.action == "wait"
    # a VM that trained for an hour before Nebius reclaimed it proves capacity was there.
    offer_failures.record(
        "run", "eu-north1", "H100", vm_uptime_s=offer_failures.CAPACITY_PROVEN_S + 1
    )
    assert offer_failures._load(offer_failures._path())["run"]["since"] is None


def test_offer_failures_read_the_1_5_4_format():
    import json

    from flash.providers.nebius import offer_failures

    path = offer_failures._path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"run": [["eu-north1", "H100", 2, time.time()]]}))
    assert offer_failures.ruled_out("run") == {("eu-north1", "H100")}
