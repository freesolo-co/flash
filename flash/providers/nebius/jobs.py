"""Nebius Spot training launch and artifact-backed supervision."""

from __future__ import annotations

import contextlib
import json
import time

from flash._internal.background import TaskStopped
from flash.providers._lifecycle.instances.instance import build_payload, instance_label
from flash.providers._lifecycle.instances.poll import (
    FIRST_LIVENESS_S,
    SETUP_GRACE_S,
    STALL_AFTER_S,
)
from flash.providers._lifecycle.instances.poll_instance import (
    InstancePollAdapter,
    poll_instance_job,
)
from flash.providers._lifecycle.net.deadline import require_deadline_at
from flash.providers._lifecycle.net.worker import worker_image_for_gpu
from flash.providers.artifacts.channel import (
    error_artifact_name,
    heartbeat_reader_for,
    make_artifact_text_reader,
)
from flash.providers.core.base import JobHandle, get_gpu_info
from flash.providers.nebius import api, queue_board, weight_cache
from flash.providers.nebius.config import regions, scope_fingerprint
from flash.providers.nebius.handles import SpotJobHandle, require_scope
from flash.providers.nebius.pricing import hourly_rate
from flash.runner.supervise.errors import _RunCancelled
from flash.runner.supervise.retry_decision import BOOT_STALL_FAILURE, BOOT_TIMEOUT_FAILURE


def boot_progress_reader(spec, attempt):
    """Read the host launcher's per-attempt progress blob (see ``bootstrap.WORKER``); None if absent.

    Until the launcher reports, there is no blob and the plain first-liveness window applies.
    """
    from flash.artifacts.config import open_container
    from flash.artifacts.storage import BlobArtifacts
    from flash.providers.nebius.bootstrap import boot_progress_blob

    name = boot_progress_blob(spec.train.hf_repo, spec.phase, spec.run_id, attempt)

    def read():
        try:
            with open_container() as container:
                raw, _ = BlobArtifacts(container).read(name, 4096)
            return json.loads(raw)
        except Exception:
            # absent (not reported yet), unreadable or malformed: no evidence either way.
            return None

    return read


# A Spot VM boots from its image and pulls the ~16 GiB worker image cold before the worker reports;
# allow 30 minutes before treating the machine as faulty and recreating it.
BOOT_TIMEOUT_S = 1800.0


# Attempt outcomes that count against the region and GPU class the VM ran in (see offer_failures):
# Nebius reclaimed the VM, or never gave it hardware. A worker that fails or stalls on a live VM
# is the run's or the image's fault, not the pair's.
_OFFER_FAILURES = {
    "job_preempted": "was preempted",
    BOOT_TIMEOUT_FAILURE: "never booted",
}


def poll(handle, spec, *, log=None, deadline_at=None):
    h = SpotJobHandle.from_dict(handle.to_dict())
    require_scope(h)
    if (h.run_id, h.phase, h.hf_repo) != (spec.run_id, spec.phase, spec.train.hf_repo):
        raise ValueError("Nebius Spot attempt does not belong to this run")
    prefix = f"{spec.phase}/{spec.run_id}"

    def reader(filename, **kwargs):
        return make_artifact_text_reader(
            spec.train.hf_repo, f"{prefix}/{filename}", deadline_at=deadline_at, **kwargs
        )

    console = reader(f"console_{spec.phase}_attempt{h.attempt}.txt")
    error = reader(error_artifact_name(spec.phase, h.attempt))

    def stamp(metrics, *, end_ts, launch_ts):
        metrics["cost_usd"] = round(max(0, end_ts - launch_ts) / 3600 * h.hourly_usd, 6)
        notes = metrics.setdefault("notes", {})
        notes.update(
            provider="spot",
            spot_entry_estimate_usd_hr=h.hourly_usd,
            nebius_instance_id=h.instance_id,
            cost_basis="spot_entry_estimate",
        )

    adapter = InstancePollAdapter(
        instance_id=h.instance_id,
        run_id=spec.run_id,
        current_attempt=h.attempt,
        launch_ts=h.started_ts,
        done_reader=reader("DONE"),
        marker_reader=reader(f"spot_attempt{h.attempt}.json"),
        metrics_reader=reader("metrics.json"),
        fetch_instance=lambda: api.get_instance(h.instance_id, deadline_at=deadline_at),
        poll_error_exceptions=(api.NebiusApiError,),
        status_field="status",
        running_status="running",
        dead_states=frozenset({"stopped", "error"}),
        missing_dead_threshold=3,
        early_liveness_alive=lambda: console(force=True) is not None,
        read_current_error=lambda: error(force=True),
        stamp_cost_and_notes=stamp,
        failure_detail=lambda marker: (
            (marker or {}).get("error")
            or "Nebius Spot worker stopped without a successful terminal marker"
        ),
        load_timeout_detail=lambda status, elapsed: (
            f"Nebius Spot VM remained {status} for {int(elapsed)}s"
        ),
        first_liveness_detail=lambda elapsed, limit: (
            f"Nebius Spot worker produced no liveness for {int(elapsed)}s (limit {int(limit)}s)"
        ),
        load_timeout_failure=BOOT_TIMEOUT_FAILURE,
        first_liveness_failure=BOOT_STALL_FAILURE,
        signal_interruption_is_preemption=True,
        boot_progress=boot_progress_reader(spec, h.attempt),
    )
    result = poll_instance_job(
        adapter,
        log=log,
        heartbeat_reader=heartbeat_reader_for(spec, deadline_at=deadline_at),
        setup_grace_s=SETUP_GRACE_S,
        stall_after_s=STALL_AFTER_S,
        first_liveness_s=FIRST_LIVENESS_S,
        load_timeout_s=BOOT_TIMEOUT_S,
        deadline_at=deadline_at,
    )
    what = _OFFER_FAILURES.get(result.failure)
    if what and h.region:
        # A region short on a class keeps reclaiming it: retry the pair once, then move on.
        from flash.providers.nebius import offer_failures

        failures = offer_failures.record(
            spec.run_id, h.region, h.gpu, vm_uptime_s=time.time() - h.started_ts
        )
        if log is not None and failures:
            print(offer_failures.log_line(h.region, h.gpu, failures, what), file=log, flush=True)
    return result


def _raise_if_cancelled(run_id):
    from flash.runner.lifecycle.status import get_status

    try:
        cancelled = get_status(run_id).state == "cancelled"
    except FileNotFoundError:
        return
    if cancelled:
        queue_board.leave(run_id, allocated=False)
        raise _RunCancelled(f"run {run_id} was cancelled before its Spot VM was created")


def _raise_if_cancelled_keeping_cleanup(run_id, handle):
    """Without a supervisor callback, keep a cancelled run's late VM as a cleanup target."""
    try:
        _raise_if_cancelled(run_id)
    except Exception:
        from flash.runner.lifecycle.cleanup import _preserve_cleanup_remote

        with contextlib.suppress(Exception):
            _preserve_cleanup_remote(run_id, handle.to_dict())
        raise


def _offer_cost(spec):
    """``offer -> estimated dollars per step`` at the offer's live price, or None if unpriceable.

    Reuses the allocator's per-step ranker so the queue and the allocator price a run identically.
    """
    from flash.cost.spec import sft_ranking_overrides
    from flash.providers.core.allocator import _step_cost_ranker
    from flash.providers.core.base import Candidate

    try:
        overrides = sft_ranking_overrides(spec)
    except Exception:
        overrides = {}  # rank on the authored knobs rather than not at all
    try:
        ranker = _step_cost_ranker(
            spec.model,
            spec.algorithm,
            spec.train,
            spec.thinking,
            spec.model_revision,
            overrides,
        )
    except Exception:
        return None
    if ranker is None:
        return None

    def cost_of(offer):
        return ranker(
            Candidate(
                provider="spot",
                gpu=offer.gpu,
                hourly_usd=offer.hourly_usd,
                vram_gb=get_gpu_info(offer.gpu).vram_gb,
                gpu_count=offer.count,
            )
        )

    return cost_of


def _classes_fitting_need(spec, count: int) -> tuple[str, ...]:
    """Every Spot class whose ``count`` cards hold what this run NEEDS.

    ``interchangeable`` only admits classes with at least the planned card's VRAM, which keeps a
    cheaper-per-step H100 out of a run planned on a 96 GB card it does not need.
    """
    from flash.providers.core.allocator import required_vram_gb
    from flash.providers.core.base import get_gpu_info
    from flash.providers.core.sharding import combined_vram_gb
    from flash.providers.nebius.pricing import SPOT_GPUS

    try:
        need = required_vram_gb(
            spec.model,
            spec.algorithm,
            train=spec.train,
            thinking=bool(getattr(spec, "thinking", False)),
            model_revision=getattr(spec, "model_revision", "") or "",
        )
    except Exception:
        return ()
    return tuple(
        name
        for name, shape in SPOT_GPUS.items()
        if count in shape.counts and combined_vram_gb(get_gpu_info(name).vram_gb, count) >= need
    )


def submit_attempt(
    spec,
    *,
    log=None,
    on_handle=None,
    attempt=0,
    runtime_secrets=None,
    source_snapshot=None,
    deadline_at=None,
):
    from flash.core.spec import gpu_count_of
    from flash.runtime_capsule import build_capsule

    deadline_at = require_deadline_at(deadline_at)
    allocated = spec.gpu.type
    count = gpu_count_of(spec)
    if count > get_gpu_info(allocated).max_count:
        raise ValueError(f"Nebius Spot does not support {count} GPUs of class {allocated}")
    owner_scope = scope_fingerprint()  # fails before queueing when Spot is not configured
    from flash.providers.nebius.pricing import interchangeable
    from flash.providers.nebius.queue import wait_for_price

    # every class that fits what the run needs competes; the queue picks the lowest job cost.
    classes = (
        _classes_fitting_need(spec, count) or interchangeable(allocated, count) or (allocated,)
    )
    offer = wait_for_price(
        classes,
        spec.run_id,
        gpu_count=count,
        deadline_at=deadline_at,
        log=log,
        cost_of=_offer_cost(spec),
    )
    gpu = offer.gpu
    if gpu != allocated:
        # The worker verifies its live card against spec.gpu.type, so the attempt's spec names the
        # class actually rented (it has at least the allocated class's VRAM).
        from dataclasses import replace

        spec = replace(spec, gpu=replace(spec.gpu, type=gpu, type_fallbacks=()))
        if log is not None:
            print(f"Spot: {gpu} came up first (allocated {allocated})", file=log, flush=True)
    payload = build_payload(
        spec,
        attempt,
        arm="spot",
        runtime_secrets=runtime_secrets,
        source_snapshot=source_snapshot,
        deadline_at=deadline_at,
    )
    name = instance_label(spec.run_id, attempt)
    started = time.time()
    capsule, _ = build_capsule("instance-bootstrap")
    # building the payload and capsule takes time; a cancel recorded meanwhile must stop the create.
    _raise_if_cancelled(spec.run_id)
    site = regions().get(offer.region)
    if site is not None and site.tenant_id:
        # with several accounts, the account the VM is created under owns it
        owner_scope = scope_fingerprint(site.tenant_id)
    sandbox_id = api.create(
        name=name,
        offer=offer,
        payload=payload,
        image_reference=worker_image_for_gpu(gpu),
        gpu=gpu,
        gpu_count=count,
        capsule=capsule,
        disk_gb=spec.gpu.disk_gb,
        deadline_at=deadline_at,
        weight_cache=weight_cache.plan(spec, payload),
    )
    persisted = detached = False
    try:
        h = SpotJobHandle(
            instance_id=sandbox_id,
            gpu=gpu,
            hourly_usd=hourly_rate(gpu) * count,
            attempt=attempt,
            started_ts=started,
            name=name,
            run_id=spec.run_id,
            hf_repo=spec.train.hf_repo,
            phase=spec.phase,
            gpu_count=count,
            scope=owner_scope,
            region=offer.region,
        )
        handle = JobHandle.from_dict(h.to_dict())
        # A cancel that landed while the create was in flight is caught when the handle is
        # persisted: the supervisor's callback refuses a terminal run, tears the VM down and, if
        # that cannot be confirmed, records the VM as a durable cleanup target before raising.
        if on_handle is not None:
            on_handle(handle)
            persisted = True
        else:
            _raise_if_cancelled_keeping_cleanup(spec.run_id, handle)
        queue_board.leave(spec.run_id, allocated=True, gpu=gpu)
        # a created VM proves any earlier account refusal was fixed.
        from flash.providers.nebius.queue import set_account_error

        set_account_error(spec.run_id, None)
        if log is not None:
            print(
                f"Spot: Nebius created {count}x {gpu} in {offer.region} "
                f"({sandbox_id}); left the queue, instance booting",
                file=log,
                flush=True,
            )
        return poll(handle, spec, log=log, deadline_at=deadline_at)
    except _RunCancelled:
        queue_board.leave(spec.run_id, allocated=False)
        raise
    except TaskStopped:
        # Control-plane shutdown (e.g. a redeploy) detaches supervision only. A durably recorded
        # handle lets the next plane re-attach to the live VM, so leave it running.
        detached = persisted
        raise
    finally:
        if not detached:
            # cleanup errors stay visible; a failed delete must not be mistaken for a stopped worker.
            api.terminate(sandbox_id)
