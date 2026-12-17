"""Own one preemptible Nebius VM per attempt, reconciled by name and labels across regions."""

import contextlib
import hashlib
import ipaddress
import json
import re
import time
from datetime import datetime
from decimal import Decimal

from flash.providers.core.base import CapacityUnavailableError, UnreconciledCreateError
from flash.providers.nebius.client import (
    CAPACITY_CODES,
    EXHAUSTED_QUOTA,
    NebiusApiError,
    call,
    items,
)
from flash.providers.nebius.config import accounts, regions
from flash.providers.nebius.pricing import SPOT_GPUS

# A custom session's controller connects straight to the VM (TLS, pinned per attempt).
CUSTOM_SESSION_PORT = 8000
# After an ambiguous create failure, how long to wait before listing the attempt's VM again.
CREATE_RECHECK_SECONDS = 10
_INSTANCE_ID = re.compile(r"computeinstance-[A-Za-z0-9_-]+")
# Nebius states past which a VM no longer runs the worker. A preempted VM stops (on_preemption STOP).
# A create waits for Nebius to provision the boot disk and VM, which can exceed a minute.
CREATE_TIMEOUT_S = 300
_STOPPED = frozenset({"STOPPED", "DELETING", "ERROR"})
# The tag the weight-cache filesystem is attached under; the launcher mounts it by this tag.
WEIGHT_CACHE_MOUNT_TAG = "flash-weights"


def _owned(item, run_id=None):
    labels = (item.get("metadata") or {}).get("labels") or {}
    if labels.get("flash-owner") != "flash-training":
        return False
    return run_id is None or labels.get("flash-run") == run_id


# How long each tenant's project list is reused before it is listed again.
TENANT_PROJECTS_TTL_S = 300
_tenant_projects = {}  # tenant id -> (listed at, project ids)
# The CLI profile a listed VM was found under; terminate() deletes it as that account.
PROFILE_KEY = "_flash_profile"


def _projects(account, *, deadline_at=None):
    """Every project of ``account`` to search for Flash VMs: its configured regions' and the rest.

    Ownership is the tenant, so a VM in a region since dropped from the configuration must stay
    visible to polls, deletes and the orphan sweep; otherwise it would read as gone and keep
    billing. A failed tenant listing raises (fail closed) rather than hiding VMs.
    """
    listed_at, listed = _tenant_projects.get(account.tenant_id, (0.0, ()))
    if not listed or time.time() - listed_at > TENANT_PROJECTS_TTL_S:
        ids = [
            (project.get("metadata") or {}).get("id")
            for project in items(
                "iam",
                "v2",
                "project",
                "list",
                "--parent-id",
                account.tenant_id,
                deadline_at=deadline_at,
                profile=account.profile,
            )
        ]
        if not all(isinstance(value, str) and value.startswith("project-") for value in ids):
            raise NebiusApiError("Nebius returned an invalid project list")
        listed = tuple(ids)
        _tenant_projects[account.tenant_id] = (time.time(), listed)
    configured = [
        region.project_id for region in regions().values() if region.account == account.name
    ]
    return list(dict.fromkeys([*configured, *listed]))


def _project_instances(*, deadline_at=None):
    """Every VM in every project of every configured account (each region is its own project).

    Each row carries the CLI profile it was listed under (``PROFILE_KEY``).
    """
    rows = []
    for account in accounts().values():
        for project in _projects(account, deadline_at=deadline_at):
            listed = items(
                "compute",
                "instance",
                "list",
                "--parent-id",
                project,
                deadline_at=deadline_at,
                profile=account.profile,
            )
            rows.extend({**item, PROFILE_KEY: account.profile} for item in listed)
    return rows


def list_instances(*, run_id=None, deadline_at=None):
    """Flash's VMs in the project (``run_id`` keeps only that run's), for reconciliation."""
    return [item for item in _project_instances(deadline_at=deadline_at) if _owned(item, run_id)]


def _instance(instance_id, *, deadline_at=None):
    if not isinstance(instance_id, str) or not _INSTANCE_ID.fullmatch(instance_id):
        raise ValueError("invalid Nebius instance id")
    # Listing within our project also avoids trusting an id from a different account.
    for item in list_instances(deadline_at=deadline_at):
        if item["metadata"]["id"] == instance_id:
            return item
    return None


def _state(item):
    """The VM's state; a STOPPED VM Nebius is still reconciling reads as in transit (STOPPING).

    Nebius reports a VM it has just created as STOPPED (reconciling) for a few seconds before
    STARTING, so a settled STOPPED is the only one that means the VM stopped (or was preempted).
    """
    status = item.get("status") or {}
    state = str(status.get("state", "")).upper()
    if state == "STOPPED" and status.get("reconciling"):
        return "STOPPING"
    return state


# A settled STOPPED VM at least this old was stopped (preempted or shut down), never just created:
# a fresh VM reads STOPPED only while Nebius is still reconciling it (see _state).
STOPPED_DELETE_MIN_AGE_S = 60.0
# One delete request's CLI budget; the request is not confirmed, a later pass re-checks.
DELETE_REQUEST_TIMEOUT_S = 30
# How long this process waits before requesting the same VM's deletion again.
DELETE_REQUEST_TTL_S = 60.0
_delete_requested = {}  # instance id -> when its deletion was last requested


def _created_at(item):
    raw = (item.get("metadata") or {}).get("created_at")
    if not isinstance(raw, str):
        return None
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def stopped_preemptible(item, *, min_age_s=STOPPED_DELETE_MIN_AGE_S, now=None):
    """True for a Flash-owned preemptible VM that settled in STOPPED.

    Nebius stops a preempted VM (on_preemption STOP) and keeps charging it to the region's
    preemptible-VM quota until it is deleted (2026-12-07: stopped VMs held slots while 45 runs
    queued). Flash never restarts a stopped VM (every poll and reconcile treats it as dead), so it
    only holds a slot. A VM younger than ``min_age_s`` is left to its own create's reconciliation.
    """
    if not _owned(item) or (item.get("spec") or {}).get("preemptible") is None:
        return False
    if _state(item) != "STOPPED":
        return False
    created = _created_at(item)
    return created is None or (time.time() if now is None else now) - created >= min_age_s


def request_delete(item, *, deadline_at=None):
    """Ask Nebius to delete one Flash-owned VM without waiting; True once deletion is requested.

    Idempotent and never fatal: a failed or timed-out request returns False and is retried by the
    next pass (the attempt's cleanup, the queue's slot check or the orphan sweep). A VM already
    deleting, or requested within ``DELETE_REQUEST_TTL_S``, is not requested again.
    """
    if not _owned(item):
        return False
    instance_id = (item.get("metadata") or {}).get("id")
    if not isinstance(instance_id, str) or not _INSTANCE_ID.fullmatch(instance_id):
        return False
    if str((item.get("status") or {}).get("state", "")).upper() == "DELETING":
        return True
    now = time.time()
    if now - _delete_requested.get(instance_id, float("-inf")) < DELETE_REQUEST_TTL_S:
        return True
    for stale in [key for key, at in _delete_requested.items() if now - at >= DELETE_REQUEST_TTL_S]:
        _delete_requested.pop(stale, None)
    _delete_requested[instance_id] = now
    try:
        call(
            "compute",
            "instance",
            "delete",
            "--id",
            instance_id,
            deadline_at=deadline_at,
            timeout_s=DELETE_REQUEST_TIMEOUT_S,
            profile=item.get(PROFILE_KEY, ""),
        )
    except (NebiusApiError, TimeoutError):
        _delete_requested.pop(instance_id, None)
        return False
    return True


def delete_stopped(rows, *, deadline_at=None):
    """Request deletion of every Flash-owned preemptible VM in ``rows`` that settled in STOPPED.

    Returns the ids whose deletion was requested. Starting, running, still-reconciling and
    non-Flash VMs are never touched.
    """
    return [
        item["metadata"]["id"]
        for item in rows
        if stopped_preemptible(item) and request_delete(item, deadline_at=deadline_at)
    ]


def get_instance(instance_id, *, deadline_at=None, delete_if_stopped=False):
    """The VM's normalized status, or None once it is gone.

    ``delete_if_stopped``: a VM that settled in STOPPED or ERROR is dead to the poll, which fails
    the attempt over at once, so request its deletion now instead of after the terminal reread,
    the retry decision and the next attempt's cleanup: a preempted Spot VM holds a
    preemptible-VM quota slot until it is deleted.
    """
    item = _instance(instance_id, deadline_at=deadline_at)
    if item is None:
        return None
    state = _state(item)
    if delete_if_stopped and state in {"STOPPED", "ERROR"}:
        request_delete(item, deadline_at=deadline_at)
    if state == "RUNNING":
        status = "running"
    elif state in {"STOPPED", "DELETING"}:
        status = "stopped"
    elif state == "ERROR":
        status = "error"
    elif state == "STOPPING":
        status = "stopping"
    else:
        status = "starting"
    return {"id": instance_id, "status": status}


def public_ip(instance_id, *, deadline_at=None):
    """The VM's global IPv4 address, or None while it is not assigned yet."""
    item = _instance(instance_id, deadline_at=deadline_at)
    if item is None:
        return None
    for interface in (item.get("status") or {}).get("network_interfaces") or []:
        raw = ((interface or {}).get("public_ip_address") or {}).get("address")
        if not isinstance(raw, str) or not raw:
            continue
        try:
            address = ipaddress.ip_address(raw.split("/", 1)[0])
        except ValueError:
            continue
        if address.version == 4 and address.is_global:
            return str(address)
    return None


def terminate(instance_id):
    deadline = time.time() + 180
    item = _instance(instance_id, deadline_at=deadline)
    if item is None:
        return
    # Deletion can outlast the synchronous CLI request. Reconcile the owned id
    # rather than treating the timeout as proof that deletion was rejected.
    with contextlib.suppress(NebiusApiError):
        call(
            "compute",
            "instance",
            "delete",
            "--id",
            instance_id,
            deadline_at=deadline,
            profile=item.get(PROFILE_KEY, ""),
        )
    while time.time() < deadline:
        if _instance(instance_id, deadline_at=deadline) is None:
            return
        time.sleep(min(2, max(0, deadline - time.time())))
    raise NebiusApiError("Nebius deletion is not confirmed")


def pricing_policy(gpu, project, *, region, deadline_at, profile="", max_price=None):
    """Reconcile a deterministic immutable Spot pricing policy at ``max_price``; never change one.

    ``max_price`` (USD per GPU-hour) is the bid a new VM runs under (``market.bid_usd``); policies
    are named by platform and price, so each distinct bid gets its own policy and VMs already
    running under another keep theirs.
    """
    shape = SPOT_GPUS[gpu]
    platform = shape.platform_in(region)
    if max_price is None:
        max_price = shape.keep_running_usd or 2 * shape.hourly_usd
    max_price = Decimal(str(max_price))
    if not (max_price.is_finite() and max_price > 0):
        raise NebiusApiError("Nebius Spot max price must be positive")
    name = "flashspot" + hashlib.sha256(f"{platform}:{max_price}".encode()).hexdigest()[:20]

    def find():
        for policy in items(
            "billing",
            "pricing-policy",
            "list",
            "--parent-id",
            project,
            deadline_at=deadline_at,
            profile=profile,
        ):
            if policy["metadata"].get("name") == name:
                spec = policy["spec"]
                if (
                    spec["compute_instance_spec"]["v1"]["platform"] != platform
                    or Decimal(str(spec["pricing"]["max_price_v1"]["max_price"])) != max_price
                ):
                    raise NebiusApiError("Nebius Spot policy differs from its named max price")
                return policy["metadata"]["id"]
        return None

    existing = find()
    if existing:
        return existing
    try:
        result = call(
            "billing",
            "pricing-policy",
            "create",
            "--parent-id",
            project,
            "--name",
            name,
            "--compute-instance-spec-v1-platform",
            platform,
            "--pricing-max-price-v1-max-price",
            str(max_price),
            deadline_at=deadline_at,
            profile=profile,
        )
        return result["metadata"]["id"]
    except (NebiusApiError, KeyError, TypeError):
        existing = find()
        if existing:
            return existing
        raise NebiusApiError("Nebius Spot pricing policy could not be created") from None


def _bid_policy(gpu, config, offer, *, deadline_at):
    """The pricing policy at today's market bid (``market.bid_usd``) for a VM from ``offer``."""
    from flash.providers.nebius.market import bid_usd

    try:
        return pricing_policy(
            gpu,
            config.project_id,
            region=config.nebius_region,
            deadline_at=deadline_at,
            profile=config.profile,
            max_price=bid_usd(gpu, config.nebius_region, offer.hourly_usd),
        )
    except (NebiusApiError, TimeoutError):
        # nothing was created yet: wait in the queue rather than fail the run.
        raise CapacityUnavailableError(
            "Nebius Spot pricing policy unavailable; requeuing",
            cause="pricing policy unavailable",
        ) from None


def _cancel_earlier_attempts(run_id, attempt, *, deadline_at):
    """Delete this run's VMs from earlier attempts before creating a new one.

    An ambiguous create (timeout, transport failure) requeues under a new attempt name, and Nebius
    can still create the old attempt's VM afterwards. The orphan sweep skips active runs, so remove
    any such VM here rather than let it bill beside the new attempt. Only one attempt of a run is
    ever live, so an earlier attempt's VM is never one Flash is still supervising.
    """
    for item in list_instances(run_id=run_id, deadline_at=deadline_at):
        raw = item["metadata"]["labels"].get("flash-attempt", "")
        if raw.isdigit() and int(raw) < attempt:
            terminate(item["metadata"]["id"])


def _is_quota(error) -> bool:
    """A ResourceExhausted that named a quota; anything else is the region out of GPU stock."""
    return getattr(error, "exhausted", "") == EXHAUSTED_QUOTA


def _raise_definitive_refusal(error, cause, gpu, run_id, region):
    """Requeue a create Nebius definitively refused, naming account blocks, quota and stock-outs.

    Reconciliation found no VM under this attempt's name, so nothing was created: requeue (a new
    attempt name) instead of failing.
    """
    from flash.providers.nebius import queue_board

    code = getattr(error, "code", "")
    account = (
        "account permission or authentication refused"
        if code in {"PermissionDenied", "Unauthenticated"}
        else None
    )
    if account:
        # An account block refuses every create until an operator fixes it; name that instead of
        # "capacity". Still a requeue, so runs recover once it is fixed.
        cause = f"{queue_board.account_refusal_text(account)} ({cause})"
        from flash.providers.nebius.queue import set_account_error

        set_account_error(run_id, cause)
    elif code in CAPACITY_CODES and _is_quota(error):
        # The preemptible-VM or GPU quota was full when the create landed; the queue reports it.
        queue_board.record_quota_refusal(gpu)
    elif code in CAPACITY_CODES:
        # The region had no Spot GPUs of this type: stock, not quota; the queue reports that.
        queue_board.record_stockout(gpu)
    if account or code in CAPACITY_CODES:
        # This account will refuse the pair again: rule it out now, so the next attempt takes the
        # same class in the next account (then the next class) instead of retrying it.
        from flash.providers.nebius import offer_failures

        offer_failures.record(run_id, region, gpu, rule_out=True)
    raise CapacityUnavailableError(
        f"Nebius refused the Spot create ({cause}); requeuing", cause=cause
    ) from None


def needs_public_ip(payload) -> bool:
    """Whether this attempt's VM must be reachable from the internet.

    Only a custom session is: its controller connects straight to the VM (``CUSTOM_SESSION_PORT``,
    published only for custom runs). Training workers only dial out (registry, Hugging Face, Azure,
    the control plane), which Nebius's default egress gateway serves without a public address. A
    public IPv4 per VM made the region's small ``vpc.ipv4-address.public.count`` quota cap how many
    Spot VMs could run at once.
    """
    try:
        return json.loads(payload.get("job_spec_json") or "{}").get("algorithm") == "custom"
    except (TypeError, ValueError, AttributeError):
        return True  # unreadable spec: keep the old, always-reachable behavior


def _instance_body(
    *,
    name,
    labels,
    config,
    platform,
    preset,
    disk_gb,
    policy_id,
    user_data,
    public_ip,
    filesystem_id="",
):
    """The Nebius ``compute instance create`` body for one Spot attempt."""
    interface = {"name": "eth0", "subnet_id": config.subnet_id, "ip_address": {}}
    if public_ip:
        interface["public_ip_address"] = {}
    body = {
        "metadata": {"parent_id": config.project_id, "name": name, "labels": labels},
        "spec": {
            "resources": {"platform": platform, "preset": preset},
            "boot_disk": {
                "attach_mode": "READ_WRITE",
                "managed_disk": {
                    "name": name + "-boot",
                    "spec": {
                        "type": "NETWORK_SSD_NON_REPLICATED",
                        # Fast ephemeral scratch for image layers and training; NRD disks
                        # require 93-GiB units.
                        "size_gibibytes": max(279, ((int(disk_gb) + 92) // 93) * 93),
                        "source_image_id": config.image_id,
                    },
                },
            },
            "network_interfaces": [interface],
            "recovery_policy": "FAIL",
            "preemptible": {"on_preemption": "STOP"},
            "spot_pricing_policy": {"id": policy_id},
            "cloud_init_user_data": user_data,
        },
    }
    if filesystem_id:
        # the region's shared base-weight cache; the launcher mounts it by tag (weight_cache_host)
        body["spec"]["filesystems"] = [
            {
                "attach_mode": "READ_WRITE",
                "mount_tag": WEIGHT_CACHE_MOUNT_TAG,
                "existing_filesystem": {"id": filesystem_id},
            }
        ]
    return body


def _without_filesystem(body):
    spec = {key: value for key, value in body["spec"].items() if key != "filesystems"}
    return {**body, "spec": spec}


# A site whose create refused the attached weight-cache filesystem but accepted the same VM without
# it (a deleted or misconfigured filesystem): create there without the cache for a while.
FILESYSTEM_REFUSED_TTL_S = 1800
_filesystem_refused = {}  # site key -> when


def _weight_cache_filesystem(config, weight_cache):
    if not weight_cache or not config.weight_cache_filesystem_id:
        return ""
    refused_at = _filesystem_refused.get(config.name)
    if refused_at is not None and time.time() - refused_at < FILESYSTEM_REFUSED_TTL_S:
        return ""
    return config.weight_cache_filesystem_id


def _reconcile_attempt(run_id, name, labels, dead, *, refused=False, deadline_at=None):
    """The id of this attempt's VM to adopt, or None when there is none.

    A dead VM (stopped, deleting or in error) cannot run anything, so it is deleted (its id added
    to ``dead`` unless ``refused``) and the attempt requeued instead of failing the run as
    unreconciled. A quota refusal leaves such a record (ERROR, then deleted ~20 s later;
    2026-12-03: every create in eu-north1 was refused for its public IPv4 quota and 37 runs failed
    this way), and so does a VM Nebius preempts while its create is still running ("operation was
    aborted due to vm preemption"; also 2026-12-03, failing runs as unreconciled_create). Every
    later attempt deletes earlier attempts' VMs before it creates, so a dead record whose deletion
    is not yet confirmed is harmless. ``refused``: Nebius definitively refused the create.
    """
    matches = [
        item
        for item in list_instances(run_id=run_id, deadline_at=deadline_at)
        if item["metadata"].get("name") == name
    ]
    if len(matches) > 1:
        raise UnreconciledCreateError("Multiple Nebius VMs exist for this attempt")
    if not matches:
        return None
    item = matches[0]
    if item["metadata"].get("labels") != labels:
        raise UnreconciledCreateError("Nebius attempt name belongs to another launch")
    if _state(item) in _STOPPED:
        if not refused:
            dead.append(item["metadata"]["id"])
        with contextlib.suppress(NebiusApiError, TimeoutError):
            terminate(item["metadata"]["id"])
        return None
    return item["metadata"]["id"]


def _user_data(payload, capsule, image_reference, deadline_at, weight_cache, filesystem_id):
    from flash.providers.nebius.bootstrap import startup_script

    cache = {**weight_cache, "mount_tag": WEIGHT_CACHE_MOUNT_TAG} if filesystem_id else None
    return startup_script(
        payload, capsule, image_reference, deadline_at=deadline_at, weight_cache=cache
    )


def _submit_create(body, config, deadline_at):
    # The CLI waits for the create operation; give it room so the outcome is rarely unknown.
    result = call(
        "compute",
        "instance",
        "create",
        body=body,
        deadline_at=deadline_at,
        timeout_s=CREATE_TIMEOUT_S,
        profile=config.profile,
    )
    instance_id = result["metadata"]["id"]
    if not isinstance(instance_id, str) or not _INSTANCE_ID.fullmatch(instance_id):
        raise ValueError("invalid instance identity")
    return instance_id


def _create_without_filesystem(error, body, config, deadline_at, reconcile_refused):
    """Retry a definitively refused create that attached the weight cache, once, without it.

    The filesystem may be the cause (deleted, in another project), and the cache must never cost a
    run its VM. Returns ``(instance id, None)``, or ``(None, error)`` for the caller's usual
    refusal handling: the retry's own error, or the original one if the attempt could not be
    reconciled (then nothing is retried, to never risk a second VM).
    """
    try:
        existing = reconcile_refused()
    except (NebiusApiError, TimeoutError):
        return None, error
    if existing:
        return existing, None
    try:
        instance_id = _submit_create(_without_filesystem(body), config, deadline_at)
    except (NebiusApiError, KeyError, TypeError, ValueError) as retry_error:
        return None, retry_error
    _filesystem_refused[config.name] = time.time()
    return instance_id, None


def create(
    *,
    name,
    offer,
    payload,
    image_reference,
    gpu,
    gpu_count,
    capsule,
    disk_gb,
    deadline_at,
    weight_cache=None,
):
    """Create (or adopt) this attempt's VM.

    ``weight_cache`` ({"model", "revision"}, see ``weight_cache.plan``) attaches the site's
    weight-cache filesystem when it has one; the VM works the same without it.
    """

    if offer.gpu != gpu or offer.count != gpu_count:
        raise ValueError("Nebius offer does not fit the requested GPU shape")
    config = regions().get(offer.region)
    if config is None:
        raise ValueError(f"Nebius region {offer.region!r} is not configured")
    shape = SPOT_GPUS[gpu]
    labels = {
        "flash-owner": "flash-training",
        "flash-run": payload["run_id"],
        "flash-attempt": str(payload["attempt"]),
        "flash-spec": hashlib.sha256(payload["job_spec_json"].encode()).hexdigest(),
        "flash-source": hashlib.sha256(
            json.dumps(payload["source_snapshot"], sort_keys=True).encode()
        ).hexdigest(),
    }

    dead = []

    def reconcile(*, refused=False):
        return _reconcile_attempt(
            payload["run_id"], name, labels, dead, refused=refused, deadline_at=deadline_at
        )

    existing = reconcile()
    if existing:
        return existing
    if dead:
        # A dead VM already holds this attempt's name (e.g. a plane stopped mid-create): it was
        # just deleted, so requeue under a new attempt name rather than reuse this one.
        raise CapacityUnavailableError(
            "Nebius attempt VM was dead; deleted it, requeuing", cause="dead attempt VM"
        )
    if int(payload["attempt"]) > 0:
        try:
            _cancel_earlier_attempts(
                payload["run_id"], int(payload["attempt"]), deadline_at=deadline_at
            )
        except (NebiusApiError, TimeoutError, KeyError, TypeError, ValueError):
            # Without confirming earlier attempts hold no live VM, a new VM could run beside a
            # late one. Requeue instead; the next attempt retries the cleanup first.
            raise CapacityUnavailableError(
                "Could not confirm earlier Nebius attempts are deleted; requeuing",
                cause="earlier attempt cleanup unavailable",
            ) from None
    policy_id = _bid_policy(gpu, config, offer, deadline_at=deadline_at)
    filesystem_id = _weight_cache_filesystem(config, weight_cache)
    body = _instance_body(
        name=name,
        labels=labels,
        config=config,
        platform=shape.platform_in(config.nebius_region),
        preset=shape.preset(gpu_count),
        disk_gb=disk_gb,
        policy_id=policy_id,
        user_data=_user_data(
            payload, capsule, image_reference, deadline_at, weight_cache, filesystem_id
        ),
        public_ip=needs_public_ip(payload),
        filesystem_id=filesystem_id,
    )
    try:
        return _submit_create(body, config, deadline_at)
    except (NebiusApiError, KeyError, TypeError, ValueError) as error:
        code = getattr(error, "code", "")
        # a full GPU pool is not the filesystem's fault: no cacheless retry (or cacheless marking).
        if code and filesystem_id and code not in CAPACITY_CODES:
            existing, error = _create_without_filesystem(
                error, body, config, deadline_at, lambda: reconcile(refused=True)
            )
            if existing:
                return existing
            code = getattr(error, "code", "")
        if code in CAPACITY_CODES and _is_quota(error):
            # "quota" lets the queue and requeue lines say the quota was full, not "capacity".
            cause = f"nebius {code}: preemptible VM or GPU quota full"
        elif code in CAPACITY_CODES:
            # never "quota": the requeue line reads "capacity" and nobody chases a quota increase.
            cause = f"nebius {code}: no {gpu} Spot GPUs in stock in {offer.region}"
        elif code:
            cause = f"nebius {code}"
        elif isinstance(error, NebiusApiError):
            cause = "transport error or timeout"
        else:
            cause = "invalid create response"

        def reconciled(*, refused=False):
            try:
                return reconcile(refused=refused)
            except (NebiusApiError, TimeoutError):
                raise UnreconciledCreateError(
                    "Nebius launch reconciliation unavailable; refusing duplicate allocation",
                    cause=cause,
                ) from None

        existing = reconciled(refused=bool(code))
        if existing:
            return existing
        if code:
            _raise_definitive_refusal(error, cause, gpu, payload["run_id"], offer.region)
        # A timeout, transport failure or unreadable answer may still have created the VM after the
        # listing above. Look once more after a bounded pause and adopt a late VM. If none appeared,
        # requeue: the next attempt deletes any VM this one creates late before it creates.
        time.sleep(max(0, min(CREATE_RECHECK_SECONDS, deadline_at - time.time())))
        existing = reconciled()
        if existing:
            return existing
        if dead:
            # The VM died during its own create (preempted): count it against the pair like a
            # preemption after boot, so the run retries it once and then moves on.
            from flash.providers.nebius import offer_failures

            offer_failures.record(payload["run_id"], offer.region, gpu)
            raise CapacityUnavailableError(
                f"Nebius Spot VM died during its create ({cause}); deleted it, requeuing",
                cause=cause,
            ) from None
        raise CapacityUnavailableError(
            f"Nebius Spot create outcome unknown ({cause}) and no VM appeared; requeuing",
            cause=cause,
            definitive=False,
        ) from None
