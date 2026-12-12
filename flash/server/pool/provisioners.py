"""Rent and return the GPU VMs that run pool workers: Nebius Spot first, Lambda on-demand fallback.

A pool worker is a long-lived VM, not a training attempt, so its VMs carry their own ownership
marks (Nebius label ``flash-owner=flash-pool``; Lambda name ``flashpool-<worker id>``). The training
orphan sweeps never see them, and ``sweep_orphans`` here deletes only pool VMs whose worker the
registry no longer tracks.

Every VM runs one worker container on one GPU (training workers are 1 GPU each) from cloud-init.
The launch contract the worker image honors:

* command ``FLASH_POOL_WORKER_COMMAND`` (default ``python -m flash.pool.worker``) in
  ``FLASH_POOL_WORKER_IMAGE`` (required: an image that runs the pool worker; unset = no launches);
* env ``FLASH_POOL_WORKER_ID``, ``FLASH_POOL_BASE_MODEL``, ``FLASH_POOL_PORT``,
  ``FLASH_POOL_MAX_SESSIONS``, ``FREESOLO_INTERNAL_KEY`` (to verify tokens) and the TLS identity
  at ``FLASH_POOL_TLS_CERT_FILE`` / ``FLASH_POOL_TLS_KEY_FILE``, plus every variable named in
  ``FLASH_POOL_WORKER_ENV_PASSTHROUGH`` (default ``HF_TOKEN,FLASH_ARTIFACT_BLOB_SAS_URL``).
"""

from __future__ import annotations

import json
import os
import re
import shlex
import time
from dataclasses import dataclass, field
from typing import Protocol

from flash.providers.core.base import CapacityUnavailableError

POOL_OWNER = "flash-pool"
WORKER_LABEL = "flash-pool-worker"
NAME_PREFIX = "flashpool-"
PASSTHROUGH_ENV = "FLASH_POOL_WORKER_ENV_PASSTHROUGH"
DEFAULT_PASSTHROUGH = ("HF_TOKEN", "FLASH_ARTIFACT_BLOB_SAS_URL")
ROOT = "/opt/flash-pool"
_WORKER_ID = re.compile(r"[a-z0-9][a-z0-9-]{2,40}")


@dataclass(frozen=True)
class WorkerLaunch:
    worker_id: str
    base_model: str
    gpu: str
    image: str
    command: str
    port: int
    max_sessions: int
    disk_gb: int = 300
    env: dict[str, str] = field(default_factory=dict)
    tls: dict[str, str] | None = None


@dataclass(frozen=True)
class Launched:
    provider: str
    instance_id: str
    region: str
    gpu: str
    hourly_usd: float


class Provisioner(Protocol):
    name: str

    def launch(self, spec: WorkerLaunch) -> Launched: ...
    def address(self, instance_id: str) -> str | None: ...
    def alive(self, instance_id: str) -> bool | None: ...
    def terminate(self, instance_id: str) -> None: ...
    def owned(self) -> list[tuple[str, str]]: ...


def worker_env(spec: WorkerLaunch) -> dict[str, str]:
    names = os.environ.get(PASSTHROUGH_ENV)
    passthrough = (
        tuple(n.strip() for n in names.split(",") if n.strip())
        if names is not None
        else DEFAULT_PASSTHROUGH
    )
    env = {name: os.environ[name] for name in passthrough if os.environ.get(name)}
    env.update(
        FLASH_POOL_WORKER_ID=spec.worker_id,
        FLASH_POOL_BASE_MODEL=spec.base_model,
        FLASH_POOL_PORT=str(spec.port),
        FLASH_POOL_MAX_SESSIONS=str(spec.max_sessions),
        FREESOLO_INTERNAL_KEY=os.environ.get("FREESOLO_INTERNAL_KEY", ""),
    )
    if spec.tls:
        env.update(
            FLASH_POOL_TLS_CERT_FILE=f"{ROOT}/tls.crt", FLASH_POOL_TLS_KEY_FILE=f"{ROOT}/tls.key"
        )
    env.update(spec.env)
    for key, value in env.items():
        if "\n" in value or "\r" in value:
            raise ValueError(f"worker env {key} must be a single line")
    return env


def user_data(spec: WorkerLaunch) -> str:
    """``#cloud-config`` that starts the worker container (JSON is valid YAML).

    Secrets go to 0600 files, never argv or the cloud-init log. They do sit in the provider's
    instance metadata, readable by principals with compute access to the project.
    """
    files = [
        {
            "path": f"{ROOT}/worker.env",
            "permissions": "0600",
            "content": "".join(f"{k}={v}\n" for k, v in worker_env(spec).items()),
        }
    ]
    if spec.tls:
        files += [
            {"path": f"{ROOT}/tls.crt", "permissions": "0644", "content": spec.tls["cert"]},
            {"path": f"{ROOT}/tls.key", "permissions": "0600", "content": spec.tls["key"]},
        ]
    image = shlex.quote(spec.image)
    run = (
        f"for i in 1 2 3 4 5; do docker pull --quiet {image} && break; sleep 20; done; "
        "docker rm -f flash-pool-worker >/dev/null 2>&1; "
        "docker run -d --restart unless-stopped --gpus all --ipc=host --name flash-pool-worker "
        f"--env-file {ROOT}/worker.env -v {ROOT}:{ROOT}:ro -p {spec.port}:{spec.port} "
        f"{image} {spec.command}"
    )
    config = {"write_files": files, "runcmd": [["bash", "-c", run]]}
    return "#cloud-config\n" + json.dumps(config)


def _deadline(seconds: float = 600.0) -> float:
    return time.time() + seconds


class NebiusPoolProvisioner:
    """One preemptible Nebius VM per worker, at the queue's bid policy, with a public address."""

    name = "nebius"

    def _pool_instances(self) -> list[dict]:
        from flash.providers.nebius import api

        return [
            item
            for item in api._project_instances(deadline_at=_deadline(120))
            if ((item.get("metadata") or {}).get("labels") or {}).get("flash-owner") == POOL_OWNER
        ]

    def _find(self, instance_id: str) -> dict | None:
        for item in self._pool_instances():
            if (item.get("metadata") or {}).get("id") == instance_id:
                return item
        return None

    def _offer(self, gpu: str):
        from flash.providers.nebius import capacity, prices, queue

        offers = [
            offer
            for offer in prices.affordable_offers(deadline_at=_deadline(60))
            if offer.gpu == gpu and offer.count == 1
        ]
        offers = [offer for offer in offers if capacity.slot_available(offer.region)]
        if not offers:
            raise CapacityUnavailableError(f"no Nebius Spot {gpu} slot for a pool worker")
        return queue.best_offer(offers)

    def launch(self, spec: WorkerLaunch) -> Launched:
        from flash.providers.nebius import api
        from flash.providers.nebius.config import regions
        from flash.providers.nebius.pricing import SPOT_GPUS

        offer = self._offer(spec.gpu)
        site = regions()[offer.region]
        shape = SPOT_GPUS[spec.gpu]
        deadline = _deadline()
        body = api._instance_body(
            name=f"{NAME_PREFIX}{spec.worker_id}",
            labels={"flash-owner": POOL_OWNER, WORKER_LABEL: spec.worker_id},
            config=site,
            platform=shape.platform_in(site.nebius_region),
            preset=shape.preset(1),
            disk_gb=spec.disk_gb,
            policy_id=api._bid_policy(spec.gpu, site, offer, deadline_at=deadline),
            user_data=user_data(spec),
            public_ip=True,
        )
        try:
            instance_id = api._submit_create(body, site, deadline)
        except Exception:
            adopted = self._by_worker(spec.worker_id)
            if adopted is None:
                raise
            instance_id = adopted
        return Launched("nebius", instance_id, offer.region, spec.gpu, offer.hourly_usd)

    def _by_worker(self, worker_id: str) -> str | None:
        for item in self._pool_instances():
            meta = item.get("metadata") or {}
            if (meta.get("labels") or {}).get(WORKER_LABEL) == worker_id:
                return meta.get("id")
        return None

    def address(self, instance_id: str) -> str | None:
        import ipaddress

        item = self._find(instance_id)
        for interface in ((item or {}).get("status") or {}).get("network_interfaces") or []:
            raw = ((interface or {}).get("public_ip_address") or {}).get("address")
            if isinstance(raw, str) and raw:
                address = ipaddress.ip_address(raw.split("/", 1)[0])
                if address.version == 4 and address.is_global:
                    return str(address)
        return None

    def alive(self, instance_id: str) -> bool | None:
        from flash.providers.nebius import api

        item = self._find(instance_id)
        if item is None:
            return False
        return api._state(item) not in {"STOPPED", "DELETING", "ERROR"}

    def terminate(self, instance_id: str) -> None:
        from flash.providers.nebius import api
        from flash.providers.nebius.client import call

        item = self._find(instance_id)
        if item is None:
            return
        call(
            "compute",
            "instance",
            "delete",
            "--id",
            instance_id,
            deadline_at=_deadline(180),
            profile=item.get(api.PROFILE_KEY, ""),
        )

    def owned(self) -> list[tuple[str, str]]:
        out = []
        for item in self._pool_instances():
            meta = item.get("metadata") or {}
            out.append((meta.get("id", ""), (meta.get("labels") or {}).get(WORKER_LABEL, "")))
        return out


class LambdaPoolProvisioner:
    """On-demand Lambda 1xH100, the configured fallback when Spot has no slot."""

    name = "lambda"

    def _instances(self) -> list[dict]:
        from flash.providers.lambda_.client import call

        listed = call("GET", "/instances", deadline_at=_deadline(60))
        return [
            row
            for row in (listed if isinstance(listed, list) else [])
            if isinstance(row, dict)
            and str(row.get("name") or "").startswith(NAME_PREFIX)
            and row.get("status") != "terminated"
        ]

    def _find(self, instance_id: str) -> dict | None:
        return next((row for row in self._instances() if row.get("id") == instance_id), None)

    def launch(self, spec: WorkerLaunch) -> Launched:
        from flash.providers.lambda_ import api
        from flash.providers.lambda_.client import LAUNCH_PATH, call
        from flash.providers.lambda_.config import settings

        offers = [o for o in api.offers() if o.gpu == spec.gpu and o.count == 1 and o.regions]
        if not offers:
            raise CapacityUnavailableError(f"no Lambda {spec.gpu} capacity for a pool worker")
        offer = min(offers, key=lambda o: o.hourly_usd)
        name = f"{NAME_PREFIX}{spec.worker_id}"
        body = {
            "region_name": offer.regions[0],
            "instance_type_name": offer.instance_type,
            "ssh_key_names": [settings()["ssh_key_name"]],
            "name": name,
            "quantity": 1,
            "user_data": user_data(spec),
        }
        try:
            result = call("POST", LAUNCH_PATH, body=body, deadline_at=_deadline(120), retries=0)
            instance_id = (result or {}).get("instance_ids", [None])[0]
        except Exception:
            instance_id = None
        if not instance_id:
            found = next((r for r in self._instances() if r.get("name") == name), None)
            if found is None:
                raise CapacityUnavailableError("Lambda pool launch refused or unknown")
            instance_id = found["id"]
        return Launched("lambda", instance_id, offer.regions[0], spec.gpu, offer.hourly_usd)

    def address(self, instance_id: str) -> str | None:
        found = self._find(instance_id)
        ip = (found or {}).get("ip")
        return ip if isinstance(ip, str) and ip else None

    def alive(self, instance_id: str) -> bool | None:
        found = self._find(instance_id)
        if found is None:
            return False
        if found.get("status") == "terminating":
            return False
        return None if found.get("status") == "unhealthy" else True

    def terminate(self, instance_id: str) -> None:
        from flash.providers.lambda_.client import call

        if self._find(instance_id) is None:
            return
        call(
            "POST",
            "/instance-operations/terminate",
            body={"instance_ids": [instance_id]},
            deadline_at=_deadline(120),
        )

    def owned(self) -> list[tuple[str, str]]:
        return [(row["id"], str(row["name"])[len(NAME_PREFIX) :]) for row in self._instances()]


def configured_provisioners(names: tuple[str, ...]) -> list[Provisioner]:
    """The configured providers in preference order, skipping any without credentials."""
    out: list[Provisioner] = []
    for name in names:
        if name == "nebius":
            from flash.providers.nebius.config import configured

            if configured():
                out.append(NebiusPoolProvisioner())
        elif name == "lambda":
            from flash.providers.lambda_.config import configured as lambda_configured

            if lambda_configured():
                out.append(LambdaPoolProvisioner())
    return out


def valid_worker_id(worker_id: str) -> bool:
    return bool(_WORKER_ID.fullmatch(worker_id))
