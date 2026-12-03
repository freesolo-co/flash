"""Control-plane-only Nebius scope for the authenticated Nebius CLI, across regions.

Nebius gives each region its own project, subnet and host image, and counts the preemptible-VM
quota per region. ``FLASH_NEBIUS_REGIONS`` lists every region Spot may use, as JSON::

    {"eu-north1": {"project_id": "project-...", "subnet_id": "vpcsubnet-...",
                   "image_id": "computeimage-...", "preemptible_vm_limit": 10}, ...}

``preemptible_vm_limit`` is optional (the region's `compute.instance.preemptible.count` quota; set
it so runs queue for a free slot instead of being refused). Ownership is the tenant
(``FLASH_NEBIUS_TENANT_ID``), so adding or removing a region never orphans a live VM's handle.
"""

import hashlib
import json
import os
import shutil
from dataclasses import dataclass


@dataclass(frozen=True)
class Region:
    name: str
    project_id: str
    subnet_id: str
    image_id: str
    preemptible_vm_limit: int | None = None


def tenant_id() -> str:
    return os.environ.get("FLASH_NEBIUS_TENANT_ID", "").strip()


def regions() -> dict[str, Region]:
    """Every configured region; raises ValueError on a malformed FLASH_NEBIUS_REGIONS."""
    raw = os.environ.get("FLASH_NEBIUS_REGIONS", "").strip()
    if not raw:
        return {}
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("FLASH_NEBIUS_REGIONS must be a JSON object keyed by region")
    result = {}
    for name, entry in data.items():
        if not isinstance(name, str) or not name or not isinstance(entry, dict):
            raise ValueError("FLASH_NEBIUS_REGIONS entries must be objects keyed by region")
        fields = {}
        for key in ("project_id", "subnet_id", "image_id"):
            value = entry.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"FLASH_NEBIUS_REGIONS[{name!r}] needs {key}")
            fields[key] = value.strip()
        limit = entry.get("preemptible_vm_limit")
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError(
                f"FLASH_NEBIUS_REGIONS[{name!r}].preemptible_vm_limit must be a positive integer"
            )
        result[name] = Region(name, preemptible_vm_limit=limit, **fields)
    return result


def configured() -> bool:
    try:
        return bool(tenant_id() and regions()) and shutil.which("nebius") is not None
    except ValueError:
        return False


def scope_fingerprint() -> str:
    if not tenant_id():
        raise RuntimeError(
            "Configure FLASH_NEBIUS_TENANT_ID and FLASH_NEBIUS_REGIONS for Nebius Spot"
        )
    return hashlib.sha256(f"nebius:{tenant_id()}".encode()).hexdigest()
