"""Control-plane-only Nebius scope for the authenticated Nebius CLI, across accounts and regions.

One account (the default) is configured as before::

    FLASH_NEBIUS_TENANT_ID=tenant-...
    FLASH_NEBIUS_REGIONS={"eu-north1": {"project_id": "project-...", "subnet_id": "vpcsubnet-...",
                          "image_id": "computeimage-...", "preemptible_vm_limit": 10}, ...}

Several accounts (each its own tenant, quotas and ``nebius`` CLI profile) replace both with
``FLASH_NEBIUS_ACCOUNTS``::

    {"main": {"profile": "flash-spot-test", "tenant_id": "tenant-...", "regions": {...}},
     "second": {"profile": "flash-spot-2", "tenant_id": "tenant-...", "regions": {...}}}

Every (account, region) pair is a *site*. Its key is the region name for the single-account form
and ``"<account>/<region>"`` otherwise; the queue, slot counts, retry bookkeeping and VM handles
all key on it, so each account's per-region quotas are counted separately. ``preemptible_vm_limit``
is optional (the region's `compute.instance.preemptible.count` quota; set it so runs queue for a
free slot instead of being refused). Ownership is the tenant, so adding or removing a region never
orphans a live VM's handle; the first account's tenant is the run-level owner scope.

``weight_cache_filesystem_id`` is optional too: a Nebius shared filesystem
(``computefilesystem-...``) in that site's project and region, attached to every Spot VM there as
the base-model weight cache (see ``weight_cache_host``). Without it the site's VMs download the base
weights themselves, as before.
"""

import hashlib
import json
import os
import re
import shutil
from dataclasses import dataclass


@dataclass(frozen=True)
class Region:
    name: str  # the site key (see module docstring)
    project_id: str
    subnet_id: str
    image_id: str
    preemptible_vm_limit: int | None = None
    # the Nebius region (eu-north1, ...); the site key for the single-account form
    nebius_region: str = ""
    account: str = ""
    profile: str = ""  # the nebius CLI profile; "" uses the CLI's default profile
    tenant_id: str = ""
    # a shared filesystem in this site's project holding the base-model weight cache; "" for none
    weight_cache_filesystem_id: str = ""

    def __post_init__(self) -> None:
        if not self.nebius_region:
            object.__setattr__(self, "nebius_region", self.name)


@dataclass(frozen=True)
class Account:
    name: str
    profile: str
    tenant_id: str


def _parse_regions(data, *, where, account="", profile="", tenant=""):
    if not isinstance(data, dict):
        raise ValueError(f"{where} must be a JSON object keyed by region")
    result = {}
    for region, entry in data.items():
        if (
            not isinstance(region, str)
            or not region
            or "/" in region
            or not isinstance(entry, dict)
        ):
            raise ValueError(f"{where} entries must be objects keyed by region")
        fields = {}
        for key in ("project_id", "subnet_id", "image_id"):
            value = entry.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{where}[{region!r}] needs {key}")
            fields[key] = value.strip()
        limit = entry.get("preemptible_vm_limit")
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError(f"{where}[{region!r}].preemptible_vm_limit must be a positive integer")
        filesystem = entry.get("weight_cache_filesystem_id")
        if filesystem is not None and (
            not isinstance(filesystem, str)
            or not re.fullmatch(r"computefilesystem-[A-Za-z0-9_-]+", filesystem.strip())
        ):
            raise ValueError(
                f"{where}[{region!r}].weight_cache_filesystem_id must be a computefilesystem- id"
            )
        key = f"{account}/{region}" if account else region
        result[key] = Region(
            key,
            preemptible_vm_limit=limit,
            weight_cache_filesystem_id=(filesystem or "").strip(),
            nebius_region=region,
            account=account,
            profile=profile,
            tenant_id=tenant,
            **fields,
        )
    return result


def _accounts_raw():
    raw = os.environ.get("FLASH_NEBIUS_ACCOUNTS", "").strip()
    if not raw:
        return None
    data = json.loads(raw)
    if not isinstance(data, dict) or not data:
        raise ValueError("FLASH_NEBIUS_ACCOUNTS must be a non-empty JSON object keyed by account")
    for name, entry in data.items():
        if not isinstance(name, str) or not name or "/" in name or not isinstance(entry, dict):
            raise ValueError("FLASH_NEBIUS_ACCOUNTS entries must be objects keyed by account")
        for key in ("profile", "tenant_id"):
            value = entry.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"FLASH_NEBIUS_ACCOUNTS[{name!r}] needs {key}")
    tenants = [entry["tenant_id"].strip() for entry in data.values()]
    if len(set(tenants)) != len(tenants):
        raise ValueError("FLASH_NEBIUS_ACCOUNTS lists the same tenant twice")
    return data


def accounts() -> dict[str, Account]:
    """Every configured account, the run-level owner first; raises ValueError on bad config."""
    data = _accounts_raw()
    if data is None:
        tenant = os.environ.get("FLASH_NEBIUS_TENANT_ID", "").strip()
        return {"": Account("", "", tenant)} if tenant else {}
    return {
        name: Account(name, entry["profile"].strip(), entry["tenant_id"].strip())
        for name, entry in data.items()
    }


def tenant_id() -> str:
    """The run-level owner tenant: the single account's, or the first listed account's."""
    try:
        listed = accounts()
    except ValueError:
        return ""
    return next(iter(listed.values())).tenant_id if listed else ""


def regions() -> dict[str, Region]:
    """Every configured site; raises ValueError on a malformed configuration."""
    data = _accounts_raw()
    if data is None:
        raw = os.environ.get("FLASH_NEBIUS_REGIONS", "").strip()
        if not raw:
            return {}
        tenant = os.environ.get("FLASH_NEBIUS_TENANT_ID", "").strip()
        return _parse_regions(json.loads(raw), where="FLASH_NEBIUS_REGIONS", tenant=tenant)
    result = {}
    for name, entry in data.items():
        result.update(
            _parse_regions(
                entry.get("regions"),
                where=f"FLASH_NEBIUS_ACCOUNTS[{name!r}].regions",
                account=name,
                profile=entry["profile"].strip(),
                tenant=entry["tenant_id"].strip(),
            )
        )
    return result


def configured() -> bool:
    try:
        return bool(tenant_id() and regions()) and shutil.which("nebius") is not None
    except ValueError:
        return False


def weight_cache_sites() -> dict[str, str]:
    """Site key -> weight-cache filesystem id, for every site that has one."""
    try:
        sites = regions()
    except ValueError:
        return {}
    return {
        key: site.weight_cache_filesystem_id
        for key, site in sites.items()
        if site.weight_cache_filesystem_id
    }


def _fingerprint(tenant: str) -> str:
    return hashlib.sha256(f"nebius:{tenant}".encode()).hexdigest()


def scope_fingerprint(tenant: str | None = None) -> str:
    """Owner scope of ``tenant`` (default: the run-level owner tenant)."""
    tenant = tenant_id() if tenant is None else tenant
    if not tenant:
        raise RuntimeError(
            "Configure FLASH_NEBIUS_TENANT_ID and FLASH_NEBIUS_REGIONS (or FLASH_NEBIUS_ACCOUNTS) "
            "for Nebius Spot"
        )
    return _fingerprint(tenant)


def owns_scope(scope: str) -> bool:
    """Whether ``scope`` belongs to any configured account."""
    try:
        listed = accounts()
    except ValueError:
        return False
    return any(scope == _fingerprint(account.tenant_id) for account in listed.values())
