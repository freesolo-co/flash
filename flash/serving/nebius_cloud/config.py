"""Serving-host settings for Nebius Spot workers: switch, sites, models and the price cap.

``FLASH_VM_NEBIUS_SITES`` has the shape of training's ``FLASH_NEBIUS_ACCOUNTS`` (one entry per
account, each with its ``nebius`` CLI profile, tenant and regions) plus serving's own limits::

    {"second": {"profile": "flash-2", "tenant_id": "tenant-...", "regions": {
        "us-central1": {"project_id": "project-...", "subnet_id": "vpcsubnet-...",
                        "image_id": "computeimage-...", "preemptible_vm_limit": 8,
                        "public_ip_limit": 10, "serving_vm_limit": 4, "training_reserve": 2,
                        "filesystem_id": "computefilesystem-..."}}}}

Serving shares these projects with training: ``preemptible_vm_limit`` is the project's
``compute.instance.preemptible.count`` quota, counted live over every owner; serving launches only
while ``training_reserve`` slots stay free after it, and never holds more than ``serving_vm_limit``
VMs in one site. ``public_ip_limit`` is the project's ``vpc.ipv4-address.public.count`` quota
(each serving VM needs a public IPv4: the router dials it). ``filesystem_id`` (optional) is a
shared filesystem mounted as the worker's weight and compile cache. Site order is the
configuration order with US regions first (the router is in Azure East US).
"""

import json
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from flash.serving.lambda_cloud.config import placements

MODE_ENV = "FLASH_VM_NEBIUS_SPOT"
SITES_ENV = "FLASH_VM_NEBIUS_SITES"
MODELS_ENV = "FLASH_VM_NEBIUS_SPOT_MODELS"
MAX_USD_ENV = "FLASH_VM_NEBIUS_MAX_USD"
MODES = ("off", "shadow", "serve")
# Spot classes a serving worker may run on (the model's Lambda placements decide which apply).
SERVING_GPUS = ("H100", "H200")
DEFAULT_MAX_USD = Decimal("2.00")
DEFAULT_SERVING_VM_LIMIT = 4
DEFAULT_TRAINING_RESERVE = 2


@dataclass(frozen=True)
class Site:
    key: str  # "<account>/<region>"
    account: str
    profile: str
    tenant_id: str
    region: str
    project_id: str
    subnet_id: str
    image_id: str
    preemptible_vm_limit: int | None = None
    public_ip_limit: int | None = None
    serving_vm_limit: int = DEFAULT_SERVING_VM_LIMIT
    training_reserve: int = DEFAULT_TRAINING_RESERVE
    filesystem_id: str = ""


@dataclass(frozen=True)
class Settings:
    mode: str = "off"
    sites: tuple[Site, ...] = ()
    models: frozenset[str] | None = None  # None: every on-demand model
    max_usd: Decimal = DEFAULT_MAX_USD

    @property
    def enabled(self):
        return self.mode != "off"

    def serves(self, model):
        """Whether Spot workers may serve ``model`` (in ``serve``) or be soaked (``shadow``)."""
        return (
            self.enabled and (self.models is None or model in self.models) and bool(gpus_for(model))
        )


def gpus_for(model):
    """Spot classes for ``model``: its approved Lambda placements that Spot serving rents."""
    try:
        allowed = placements(model)
    except ValueError:
        return ()
    return tuple(gpu for gpu in SERVING_GPUS if gpu in allowed)


def _int(value, name, *, optional=True, default=None):
    if value is None:
        if optional:
            return default
        raise ValueError(f"{name} is required")
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _text(value, name, *, prefix=None, optional=False):
    if value in (None, "") and optional:
        return ""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} is required")
    if prefix and not value.startswith(prefix):
        raise ValueError(f"{name} must start with {prefix}")
    return value.strip()


def parse_sites(raw):
    """The serving sites in launch-preference order (US regions first, then configuration order)."""
    if not raw or not raw.strip():
        return ()
    data = json.loads(raw)
    if not isinstance(data, dict) or not data:
        raise ValueError(f"{SITES_ENV} must be a non-empty object of accounts")
    sites = []
    for account, entry in data.items():
        if not isinstance(entry, dict) or not isinstance(entry.get("regions"), dict):
            raise ValueError(f"{SITES_ENV}.{account} needs profile, tenant_id and regions")
        profile = _text(entry.get("profile"), f"{account}.profile")
        tenant = _text(entry.get("tenant_id"), f"{account}.tenant_id", prefix="tenant-")
        for region, config in entry["regions"].items():
            if not isinstance(config, dict):
                raise ValueError(f"{account}/{region} must be an object")
            name = f"{account}/{region}"
            sites.append(
                Site(
                    key=name,
                    account=account,
                    profile=profile,
                    tenant_id=tenant,
                    region=region,
                    project_id=_text(
                        config.get("project_id"), f"{name}.project_id", prefix="project-"
                    ),
                    subnet_id=_text(
                        config.get("subnet_id"), f"{name}.subnet_id", prefix="vpcsubnet-"
                    ),
                    image_id=_text(
                        config.get("image_id"), f"{name}.image_id", prefix="computeimage-"
                    ),
                    preemptible_vm_limit=_int(
                        config.get("preemptible_vm_limit"), f"{name}.preemptible_vm_limit"
                    ),
                    public_ip_limit=_int(config.get("public_ip_limit"), f"{name}.public_ip_limit"),
                    serving_vm_limit=_int(
                        config.get("serving_vm_limit"),
                        f"{name}.serving_vm_limit",
                        default=DEFAULT_SERVING_VM_LIMIT,
                    ),
                    training_reserve=_int(
                        config.get("training_reserve"),
                        f"{name}.training_reserve",
                        default=DEFAULT_TRAINING_RESERVE,
                    ),
                    filesystem_id=_text(
                        config.get("filesystem_id"),
                        f"{name}.filesystem_id",
                        prefix="computefilesystem-",
                        optional=True,
                    ),
                )
            )
    keys = [site.key for site in sites]
    if len(set(keys)) != len(keys):
        raise ValueError(f"{SITES_ENV} repeats a site")
    return tuple(sorted(sites, key=lambda site: not site.region.startswith("us-")))


def parse_mode(raw, *, lambda_control):
    mode = (raw or "off").strip() or "off"
    if mode not in MODES:
        raise ValueError(f"{MODE_ENV} must be one of {', '.join(MODES)}")
    if mode != "off" and not lambda_control:
        raise ValueError(f"{MODE_ENV}={mode} needs FLASH_VM_LAMBDA_CONTROL=1")
    return mode


def parse_models(raw):
    if raw is None or not raw.strip():
        return None
    models = frozenset(part.strip() for part in raw.split(",") if part.strip())
    return models or None


def parse_max_usd(raw):
    if raw is None or not raw.strip():
        return DEFAULT_MAX_USD
    try:
        value = Decimal(raw.strip())
    except InvalidOperation:
        raise ValueError(f"{MAX_USD_ENV} must be a number") from None
    if not value.is_finite() or value <= 0:
        raise ValueError(f"{MAX_USD_ENV} must be positive")
    return value


def settings_from_env(env, *, lambda_control):
    mode = parse_mode(env.get(MODE_ENV), lambda_control=lambda_control)
    if mode == "off":
        # Sites stay known with Spot off so existing workers are still drained and deleted.
        return Settings(sites=parse_sites(env.get(SITES_ENV)) if lambda_control else ())
    sites = parse_sites(env.get(SITES_ENV))
    if not sites:
        raise ValueError(f"{MODE_ENV}={mode} needs {SITES_ENV}")
    return Settings(
        mode=mode,
        sites=sites,
        models=parse_models(env.get(MODELS_ENV)),
        max_usd=parse_max_usd(env.get(MAX_USD_ENV)),
    )
