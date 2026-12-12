"""Operator configuration for Flash Pool, read from the environment on every call.

``FLASH_POOL_MODELS`` names the base models that get a pool and their worker bounds::

    Qwen/Qwen3.5-9B-Base:min=0:max=2,Qwen/Qwen3.5-0.8B-Base:min=0:max=1

Every bound defaults to ``min=0``: no worker stays warm unless the operator asks for a floor, so an
idle pool costs nothing. ``max`` defaults to 1. Optional keys: ``sessions`` (sessions one worker
hosts, active plus paged) and ``gpu`` (the class to rent, one card per worker).
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

MODELS_ENV = "FLASH_POOL_MODELS"
PROVIDERS_ENV = "FLASH_POOL_PROVIDERS"
STATIC_WORKERS_ENV = "FLASH_POOL_STATIC_WORKERS"
DEFAULT_GPU = "H100"
DEFAULT_SESSIONS_PER_WORKER = 16
DEFAULT_MAX_WORKERS = 1
# Spot first (team rule: training runs on Spot); Lambda on-demand only when listed after it.
DEFAULT_PROVIDERS = ("nebius",)
KNOWN_PROVIDERS = frozenset({"nebius", "lambda"})


class PoolConfigError(ValueError):
    """A malformed Flash Pool setting; the plane refuses to guess."""


@dataclass(frozen=True)
class ModelPool:
    base_model: str
    min_workers: int = 0
    max_workers: int = DEFAULT_MAX_WORKERS
    sessions_per_worker: int = DEFAULT_SESSIONS_PER_WORKER
    gpu: str = DEFAULT_GPU


@dataclass(frozen=True)
class StaticWorker:
    """An operator-run worker the plane uses but never launches or terminates."""

    worker_id: str
    base_model: str
    url: str
    tls_cert: str | None = None


@dataclass(frozen=True)
class PoolSettings:
    models: dict[str, ModelPool] = field(default_factory=dict)
    providers: tuple[str, ...] = DEFAULT_PROVIDERS
    static_workers: tuple[StaticWorker, ...] = ()
    session_idle_s: float = 1800.0
    worker_idle_s: float = 900.0
    boot_timeout_s: float = 1800.0
    health_interval_s: float = 15.0
    unhealthy_after: int = 4
    balance_floor_usd: float = 1.0
    max_hold_s: float = 60.0
    retry_after_s: int = 30
    settle_interval_s: float = 60.0
    final_settle_grace_s: float = 300.0
    worker_image: str = ""
    worker_command: str = "python -m flash.pool.worker"
    worker_port: int = 8443
    worker_scheme: str = "https"
    worker_disk_gb: int = 300

    @property
    def enabled(self) -> bool:
        return bool(self.models)


def _positive_int(raw: str, name: str, *, minimum: int = 0) -> int:
    try:
        value = int(raw)
    except ValueError:
        raise PoolConfigError(f"{name} must be an integer, got {raw!r}") from None
    if value < minimum:
        raise PoolConfigError(f"{name} must be >= {minimum}, got {value}")
    return value


def parse_models(raw: str) -> dict[str, ModelPool]:
    """Parse ``FLASH_POOL_MODELS``; an empty value disables Flash Pool."""
    models: dict[str, ModelPool] = {}
    for entry in (part.strip() for part in raw.split(",")):
        if not entry:
            continue
        name, *options = (piece.strip() for piece in entry.split(":"))
        if not name or "/" not in name:
            raise PoolConfigError(f"{MODELS_ENV} entry {entry!r} must start with an org/model id")
        values: dict[str, str] = {}
        for option in options:
            key, sep, value = option.partition("=")
            if not sep or key not in {"min", "max", "sessions", "gpu"}:
                raise PoolConfigError(f"{MODELS_ENV}: unknown option {option!r} for {name}")
            values[key] = value.strip()
        low = _positive_int(values.get("min", "0"), f"{name} min")
        high = _positive_int(values.get("max", str(max(low, DEFAULT_MAX_WORKERS))), f"{name} max")
        if high < low:
            raise PoolConfigError(f"{MODELS_ENV}: {name} max ({high}) is below min ({low})")
        sessions = _positive_int(
            values.get("sessions", str(DEFAULT_SESSIONS_PER_WORKER)), f"{name} sessions", minimum=1
        )
        if name in models:
            raise PoolConfigError(f"{MODELS_ENV} lists {name} twice")
        models[name] = ModelPool(name, low, high, sessions, values.get("gpu") or DEFAULT_GPU)
    return models


def parse_static_workers(raw: str) -> tuple[StaticWorker, ...]:
    """``[{"worker_id", "base_model", "url", "tls_cert"?}]`` -- operator-run workers."""
    if not raw.strip():
        return ()
    try:
        rows = json.loads(raw)
    except ValueError:
        raise PoolConfigError(f"{STATIC_WORKERS_ENV} must be a JSON list") from None
    if not isinstance(rows, list):
        raise PoolConfigError(f"{STATIC_WORKERS_ENV} must be a JSON list")
    out = []
    for row in rows:
        if not isinstance(row, dict) or not all(
            isinstance(row.get(key), str) and row[key].strip()
            for key in ("worker_id", "base_model", "url")
        ):
            raise PoolConfigError(f"{STATIC_WORKERS_ENV} rows need worker_id, base_model and url")
        cert = row.get("tls_cert")
        out.append(
            StaticWorker(
                row["worker_id"].strip(),
                row["base_model"].strip(),
                row["url"].strip().rstrip("/"),
                cert if isinstance(cert, str) and cert.strip() else None,
            )
        )
    return tuple(out)


def _float_env(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        raise PoolConfigError(f"{name} must be a number, got {raw!r}") from None
    if not math.isfinite(value) or value < 0:
        raise PoolConfigError(f"{name} must be a finite non-negative number")
    return value


def parse_providers(raw: str) -> tuple[str, ...]:
    names = tuple(dict.fromkeys(p.strip().lower() for p in raw.split(",") if p.strip()))
    unknown = sorted(set(names) - KNOWN_PROVIDERS)
    if unknown:
        raise PoolConfigError(f"{PROVIDERS_ENV}: unknown provider(s) {', '.join(unknown)}")
    return names or DEFAULT_PROVIDERS


def settings() -> PoolSettings:
    env = os.environ
    defaults = PoolSettings()
    scheme = env.get("FLASH_POOL_WORKER_SCHEME", "").strip().lower() or defaults.worker_scheme
    if scheme not in ("http", "https"):
        raise PoolConfigError("FLASH_POOL_WORKER_SCHEME must be http or https")
    return PoolSettings(
        models=parse_models(env.get(MODELS_ENV, "")),
        providers=parse_providers(env.get(PROVIDERS_ENV, "")),
        static_workers=parse_static_workers(env.get(STATIC_WORKERS_ENV, "")),
        session_idle_s=_float_env("FLASH_POOL_SESSION_IDLE_SECONDS", defaults.session_idle_s),
        worker_idle_s=_float_env("FLASH_POOL_WORKER_IDLE_SECONDS", defaults.worker_idle_s),
        boot_timeout_s=_float_env("FLASH_POOL_BOOT_TIMEOUT_SECONDS", defaults.boot_timeout_s),
        health_interval_s=_float_env(
            "FLASH_POOL_HEALTH_INTERVAL_SECONDS", defaults.health_interval_s
        ),
        balance_floor_usd=_float_env("FLASH_POOL_BALANCE_FLOOR_USD", defaults.balance_floor_usd),
        max_hold_s=_float_env("FLASH_POOL_MAX_HOLD_SECONDS", defaults.max_hold_s),
        settle_interval_s=_float_env(
            "FLASH_POOL_SETTLE_INTERVAL_SECONDS", defaults.settle_interval_s
        ),
        final_settle_grace_s=_float_env(
            "FLASH_POOL_FINAL_SETTLE_GRACE_SECONDS", defaults.final_settle_grace_s
        ),
        worker_image=env.get("FLASH_POOL_WORKER_IMAGE", "").strip(),
        worker_command=env.get("FLASH_POOL_WORKER_COMMAND", "").strip() or defaults.worker_command,
        worker_scheme=scheme,
        worker_port=_positive_int(
            env.get("FLASH_POOL_WORKER_PORT", "").strip() or str(defaults.worker_port),
            "FLASH_POOL_WORKER_PORT",
            minimum=1,
        ),
    )
