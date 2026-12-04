"""Custom sessions charge measured session time against their frozen wall-time cap."""

import json
import math
from pathlib import Path

# Session time already used by earlier attempts of this run (Spot replacements), set by the
# control plane when it launches an attempt; custom.max_wall_seconds covers the whole run.
PRIOR_SESSION_SECONDS_ENV = "FLASH_CUSTOM_SESSION_SECONDS_PRIOR"


def estimate(spec, *, allocation=None):
    from flash.cost.types import CostEstimate
    from flash.providers.core.allocator import allocate
    from flash.providers.core.base import get_gpu_info

    rented = allocation or allocate(
        spec.model,
        spec.algorithm,
        train=spec.train,
        provider=spec.gpu.provider,
        providers=spec.gpu.providers,
        gpu_type=spec.gpu.type,
        gpu_type_fallbacks=spec.gpu.type_fallbacks,
        max_gpu_count=spec.gpu_count_ceiling,
        model_revision=spec.model_revision,
        disk_gb=spec.gpu.disk_gb,
        max_wall_seconds=spec.custom["max_wall_seconds"],
    )
    from flash.cost.expected import expected_custom_session_seconds, expected_hourly_usd

    seconds = spec.custom["max_wall_seconds"]
    total_usd = seconds * rented.hourly_usd * rented.gpu_count / 3600
    # a display-only typical session beside the cap, clamped to it; billing stays measured session.
    expected_seconds = min(
        float(seconds),
        expected_custom_session_seconds(spec.model, spec.train.max_steps, spec.model_revision),
    )
    expected_hourly = expected_hourly_usd(
        rented.gpu, rented.provider, rented.hourly_usd, allocated=allocation is not None
    )
    expected_usd = min(total_usd, expected_seconds * expected_hourly * rented.gpu_count / 3600)
    return CostEstimate(
        model_id=spec.model,
        method="custom",
        steps=spec.train.max_steps,
        gpu=rented.gpu,
        gpu_count=rented.gpu_count,
        provider=rented.provider,
        gpu_vram_gb=get_gpu_info(rented.gpu).vram_gb,
        required_vram_gb=rented.min_vram_gb,
        gpu_hourly_usd=rented.hourly_usd,
        setup_seconds=0,
        seconds_per_step=seconds / spec.train.max_steps,
        train_seconds=seconds,
        wall_clock_seconds=seconds,
        wall_capped=True,
        total_usd=total_usd,
        expected_usd=expected_usd,
        expected_train_seconds=expected_seconds,
        notes=(
            "Upper bound for a dedicated custom session, including time waiting for the local script.",
        ),
    )


def session_charge(status, spec):
    from flash.runner.lifecycle.state import artifacts_dir

    seconds = 0.0
    try:
        metrics = json.loads((Path(artifacts_dir(spec)) / "metrics.json").read_text())
        seconds = metrics["session_seconds"]
    except (OSError, ValueError, KeyError):
        heartbeat = status.last_heartbeat or {}
        started = heartbeat.get("session_started_at")
        if isinstance(started, (int, float)) and not isinstance(started, bool):
            ended = getattr(status, "finished_at", None) or status.updated_at
            seconds = max(0.0, ended - started)
    if (
        isinstance(seconds, bool)
        or not isinstance(seconds, (int, float))
        or not math.isfinite(seconds)
    ):
        raise ValueError("invalid custom session time")
    # Earlier attempts' session time (a Spot run continued on replacement VMs).
    prior = (status.last_heartbeat or {}).get("session_seconds_prior", 0)
    if not isinstance(prior, bool) and isinstance(prior, (int, float)) and math.isfinite(prior):
        seconds = max(0.0, seconds) + max(0.0, prior)
    quote = status.estimated_cost_usd
    if (
        isinstance(quote, bool)
        or not isinstance(quote, (int, float))
        or not math.isfinite(quote)
        or quote < 0
    ):
        raise ValueError("custom run has no valid accepted session cap")
    from flash.runner.accounting.spot_usage import rate_factor

    share = min(1.0, max(0.0, seconds) / spec.custom["max_wall_seconds"])
    return quote * share * rate_factor(status)


def prior_session_seconds(status):
    """Session seconds of a run's earlier attempts, from its latest worker heartbeat.

    The latest heartbeat belongs to the previous attempt when a replacement is launched, so its
    own session_seconds is added to what earlier attempts already carried forward.
    """
    heartbeat = (status.last_heartbeat or {}) if status is not None else {}
    total = 0.0
    for key in ("session_seconds_prior", "session_seconds"):
        value = heartbeat.get(key, 0)
        if not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value):
            total += max(0.0, value)
    return total
