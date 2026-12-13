"""Keep a fixed request reserve across the main pool, with delayed scale-down."""

from __future__ import annotations

import json
import logging
import math
import time
from urllib.request import urlopen

from flash.serving.deepinfer.contract.config import (
    MAIN_MAX_CONTAINERS,
    MAIN_MIN_CONTAINERS,
    MAIN_ROLLOUT_MAX_CONTAINERS,
    POOL_SAMPLE_MAX_AGE,
    POOL_SAMPLE_SECONDS,
    POOL_SPARE_STREAMS,
    POOL_STREAM_CAPACITY,
    PORT,
    SCALEDOWN_SECONDS,
)

logger = logging.getLogger(__name__)


def required_containers(active: int, maximum: int = MAIN_MAX_CONTAINERS) -> int:
    """Idle at zero; add capacity at 1, 36, 136, and 236 active requests."""
    if active == 0:
        return MAIN_MIN_CONTAINERS
    return min(
        maximum, max(MAIN_MIN_CONTAINERS, (active + POOL_SPARE_STREAMS) // POOL_STREAM_CAPACITY + 1)
    )


def pool_load(container_ids, samples, now):
    """Return known demand and whether every ready replica has a fresh report."""
    active = 0
    complete = bool(container_ids)
    for container_id in container_ids:
        sample = samples.get(container_id)
        if not isinstance(sample, dict):
            complete = False
            continue
        timestamp, count = sample.get("at"), sample.get("active")
        if (
            not isinstance(timestamp, (int, float))
            or not math.isfinite(timestamp)
            or not 0 <= now - timestamp <= POOL_SAMPLE_MAX_AGE
            or type(count) is not int
            or count < 0
        ):
            complete = False
            continue
        active += count
    return active, complete


def warm_replicas(container_ids, samples, now):
    """Replicas that became ready within the last scale-down window.

    A cold start takes 15-21 minutes, longer than the client that triggered it waits, so a
    replica usually becomes ready with no request in flight. Modal measures idleness from the
    last input the pool received -- the request that started it, now long gone -- so nothing
    protected the new replica: one was drained 48 s after it became ready, and every retry hit a
    cold pool again. Holding these replicas on the floor keeps a warm start usable for a retry.
    """
    warm = 0
    for container_id in container_ids:
        sample = samples.get(container_id)
        ready_at = sample.get("ready_at") if isinstance(sample, dict) else None
        if (
            isinstance(ready_at, (int, float))
            and not isinstance(ready_at, bool)
            and math.isfinite(ready_at)
            and 0 <= now - ready_at < SCALEDOWN_SECONDS
        ):
            warm += 1
    return warm


def next_floor(current, active, complete, state, now, maximum, warm=0):
    """Missing telemetry can increase capacity, but can never reduce it.

    ``warm`` newly ready replicas hold the floor for one scale-down window from readiness; that
    window also counts as their quiet period, so an unused warm start costs ~10 minutes, not 20.
    """
    demand = required_containers(active, maximum)
    warm = min(warm, maximum)
    desired = max(demand, warm)
    below_since = state.get("below_since")
    if desired > current:
        return desired, (now if complete and demand < desired else None)
    if not complete or demand >= current:
        return current, None
    if (
        not isinstance(below_since, (int, float))
        or not 0 <= now - below_since <= SCALEDOWN_SECONDS * 2
    ):
        below_since = now
    if now - below_since >= SCALEDOWN_SECONDS and warm < current:
        return desired, None
    return current, below_since


def rollout_ready(container_ids, samples, deployment_id, now):
    """Every routable replica must report this rollout after completing warmup."""
    _, complete = pool_load(container_ids, samples, now)
    return (
        bool(deployment_id)
        and bool(container_ids)
        and complete
        and all(samples[key].get("deployment_id") == deployment_id for key in container_ids)
    )


def update_pool_capacity(server, store, *, now=None, deployment_id=""):
    """Adjust demand and restore the normal maximum after a warm handoff."""
    settings = server.autoscaler.settings()
    current = settings.min_containers or 0
    maximum = min(settings.max_containers or 0, MAIN_MAX_CONTAINERS)
    if maximum == 0:
        return None  # Respect an operator disabling the pool.
    container_ids = {item.container_id for item in server._experimental_list_containers()}
    samples = dict(store.items())
    now = time.time() if now is None else now
    active, complete = pool_load(container_ids, samples, now)
    if (
        settings.max_containers == MAIN_ROLLOUT_MAX_CONTAINERS
        and samples.get("rollout", {}).get("deployment_id") == deployment_id
        and rollout_ready(container_ids, samples, deployment_id, now)
    ):
        # The scheduled controller owns cleanup even if the deploying client exits.
        server.autoscaler.update(max_containers=MAIN_MAX_CONTAINERS)
    state = samples.get("controller", {})
    # A controller interruption or floor change breaks the continuous quiet period.
    if not 0 <= now - state.get("at", 0) <= POOL_SAMPLE_MAX_AGE or state.get("floor") != current:
        state = {}
    warm = warm_replicas(container_ids, samples, now)
    floor, below_since = next_floor(current, active, complete, state, now, maximum, warm)
    if floor != current:
        server.autoscaler.update(min_containers=floor)
        logger.warning(
            "DeepSeek pool floor %s -> %s (active=%s, complete=%s)",
            current,
            floor,
            active,
            complete,
        )
    store.put("controller", {"at": now, "floor": floor, "below_since": below_since})
    # Finished containers are not demand. Remove their old reports without touching live ones.
    for key, value in samples.items():
        if (
            key not in {"controller", "rollout"}
            and key not in container_ids
            and now - value.get("at", now) > POOL_SAMPLE_MAX_AGE
        ):
            store.pop(key, None)
    return {"active": active, "complete": complete, "floor": floor}


def report_load(process, store, container_id):
    """Publish counts off the inference event loop; a failed report expires safely.

    ``ready_at`` is when this replica first answered healthy, so the floor controller can hold a
    fresh warm start (see ``warm_replicas``).
    """
    ready_at = None
    while process.poll() is None:
        try:
            with urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as response:
                health = json.load(response)
            if health["status"] == "ok":
                now = time.time()
                ready_at = now if ready_at is None else ready_at
                store.put(
                    container_id,
                    {
                        "at": now,
                        "active": health["active_http_requests"],
                        "deployment_id": health.get("deployment_id", ""),
                        "ready_at": ready_at,
                    },
                )
        except Exception:
            logger.debug("DeepSeek load heartbeat unavailable", exc_info=True)
        time.sleep(POOL_SAMPLE_SECONDS)
