"""Reserved Lambda H100s for ``Qwen/Qwen3.5-9B-Base``, owned by the serving host.

Six H100 workers (``SLOTS``), one engine each, serve 9B Base. They are plain on-demand Lambda
VMs that nothing here ever terminates: they bill until an operator terminates them
(docs/reserved-h100-serving.md). Before 2026-12-05 this ran on Modal (``reserved_h100_acquire``,
``reserved_h100_watchdog``, one CPU proxy class per slot, a workers secret); the serving host now
does all of it in one process, with its state in the host's SQLite file.

``FLASH_VM_RESERVED_H100`` (main only, with ``FLASH_VM_LAMBDA_CONTROL=1``) is the switch:

- ``off`` (default): nothing is acquired or routed; 9B Base uses its on-demand Lambda pool and
  Modal fallback like every other model.
- ``acquire``: every cycle (``PERIOD_SECONDS``) reconcile each slot with its Lambda instance
  (named ``instance_name(slot)``), launch at most one worker for the lowest empty slot when Lambda
  offers single-H100 US capacity, qualify booted workers (identity: model, revision, H100, then a
  one-token canary) and probe qualified ones (watchdog). Nothing is routed.
- ``serve``: as ``acquire``, and every qualified slot is a pinned replica of the 9B Base
  ``LambdaPool``. While at least one is configured, 9B Base is served only by them: no on-demand
  Lambda workers and no Modal fallback (``LambdaPool.exclusive``).

Watchdog (unchanged from Modal): a probe is ``/health`` plus a canary admitted through the
worker's canary lane. Two failed probes quarantine a slot (routing avoids it, failing open within
the slots if all are quarantined); after ``RESTART_AFTER_UNHEALTHY_SECONDS`` it is rebooted
through the Lambda API, at most one per cycle, only if another slot passed, with a cooldown.

Routing: a checkpoint goes to the first slot of its rendezvous order whose in-flight count is
under ``max(LOAD_FLOOR, ceil((1 + LOAD_EPSILON) * (in_flight + 1) / slots))`` (consistent hashing
with bounded loads), so each engine keeps a small set of adapters loaded; base-model requests are
placed the same way by their prompt prefix (``prefix_key``), so shared prefixes hit one engine's
prefix cache, or go to the least-loaded slot with prefix routing off. Registration preloads a checkpoint on its ``HOME_SLOTS`` first slots.
"""

import asyncio
import hashlib
import itertools
import json
import logging
import math
import os
import time
import uuid
from collections import Counter
from dataclasses import asdict, dataclass

logger = logging.getLogger(__name__)

MODEL = "Qwen/Qwen3.5-9B-Base"
SLOT_COUNT = 6  # 2026-12-07: back on with 6 x 9B Base (off 2026-12-02..07; 5 before)
SLOTS = tuple(range(1, SLOT_COUNT + 1))
GPU = "H100"
MODES = ("off", "acquire", "serve")
MODE_ENV = "FLASH_VM_RESERVED_H100"
# Fresh name: the Modal-era instances (flash-h100-reservation-20261127-<n>) were all terminated
# on 2026-12-02 and must never be adopted. Never ends in ``-a<digits>`` (training sweep pattern).
CAMPAIGN = "flash-h100-reservation-20261207"
PURPOSE = "flash-9b-base-serving"
LEDGER_TABLE = "reserved_h100"
REJECTED_KEY = "rejected_placements"

PERIOD_SECONDS = 120
AMBIGUOUS_LAUNCH_SECONDS = 30 * 60  # an unanswered launch is never resubmitted before this
REJECTION_COOLDOWN_SECONDS = 10 * 60
BOOT_ALERT_SECONDS = 90 * 60
HEALTH_TIMEOUT_SECONDS = 15
CANARY_TIMEOUT_SECONDS = 90
BUSY_HUNG_AFTER_SECONDS = 20 * 60
QUARANTINE_AFTER_FAILURES = 2
RESTART_AFTER_UNHEALTHY_SECONDS = 10 * 60
RESTART_COOLDOWN_SECONDS = 30 * 60  # booting the VM and reloading the model takes minutes
REGISTER_TIMEOUT_SECONDS = 10 * 60
HOME_SLOTS = 3
LOAD_EPSILON = 0.1
LOAD_FLOOR = 4
# engine_stats: vLLM KV-cache use, prefix-cache hits and preemptions (logged only).
LOAD_FIELDS = ("running", "waiting", "in_flight", "capacity", "engine_unfinished", "engine_stats")
OK, BUSY, FAILED = "ok", "busy", "failed"


def parse_mode(raw, *, environment, lambda_control):
    mode = (raw or "off").strip() or "off"
    if mode not in MODES:
        raise ValueError(f"{MODE_ENV} must be one of {', '.join(MODES)}")
    if mode != "off" and (environment != "main" or not lambda_control):
        raise ValueError(f"{MODE_ENV}={mode} needs main with FLASH_VM_LAMBDA_CONTROL=1")
    return mode


def slot_key(slot):
    return f"slot-{slot}"


def owner(slot):
    return f"reserved-h100-{slot}"


def instance_name(slot):
    if slot not in SLOTS:
        raise ValueError(f"Reserved slot {slot} is not declared")
    return f"{CAMPAIGN}-{slot}"


def tags():
    return [
        {"key": "reservation-campaign", "value": CAMPAIGN},
        {"key": "purpose", "value": PURPOSE},
    ]


def identity_ok(health, revision):
    return (
        health.get("ok") is True
        and health.get("base_model") == MODEL
        and health.get("deployment_sha") == revision
        and health.get("configured_gpu") == GPU
    )


# ---- watchdog state (pure) -------------------------------------------------------------------
@dataclass
class SlotState:
    healthy: bool = True
    failures: int = 0
    unhealthy_since: float | None = None
    restarted_at: float | None = None
    last_error: str = ""
    checked_at: float | None = None
    busy_since: float | None = None  # first consecutive busy probe

    @classmethod
    def load(cls, raw):
        if not isinstance(raw, dict):
            return cls()
        return cls(**{k: v for k, v in raw.items() if k in cls.__dataclass_fields__})

    def dump(self):
        return asdict(self)


def advance(state, ok, now, error="", *, busy=False):
    """Return (new_state, restart) after one probe. Pure: no I/O."""
    state = SlotState(**state.dump())
    state.checked_at = now
    if ok:
        return SlotState(restarted_at=state.restarted_at, checked_at=now), False
    if busy:
        if state.busy_since is None:
            state.busy_since = now
        if now - state.busy_since < BUSY_HUNG_AFTER_SECONDS:
            state.last_error = f"busy: {error}"[:200]
            return state, False
        error = f"no canary completed for {now - state.busy_since:.0f}s: {error}"
    else:
        state.busy_since = None
    state.failures += 1
    state.last_error = error[:200]
    if state.unhealthy_since is None:
        state.unhealthy_since = now
    if state.failures >= QUARANTINE_AFTER_FAILURES:
        state.healthy = False
    restart = (
        not state.healthy
        and now - state.unhealthy_since >= RESTART_AFTER_UNHEALTHY_SECONDS
        and (state.restarted_at is None or now - state.restarted_at >= RESTART_COOLDOWN_SECONDS)
    )
    if restart:
        state.restarted_at = now
    return state, restart


def canary_request():
    """One-token base-model generation, admitted through the worker's canary lane."""
    generation_id = f"reserved-watchdog-{uuid.uuid4().hex}"
    return {
        "payload": {
            "model_id": MODEL,
            "generation_id": generation_id,
            "prompt": "1",
            "max_tokens": 1,
            "temperature": 0.0,
        },
        "record": {
            "model_id": MODEL,
            "repo_id": MODEL,
            "base_model": MODEL,
            "serve_base_model": True,
            "thinking": False,
            "status": "ready",
        },
        "expected_checkpoint": None,
        "generation_id": generation_id,
        "canary": True,
    }


async def probe_status(transport, observed=None):
    """(OK | BUSY | FAILED, error). ``observed`` receives the worker's reported load."""
    try:
        async with asyncio.timeout(HEALTH_TIMEOUT_SECONDS):
            health = await transport.call("/health")
        if observed is not None and isinstance(health, dict):
            observed.update({k: health[k] for k in LOAD_FIELDS if k in health})
        if health.get("ok") is not True or health.get("engine_dead"):
            return FAILED, "health not ok"
        if health.get("base_model") != MODEL:
            return FAILED, f"serves {health.get('base_model')!r}, slot serves {MODEL}"
    except TimeoutError:
        return FAILED, "health timeout"
    except Exception as exc:  # any failure counts against liveness
        return FAILED, f"{type(exc).__name__}: {exc}"[:200]
    try:
        async with asyncio.timeout(CANARY_TIMEOUT_SECONDS):
            await transport.call("/generate", canary_request())
        return OK, ""
    except TimeoutError:
        return (FAILED if health.get("canary_lane") is True else BUSY), "canary timeout"
    except Exception as exc:
        return FAILED, f"{type(exc).__name__}: {exc}"[:200]


# ---- routing (pure) --------------------------------------------------------------------------
def affinity_key(record):
    """A checkpoint adapter's key; None for base-model serving (no adapter)."""
    if record is None or getattr(record, "serve_base_model", False):
        return None
    org_id, model_id = getattr(record, "org_id", None), getattr(record, "model_id", None)
    return f"{org_id}/{model_id}" if org_id and model_id else None


# Prefix-affinity routing for requests without an adapter. They used to go to the least-loaded
# slot, scattering each prompt prefix over every GPU, so each one re-prefilled it (2026-12-07: 86% of
# 9B Base requests had no adapter, ~2.8k prompt tokens each, prefill-bound engines, 36-40%
# prefix-cache hits). Keying them by the start of their prompt sends a shared prefix to the same
# slot under the same bounded-load rule adapters use. FLASH_RESERVED_PREFIX_ROUTING=0 turns it off.
PREFIX_KEY_CHARS = 2048
PREFIX_ROUTING_ENV = "FLASH_RESERVED_PREFIX_ROUTING"


def prefix_key(payload):
    """A routing key for a request's prompt prefix, or None (prefix routing off or no prompt).

    Includes the cache namespace: vLLM salts the prefix cache per namespace, so the same text from
    two namespaces never shares cache blocks.
    """
    if os.environ.get(PREFIX_ROUTING_ENV, "1") == "0" or not isinstance(payload, dict):
        return None
    text = payload.get("prompt")
    if not isinstance(text, str) or not text:
        messages = payload.get("messages")
        if not messages:
            return None
        tools = (payload.get("chat_template_kwargs") or {}).get("tools")
        text = json.dumps([tools, messages], sort_keys=True, default=str)
    head = text[:PREFIX_KEY_CHARS]
    namespace, model = payload.get("_cache_namespace"), payload.get("model_id")
    digest = hashlib.sha256(f"{namespace}\0{model}\0{head}".encode()).hexdigest()
    return "prefix:" + digest


def affinity_order(key, slots):
    """``slots`` in rendezvous-hash order for ``key``: stable, and removing a slot only moves
    the keys that ranked it first."""
    return sorted(
        slots, key=lambda slot: hashlib.sha256(f"{key}\0{slot}".encode()).digest(), reverse=True
    )


def load_bound(load, usable, *, epsilon=LOAD_EPSILON, floor=LOAD_FLOOR):
    total = sum(load[s] for s in usable) + 1  # counting the request being placed
    return max(floor, math.ceil((1 + epsilon) * total / len(usable)), 1)


def bounded_slot(order, load):
    """The first slot of ``order`` under the load bound (one always is)."""
    if not order:
        raise ValueError("bounded_slot needs at least one slot")
    bound = load_bound(load, order)
    return next((s for s in order if load[s] < bound), order[0])


def least_loaded(slots, load, turn=0):
    slots = list(slots)
    offset = turn % len(slots)
    return min(slots[offset:] + slots[:offset], key=lambda s: load[s])


class Router:
    """Slot choice among the pool's routable reserved replicas (load = in-flight, global here:
    the serving host is a single process)."""

    def __init__(self):
        self._turn = itertools.count()
        self.picks, self.spills = Counter(), Counter()

    def pick(self, replicas, capacity, avoid=None, key=None):
        """The replica for one request, or None when every candidate is full (wait)."""
        candidates = [r for r in replicas if r.owner != avoid]
        healthy = [r for r in candidates if not r.quarantined] or candidates  # fail open
        load = Counter({r.reserved_slot: r.in_flight for r in healthy})
        by_slot = {r.reserved_slot: r for r in healthy if r.in_flight < capacity}
        if not by_slot:
            return None
        if key is None:
            slot, spilled = least_loaded(sorted(by_slot), load, next(self._turn)), False
        else:
            order = [s for s in affinity_order(key, sorted(load)) if s in by_slot]
            slot = bounded_slot(order, load)
            spilled = slot != affinity_order(key, sorted(load))[0]
        self.picks[slot] += 1
        self.spills[slot] += spilled
        return by_slot[slot]

    @staticmethod
    def home(replicas, key):
        """Replicas that should preload ``key``'s adapter: its first HOME_SLOTS healthy slots."""
        healthy = [r for r in replicas if not r.quarantined] or list(replicas)
        if key is None:
            return healthy
        by_slot = {r.reserved_slot: r for r in healthy}
        return [by_slot[s] for s in affinity_order(key, sorted(by_slot))[:HOME_SLOTS]]


# ---- acquisition and watchdog cycle ----------------------------------------------------------
async def _qualify(slot, record, transport_factory, now):
    """Whether the booted worker passes identity and canary; updates ``record``."""
    try:
        transport = transport_factory(record["ip"], record["tls"])
        try:
            async with asyncio.timeout(20):
                health = await transport.call("/health")
            if identity_ok(health, record["revision"]):
                status, error = await probe_status(transport)
            else:
                status, error = FAILED, "identity not ready"
        finally:
            await transport.aclose()
    except Exception as exc:  # booting workers refuse connections
        status, error = FAILED, type(exc).__name__
    if status == OK:
        record.update(state="serving", last_error="", health=SlotState(checked_at=now).dump())
        logger.info("reserved H100 slot %s qualified (%s)", slot, record["instance_id"])
        return
    record.update(state="qualifying", last_error=error)
    if now - record["submitted_at"] > BOOT_ALERT_SECONDS:
        logger.warning("reserved H100 alert: slot %s not qualified: %s", slot, error)


async def _launch(store, api, slot, revision, credentials, now):
    from flash.serving.lambda_cloud.api import LambdaAPIError
    from flash.serving.lambda_cloud.bootstrap import identity, user_data
    from flash.serving.lambda_cloud.config import SSH_KEY_NAME, NoCapacityError, select_region
    from flash.serving.lambda_cloud.resources import cache_filesystem, firewall

    rejected = {k: t for k, t in (await store.get(REJECTED_KEY) or {}).items() if t > now}
    try:
        kind, region = select_region(
            await api.call("GET", "instance-types"),
            MODEL,
            excluded={tuple(k.split("/")) for k in rejected},
        )
    except NoCapacityError:
        return "no H100 capacity; retrying next cycle"
    if GPU.lower() not in kind.lower():
        return f"{kind} is not an H100; retrying next cycle"
    tls = await asyncio.to_thread(identity)
    # The private key goes only into cloud-init; routing needs the pin and token.
    record = {
        "state": "submitted",
        "model": MODEL,
        "submitted_at": now,
        "instance_id": None,
        "revision": revision,
        "tls": {"cert": tls["cert"], "token": tls["token"]},
    }
    body = {
        "region_name": region,
        "instance_type_name": kind,
        "ssh_key_names": [SSH_KEY_NAME],
        "firewall_rulesets": [{"id": await firewall(api, "main", region)}],
        "file_system_mounts": [
            {
                "file_system_id": await cache_filesystem(api, "main", region),
                "mount_point": "/data/hosting-cache",
            }
        ],
        "name": instance_name(slot),
        "image": {"family": "gpu-base-24-04"},
        "user_data": user_data(MODEL, revision, credentials, tls, canary_lane=True),
        "tags": tags(),
    }
    await store.put(slot_key(slot), record)  # durable before the launch request
    try:
        ids = (await api.call("POST", "instance-operations/launch", body))["instance_ids"]
    except Exception as exc:
        if isinstance(exc, LambdaAPIError) and 400 <= exc.status < 500 and exc.status != 408:
            # Explicit rejection: nothing was created; try other placements first.
            await store.delete(slot_key(slot))
            rejected[f"{kind}/{region}"] = now + REJECTION_COOLDOWN_SECONDS
            await store.put(REJECTED_KEY, rejected)
            return f"{kind} {region} rejected ({exc.code})"
        record["last_error"] = type(exc).__name__
        await store.put(slot_key(slot), record)
        return "launch outcome unknown; reconciling by name"
    record.update(instance_id=ids[0], state="booting")
    await store.put(slot_key(slot), record)
    return f"launched slot {slot}: {kind} {region}"


def _reconcile(records, instances, now):
    """Match records to instances by name. Returns (report, gone slots, slots to qualify)."""
    live = {}
    for x in instances:
        if x["status"] not in {"terminated", "terminating"}:
            live.setdefault(x["name"], []).append(x)
    report, gone, qualifying = {}, set(), []
    for slot, record in records.items():
        matches = live.get(instance_name(slot), [])
        inst = matches[0] if len(matches) == 1 else None
        if len(matches) > 1 or (record is None and inst):
            report[slot] = "unrecorded or duplicate instance with this name; review"
        elif record is None:
            report[slot] = "empty"
        elif inst is None or record["instance_id"] not in {None, inst["id"]}:
            if record["instance_id"] is None and now - record["submitted_at"] < (
                AMBIGUOUS_LAUNCH_SECONDS
            ):
                report[slot] = "launch outcome pending"
            else:
                gone.add(slot)
                report[slot] = "instance gone; will reacquire"
        else:
            record.update(instance_id=inst["id"], ip=inst.get("ip"), status=inst["status"])
            if record.get("state") == "serving":
                continue  # probed by the watchdog
            if inst["status"] == "active" and inst.get("ip"):
                qualifying.append(slot)
            else:
                record["state"] = "booting"
    return report, gone, qualifying


async def _watch(records, api, transport_factory, now):
    """Probe every serving slot; quarantine and reboot persistent failures. Returns loads."""
    serving = [s for s, r in records.items() if r is not None and r.get("state") == "serving"]
    loads = {s: {} for s in serving}

    async def check(slot):
        record = records[slot]
        try:
            transport = transport_factory(record["ip"], record["tls"])
        except Exception as exc:  # a malformed record must not abort the cycle
            return FAILED, f"transport: {type(exc).__name__}"[:200]
        try:
            return await probe_status(transport, loads[slot])
        finally:
            await transport.aclose()

    results = dict(zip(serving, await asyncio.gather(*(check(s) for s in serving)), strict=True))
    # Reboot only a worker whose failure is its own: another passed this cycle, one per cycle.
    any_passed = any(status == OK for status, _ in results.values())
    rebooted = False
    for slot, (status, error) in results.items():
        record = records[slot]
        previous = SlotState.load(record.get("health"))
        state, restart = advance(previous, status == OK, now, error, busy=status == BUSY)
        if restart and (rebooted or (not any_passed and len(results) > 1)):
            restart = False
            state.restarted_at = previous.restarted_at  # still due next cycle
            state.last_error = f"reboot deferred: {state.last_error}"[:200]
        if restart:
            rebooted = True
            try:
                await api.call(
                    "POST", "instance-operations/restart", {"instance_ids": [record["instance_id"]]}
                )
                state.last_error = f"rebooted after: {state.last_error}"[:200]
            except Exception as exc:  # retried after the cooldown
                state.last_error = f"reboot failed: {type(exc).__name__}"[:200]
        record["health"] = state.dump()
        logger.info(
            "reserved H100 slot %s: %s healthy=%s restart=%s error=%r load=%s",
            slot,
            status,
            state.healthy,
            restart,
            state.last_error,
            loads[slot],
        )
    return loads


async def run_once(store, api, *, revision, credentials, transport_factory, clock=time.time):
    """One acquire + watchdog cycle. Returns (report, serving records by slot, loads)."""
    now = clock()
    records = {s: await store.get(slot_key(s)) for s in SLOTS}
    report, gone, qualifying = _reconcile(records, await api.call("GET", "instances"), now)
    await asyncio.gather(*(_qualify(s, records[s], transport_factory, now) for s in qualifying))
    loads = await _watch(records, api, transport_factory, now)
    for slot, record in records.items():
        if slot in gone:
            await store.delete(slot_key(slot))
            records[slot] = None
        elif record is not None and slot not in report:
            await store.put(slot_key(slot), record)
            report[slot] = record["state"]
    empty = [s for s in SLOTS if report.get(s) == "empty"]
    if empty:
        report["launch"] = await _launch(store, api, empty[0], revision, credentials, now)
    serving = {s: r for s, r in records.items() if r is not None and r.get("state") == "serving"}
    report["serving"] = sorted(serving)
    return report, serving, loads


class ReservedFleet:
    """The host's reserved-H100 loop: acquire, watchdog and (``serve``) pool membership."""

    def __init__(self, host, mode, store, *, transport_factory=None):
        if mode not in {"acquire", "serve"}:
            raise ValueError("ReservedFleet needs mode acquire or serve")
        if transport_factory is None:
            from flash.serving.lambda_cloud.transport import WorkerTransport

            transport_factory = WorkerTransport
        self.host, self.mode, self.store = host, mode, store
        self.transport_factory = transport_factory
        self.report, self.loads = {}, {}

    async def restore(self):
        """Route the stored serving slots at once after a host restart (every deploy), so 9B Base
        never falls back to the on-demand pool while the first cycle probes."""
        if self.mode != "serve":
            return
        records = {s: await self.store.get(slot_key(s)) for s in SLOTS}
        serving = {s: r for s, r in records.items() if r and r.get("state") == "serving"}
        await self.host.pools[MODEL].sync_reserved(serving, self.transport_factory)

    async def run(self):
        try:
            await self.restore()
        except Exception:
            logger.exception("reserved H100 restore failed")
        while True:
            try:
                await self.cycle()
            except Exception:
                logger.exception("reserved H100 cycle failed")
            await asyncio.sleep(PERIOD_SECONDS)

    async def cycle(self):
        report, serving, self.loads = await run_once(
            self.store,
            self.host.fleet.api,
            revision=self.host.revision,
            credentials=self.host.credentials,
            transport_factory=self.transport_factory,
        )
        self.report = report
        logger.info("reserved H100 %s: %s", self.mode, report)
        if self.mode == "serve":
            await self.host.pools[MODEL].sync_reserved(serving, self.transport_factory)

    def status(self, pool):
        replicas = {r.reserved_slot: r for r in pool.replicas.values() if r.reserved_slot}
        return {
            "mode": self.mode,
            "report": {str(k): v for k, v in self.report.items()},
            "slots": {
                slot: {
                    "routed": slot in replicas and not replicas[slot].retiring,
                    "quarantined": slot in replicas and replicas[slot].quarantined,
                    "in_flight": replicas[slot].in_flight if slot in replicas else 0,
                    "load": self.loads.get(slot, {}),
                }
                for slot in SLOTS
            },
            "picks": dict(pool.router.picks) if pool.router else {},
            "spills": {s: n for s, n in pool.router.spills.items() if n} if pool.router else {},
        }
