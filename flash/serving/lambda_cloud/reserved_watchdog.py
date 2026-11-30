"""Liveness, quarantine, recovery and routing for the reserved H100 workers.

A worker can answer ``/health`` while its admitted generations never finish (observed
2026-11-14), so health also requires a one-token base-model generation of the worker's own
slot model. Workers admit that canary through a dedicated lane (``/health`` reports
``canary_lane``), so a worker saturated by long, healthy generations still answers it and a
canary timeout means the engine is hung. On a worker without the lane the canary queues
behind generations, so a timeout while ``/health`` is fine only means *busy* until no canary
has completed for ``BUSY_HUNG_AFTER_SECONDS``.

The watchdog quarantines a worker after consecutive failed probes; the router stops routing
and registering to quarantined workers. A worker that stays unhealthy is rebooted through
the Lambda API (same instance, IP, certificate and token; Docker restarts the worker), then
readmitted after it passes a probe again. Routing picks among the healthy slots of the
requested model and fails open within that model's slots if all are quarantined.

Routing is load-aware (``reserved_routing``). Each checkpoint has a stable order of slots
(rendezvous hashing of the checkpoint key against the slot numbers); a request goes to the
first healthy slot in that order that is under the in-flight bound, so a checkpoint stays on
its first slot until that slot holds the floor (4 by default) and a hot one spills along its
own order across as many slots as it needs. Each engine therefore keeps a small set of
adapters loaded instead of swapping every deployed adapter through its 16 GPU/CPU LoRA slots.
A quarantined slot only moves its own checkpoints. Base-model requests have no key and go to
the least-loaded healthy slot. Load is this router's own in-flight generations per slot,
logged every ``ROUTING_LOG_SECONDS``. Registration goes to the checkpoint's HOME_SLOTS home
slots (the first of its order); a slot it spills to loads the adapter on first use.

Preferred models (27B) never fail open: their requests and registrations go to a slot only
while it is configured and its last probe passed, and otherwise to the model's on-demand pool.

The watchdog also publishes the configured slots (the workers secret); the router never
routes to a declared slot outside them.

Between probes each router also excludes, for a short window, a slot whose worker refused its
connection, and retries that request once elsewhere (``reserved_failover``).
"""

import asyncio
import contextlib
import hashlib
import itertools
import json
import os
import time
import uuid
from collections import Counter
from dataclasses import asdict, dataclass

from . import reserved_failover, reserved_routing

HEALTH_DICT_NAME = "flash-reserved-h100-health-20261127"
WATCHDOG_PERIOD_SECONDS = 120
HEALTH_TIMEOUT_SECONDS = 15
CANARY_TIMEOUT_SECONDS = 90
BUSY_HUNG_AFTER_SECONDS = 20 * 60
CONFIGURED_KEY = "configured_slots"  # sorted slots the workers secret configures
QUARANTINE_AFTER_FAILURES = 2
RESTART_AFTER_UNHEALTHY_SECONDS = 10 * 60
# Booting the VM and reloading the model takes several minutes.
RESTART_COOLDOWN_SECONDS = 30 * 60
ROUTER_CACHE_SECONDS = 15
ROUTER_REFRESH_TIMEOUT_SECONDS = 1.0
# Slots a checkpoint is registered on (preloaded): the first HOME_SLOTS of its hash order, so its
# idle-load slot and its first two spill slots already hold the adapter. Routing is not limited to
# them: a busy checkpoint spills along its whole order and later slots load it on first use.
# Each slot is home to about HOME_SLOTS / N of the deployed checkpoints.
HOME_SLOTS = 3
ROUTING_LOG_SECONDS = 60  # per-router routing summary window; idle windows log nothing


def affinity_key(record):
    """A checkpoint adapter's affinity key; None for base-model serving (no adapter)."""
    if record is None or getattr(record, "serve_base_model", False):
        return None
    org_id, model_id = getattr(record, "org_id", None), getattr(record, "model_id", None)
    return f"{org_id}/{model_id}" if org_id and model_id else None


def affinity_order(key, slots):
    """``slots`` in rendezvous-hash order for ``key``: stable per key, and removing one slot only
    moves the keys that ranked it first."""
    return sorted(
        slots,
        key=lambda slot: hashlib.sha256(f"{key}\0{slot}".encode()).digest(),
        reverse=True,
    )


def home_slots(key, slots, usable, count=None):
    """The healthy home slots for ``key``: the first ``count`` of its hash order that are usable,
    else the next usable slots in that order. Never empty while ``usable`` is not."""
    count = HOME_SLOTS if count is None else count
    order = affinity_order(key, slots)
    usable = set(usable)
    home = [slot for slot in order[:count] if slot in usable]
    return home or [slot for slot in order if slot in usable][:count]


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
        fields = cls.__dataclass_fields__
        return cls(**{k: v for k, v in raw.items() if k in fields})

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


def routable_slots(states, slots, configured=None):
    """Slots the router may use among ``slots``; never empty (fail open).

    ``configured`` is the watchdog's published slot list. Without it (before the first
    watchdog cycle), only already probed slots count, unless none has been probed.
    """
    slots = list(slots)
    if isinstance(configured, list) and configured:
        slots = [s for s in slots if s in configured] or slots
    else:
        slots = [s for s in slots if states.get(s) is not None] or slots
    usable = [s for s in slots if SlotState.load(states.get(s)).healthy]
    return usable or slots


def canary_request(model):
    """One-token base-model generation; plain dicts keep the watchdog image schema-free."""
    generation_id = f"reserved-watchdog-{uuid.uuid4().hex}"
    return {
        "payload": {
            "model_id": model,
            "generation_id": generation_id,
            "prompt": "1",
            "max_tokens": 1,
            "temperature": 0.0,
        },
        "record": {
            "model_id": model,
            "repo_id": model,
            "base_model": model,
            "serve_base_model": True,
            "thinking": False,
            "status": "ready",
        },
        "expected_checkpoint": None,
        "generation_id": generation_id,
        # Admitted through the worker's canary lane, not the request queue.
        "canary": True,
    }


OK, BUSY, FAILED = "ok", "busy", "failed"


# engine_stats: vLLM KV-cache use, prefix-cache hits and preemptions, from workers on a release
# with engine_stats.py (absent before; logged only).
LOAD_FIELDS = ("running", "waiting", "in_flight", "capacity", "engine_unfinished", "engine_stats")


async def probe_status(transport, model, observed=None):
    """(OK | BUSY | FAILED, error), talking to the worker directly, bypassing its proxy.

    ``observed`` (a dict), if given, receives the worker's reported load (``LOAD_FIELDS``).
    """
    try:
        async with asyncio.timeout(HEALTH_TIMEOUT_SECONDS):
            health = await transport.call("/health")
        if observed is not None and isinstance(health, dict):
            observed.update({k: health[k] for k in LOAD_FIELDS if k in health})
        if health.get("ok") is not True or health.get("engine_dead"):
            return FAILED, "health not ok"
        if health.get("base_model") != model:
            return FAILED, f"serves {health.get('base_model')!r}, slot serves {model}"
    except TimeoutError:
        return FAILED, "health timeout"
    except Exception as exc:  # any failure counts against liveness
        return FAILED, f"{type(exc).__name__}: {exc}"[:200]
    try:
        async with asyncio.timeout(CANARY_TIMEOUT_SECONDS):
            await transport.call("/generate", canary_request(model))
        return OK, ""
    except TimeoutError:
        return (FAILED if health.get("canary_lane") is True else BUSY), "canary timeout"
    except Exception as exc:
        return FAILED, f"{type(exc).__name__}: {exc}"[:200]


async def run_once(workers, store, lambda_api, model_for, *, transport_factory, clock=time.time):
    """Probe every worker with its slot's model, persist states, reboot persistent failures."""

    loads = {}

    async def check(worker):
        try:
            transport = transport_factory(worker["ip"], worker["tls"])
        except Exception as exc:  # a malformed entry must not abort the whole cycle
            return worker, (FAILED, f"transport: {type(exc).__name__}"[:200])
        observed = loads.setdefault(worker["slot"], {})
        try:
            return worker, await probe_status(transport, model_for(worker["slot"]), observed)
        finally:
            await transport.aclose()

    results = await asyncio.gather(*(check(w) for w in workers))
    # Reboot only a worker whose failure is its own: another worker passed this cycle, and
    # at most one reboot per cycle, so a shared cause never reboots them all.
    any_passed = any(status == OK for _, (status, _) in results)
    rebooted = False
    report = {}
    for worker, (status, error) in results:
        slot = worker["slot"]
        previous = SlotState.load(await store.get(slot))
        state, restart = advance(previous, status == OK, clock(), error, busy=status == BUSY)
        if restart and (rebooted or (not any_passed and len(results) > 1)):
            restart = False
            state.restarted_at = previous.restarted_at  # still due next cycle
            state.last_error = f"reboot deferred: {state.last_error}"[:200]
        if restart:
            rebooted = True
            try:
                await lambda_api.call(
                    "POST",
                    "instance-operations/restart",
                    {"instance_ids": [worker["instance_id"]]},
                )
                state.last_error = f"rebooted after: {state.last_error}"[:200]
            except Exception as exc:  # retried after the cooldown
                state.last_error = f"reboot failed: {type(exc).__name__}"[:200]
        await store.put(slot, state.dump())
        report[slot] = {"healthy": state.healthy, "restart": restart, "error": state.last_error}
        load = loads.get(slot) or {}
        print(f"reserved H100 slot {slot}: {status} {report[slot]} load={load}", flush=True)
    # Published after the probes, so a newly configured slot is routed only once probed.
    await store.put(CONFIGURED_KEY, sorted(w["slot"] for w in workers))
    return report


async def each_slot(engines, model, slots, label, call):
    """Run ``call(engine)`` on each slot with a bound; succeed if any slot succeeds.

    Workers load adapters on first use from the forwarded record, so a worker that missed a
    registration still serves the adapter after it recovers.
    """
    from .reserved import REGISTER_TIMEOUT_SECONDS

    async def bounded(slot):
        async with asyncio.timeout(REGISTER_TIMEOUT_SECONDS):
            return await call(engines[slot - 1](base_model=model))

    slots = tuple(slots)
    results = await asyncio.gather(*(bounded(s) for s in slots), return_exceptions=True)
    failures = [(s, r) for s, r in zip(slots, results, strict=True) if isinstance(r, BaseException)]
    for slot, exc in failures:
        print(f"reserved H100 slot {slot} {label} failed: {exc!r}", flush=True)
    if len(failures) == len(slots):
        raise failures[0][1]


async def register_preferred(view, engines, model, record, call):
    """Register on a preferred model's healthy home slots; False sends it to the on-demand
    pool (not a preferred model, no healthy slot, or every home slot failed)."""
    from .reserved import PREFERRED_MODELS

    if view is None or model not in PREFERRED_MODELS:
        return False
    slots = await view.preferred_home(model, record)
    if not slots:
        return False
    try:
        await each_slot(engines, model, slots, "register", call)
    except Exception as exc:  # the on-demand pool still serves the adapter
        print(f"reserved {model} register failed; using the on-demand pool: {exc!r}", flush=True)
        return False
    return True


async def unregister_preferred(view, engines, model, call):
    """Best-effort eviction from every configured slot of a preferred model; the on-demand
    unregister that follows decides the outcome. A no-op for any other model."""
    from .reserved import PREFERRED_MODELS

    if view is None or model not in PREFERRED_MODELS:
        return
    slots = await view.configured(model)
    if not slots:
        return
    with contextlib.suppress(Exception):  # each_slot already logged every slot's failure
        await each_slot(engines, model, slots, "unregister", call)


def register_watchdog(app, image, module_name):
    """Schedule the watchdog on the serving app (main only, alongside the reserved proxies)."""
    import sys

    import modal

    from . import reserved

    async def reserved_h100_watchdog():
        """Quarantine hung reserved workers and reboot ones that stay dead."""
        import os

        from .api import LambdaAPI
        from .transport import WorkerTransport

        workers = reserved.parse_workers(os.environ[reserved.WORKERS_ENV])
        api = LambdaAPI(os.environ["LAMBDA_API_KEY"])
        try:
            return await run_once(
                workers,
                ModalDictStore(),
                api,
                reserved.model_for,
                transport_factory=WorkerTransport,
            )
        finally:
            await api.aclose()

    # Modal resolves scheduled functions by their module-level identity.
    module = sys.modules[module_name]
    reserved_h100_watchdog.__module__ = module.__name__
    reserved_h100_watchdog.__qualname__ = "reserved_h100_watchdog"
    module.reserved_h100_watchdog = reserved_h100_watchdog
    function = app.function(
        image=image,
        # The workers secret holds LAMBDA_API_KEY too; it only reboots existing instances.
        secrets=[modal.Secret.from_name(reserved.SECRET_NAME)],
        schedule=modal.Period(seconds=WATCHDOG_PERIOD_SECONDS),
        cpu=0.25,
        memory=512,
        max_containers=1,
        nonpreemptible=True,
        timeout=5 * 60,
    )(reserved_h100_watchdog)
    module.reserved_h100_watchdog = function
    return function


class ModalDictStore:
    """Async get/put over the shared slot-state Modal Dict."""

    def __init__(self, name=HEALTH_DICT_NAME):
        import modal

        self._dict = modal.Dict.from_name(name, create_if_missing=True)

    async def get(self, slot):
        return await self._dict.get.aio(slot)

    async def put(self, slot, value):
        await self._dict.put.aio(slot, value)


def configured_slots() -> list[int]:
    """Slots the watchdog last saw in the workers secret; every declared slot if unknown."""
    import modal

    from . import reserved

    declared = list(reserved.SLOT_MODELS)
    try:
        configured = modal.Dict.from_name(HEALTH_DICT_NAME).get(CONFIGURED_KEY)
    except Exception:  # a diagnostic must still warm what it can
        return declared
    if isinstance(configured, list) and configured and set(configured) <= set(declared):
        return sorted(configured)
    return declared


def warm_names(model, environment, engine_name):
    """Engine classes ``start_all`` warms for ``model``: its configured reserved slots, if any."""
    from . import reserved

    if not reserved.enabled(model, environment):
        return [engine_name]
    return [
        engine_name + f"_ReservedH100{slot}"
        for slot in configured_slots()
        if reserved.model_for(slot) == model
    ]


class HealthView:
    """Router-side cached read of slot states; never blocks routing on the store."""

    def __init__(self, store, slot_models, *, clock=time.monotonic, wall=time.time, failover=None):
        self._store = store
        self._slot_models = dict(slot_models)  # slot -> model
        self._slots = tuple(self._slot_models)
        self._clock = clock
        self._expires = 0.0
        self._states = {}
        self._configured = None
        self._loaded = False
        self._refresh = None
        self.loads = reserved_routing.SlotLoad()  # this router's in-flight generations per slot
        self._turn = itertools.count()  # least-loaded tie rotation
        self._picks, self._spills = Counter(), Counter()
        self._logged_at = None
        self._logger = None  # periodic flush task, started by the first routed request
        # Slots this router saw refuse a connection; ``failover`` overrides the window (seconds).
        self.exclusions = reserved_failover.Exclusions(failover, clock=clock, wall=wall)

    @classmethod
    def for_engines(cls, engines):
        """None when this environment has no reserved workers."""
        from . import reserved

        return cls(ModalDictStore(), reserved.SLOT_MODELS) if engines else None

    def slots_for(self, model):
        return tuple(s for s in self._slots if self._slot_models[s] == model)

    async def home(self, model, record=None):
        """Slots that should hold ``record``'s checkpoint adapter; every usable slot for no
        record or a base-model record."""
        usable = await self.usable(model)
        key = affinity_key(record)
        if key is None:
            return usable
        return home_slots(key, self.slots_for(model), usable)

    async def route(self, model, record=None, avoid=None):
        """The reserved slot for a request; None sends it to the model's on-demand pool.
        ``avoid``: a slot that just failed this request (its retry goes elsewhere)."""
        from . import reserved

        if model in reserved.MODELS:
            return await self.next_slot(model, record, avoid)
        if model in reserved.PREFERRED_MODELS:
            return await self.preferred_slot(model, record, avoid)
        return None

    async def next_slot(self, model, record=None, avoid=None):
        """A routable slot serving ``model``: bounded-load for a checkpoint ``record``,
        least-loaded otherwise."""
        return self._pick(model, record, self._admitted(await self.usable(model), avoid))

    def _admitted(self, usable, avoid=None):
        """``usable`` without ``avoid`` and this router's excluded slots; fails open to
        ``usable`` without ``avoid``, then to ``usable``."""
        rest = [s for s in usable if s != avoid] or list(usable)
        excluded = self.exclusions.active(self._states)
        return [s for s in rest if s not in excluded] or rest

    async def has_failover(self, model, slot):
        """Whether a request that ``slot`` refused can be retried elsewhere: another routable
        slot of a slot-only model, or for a preferred model another slot or its pool."""
        from . import reserved

        if model in reserved.PREFERRED_MODELS:
            return True
        return model in reserved.MODELS and any(s != slot for s in await self.usable(model))

    def track(self, slot):
        """Count one generation in flight on ``slot`` (None: not a reserved slot, no-op)."""
        return self.loads.track(slot)

    def _pick(self, model, record, usable):
        slot, spilled = self._choose(model, record, usable)
        self._observe(slot, spilled)
        return slot

    def _choose(self, model, record, usable):
        """(slot, spilled): bounded-load rendezvous for a checkpoint, least-loaded otherwise."""
        usable, key = set(usable), affinity_key(record)
        if key is None:
            ordered = [s for s in self.slots_for(model) if s in usable]
            return reserved_routing.least_loaded(ordered, self.loads, next(self._turn)), False
        order = [s for s in affinity_order(key, self.slots_for(model)) if s in usable]
        slot = reserved_routing.bounded_slot(order, order, self.loads)
        return slot, slot != order[0]

    def _observe(self, slot, spilled):
        self._picks[slot] += 1
        self._spills[slot] += spilled
        if self._logged_at is None:
            self._logged_at = self._clock()
        if self._logger is None or self._logger.done():
            with contextlib.suppress(RuntimeError):  # no running loop: flush() by hand
                self._logger = asyncio.get_running_loop().create_task(self._log_loop())

    async def _log_loop(self):
        while True:
            await asyncio.sleep(ROUTING_LOG_SECONDS)
            self.flush()

    def flush(self):
        """Log the window since the last flush if it routed or still holds traffic; every
        flush starts a new window, so each line covers about ROUTING_LOG_SECONDS."""
        now = self._clock()
        start, self._logged_at = self._logged_at, now
        failovers, excluded = self.exclusions.failovers, self.exclusions.active(self._states)
        if start is None or not (self._picks or self.loads.snapshot() or failovers or excluded):
            self._picks.clear()
            self._spills.clear()
            failovers.clear()
            return None
        return self.log_summary(now - start)

    def log_summary(self, seconds):
        """One line: this router's per-slot in-flight, picks and spills in the window, the slots
        it excludes now and the requests it failed over off each slot in the window."""
        summary = {
            "router": os.environ.get("MODAL_TASK_ID", ""),
            "seconds": round(seconds),
            "in_flight": dict(sorted(self.loads.snapshot().items())),
            "picks": dict(sorted(self._picks.items())),
            "spills": dict(sorted((s, n) for s, n in self._spills.items() if n)),
            "excluded": sorted(self.exclusions.active(self._states)),
            "failovers": dict(sorted(self.exclusions.failovers.items())),
        }
        print(f"reserved H100 routing: {json.dumps(summary)}", flush=True)
        self._picks.clear()
        self._spills.clear()
        self.exclusions.failovers.clear()
        return summary

    async def configured(self, model):
        """``model``'s slots in the watchdog's published list; [] before it is known."""
        await self.usable(model)  # refreshes the cached view
        configured = self._configured if self._loaded else None
        if not isinstance(configured, list):
            return []
        return [s for s in self.slots_for(model) if s in configured]

    async def healthy(self, model):
        """Configured slots whose last probe passed. Never fails open: [] means a preferred
        model uses its on-demand pool."""
        return [
            s
            for s in await self.configured(model)
            if (state := self._states.get(s)) is not None
            and SlotState.load(state).healthy
            and SlotState.load(state).failures == 0
        ]

    async def preferred_slot(self, model, record=None, avoid=None):
        """A healthy slot for a preferred model's request, or None for its on-demand pool: never
        ``avoid`` or a slot this router excluded."""
        usable = await self.healthy(model)
        excluded = self.exclusions.active(self._states)
        usable = [s for s in usable if s != avoid and s not in excluded]
        return self._pick(model, record, usable) if usable else None

    async def preferred_home(self, model, record=None):
        """The healthy slots that should hold ``record``'s adapter; [] for the on-demand pool."""
        usable = await self.healthy(model)
        key = affinity_key(record)
        if not usable or key is None:
            return usable
        return home_slots(key, self.slots_for(model), usable)

    async def usable(self, model):
        slots = self.slots_for(model)
        if not slots:
            raise ValueError(f"No reserved slot serves {model}")
        if self._clock() >= self._expires:
            self._expires = self._clock() + ROUTER_CACHE_SECONDS
            self._refresh = asyncio.ensure_future(self._reload())
            await asyncio.shield(self._refresh)
        elif not self._loaded and self._refresh is not None and not self._refresh.done():
            # Before the first view, concurrent callers share the in-flight read rather than
            # routing to every declared slot, some of which may not be configured.
            await asyncio.shield(self._refresh)
        if not self._loaded:
            return list(slots)
        return routable_slots(self._states, slots, self._configured)

    async def _reload(self):
        try:
            # Inference waits on this refresh, so bound it; a slow store keeps the last view.
            async with asyncio.timeout(ROUTER_REFRESH_TIMEOUT_SECONDS):
                configured, *values = await asyncio.gather(
                    self._store.get(CONFIGURED_KEY),
                    *(self._store.get(s) for s in self._slots),
                )
            self._states = dict(zip(self._slots, values, strict=True))
            self._configured = configured
            self._loaded = True
        except Exception as exc:  # keep the last known view
            print(f"reserved H100 health read failed: {exc!r}", flush=True)
