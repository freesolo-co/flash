"""Lambda GPU workers owned directly by the serving host (no Modal CPU proxy per worker).

Each replica is one Lambda VM leased through ``lambda_cloud.fleet.Fleet``, exactly as a Modal
``LambdaEngineProxy`` container leased one: same owner ids, cloud-init, certificate pin, bearer
token, heartbeats and release. What Modal's autoscaler did for the proxy class (keep
``min_containers`` replicas, add one when inputs exceed the per-replica concurrency, drop one
after ``LAMBDA_PROXY_SCALEDOWN_SECONDS`` idle) is ``LambdaPool.tick``.

The worker's TLS pin and token are kept in the host's ledger, so a restarted host re-adopts its
live workers instead of orphaning them to the reaper.
"""

import asyncio
import contextlib
import logging
import math
import time
import uuid
from types import SimpleNamespace

from flash.serving.app.gpu_tiers import LAMBDA_PROXY_SCALEDOWN_SECONDS
from flash.serving.app.timeouts import (
    CAPACITY_WAIT_SECONDS,
    LAMBDA_SCALE_POLL_SECONDS,
    STARTUP_TIMEOUT_SECONDS,
)
from flash.serving.lambda_cloud.config import HEARTBEAT_SECONDS, NoCapacityError
from flash.serving.lambda_cloud.pool_capacity import sequence_capacity
from flash.serving.lambda_cloud.transport import WorkerError, WorkerTransport

from . import affinity

logger = logging.getLogger(__name__)

READY_POLL_SECONDS = 15
# A ready worker whose /health keeps failing this long is released and replaced.
UNHEALTHY_GRACE_SECONDS = 180


class Replica:
    def __init__(self, owner, model, revision, tls):
        self.owner, self.model, self.revision, self.tls = owner, model, revision, tls
        self.transport = None
        self.health = {"ok": False, "base_model": model}
        self.ready = False
        self.launched = False  # Fleet.launch returned: a VM exists (or may exist)
        self.in_flight = 0
        self.last_active = time.monotonic()
        self.task = None
        self.retiring = False
        self.was_ready = False  # became ready once: no longer "booting" even while unhealthy
        self.unhealthy_since = None
        # Reserved H100 slot (vm/reserved.py): pinned, never launched, leased or released here.
        self.reserved_slot = None
        self.instance_id = self.ip = None
        self.quarantined = False  # reserved watchdog verdict; routing avoids, fails open

    def routable(self):
        return self.ready and not self.retiring

    async def aclose(self):
        if self.transport is not None:
            with contextlib.suppress(Exception):
                await self.transport.aclose()


class LambdaPool:
    """Replicas for one base model; scaling follows the shared-capacity controller's floor."""

    def __init__(self, model, host):
        self.model, self.host = model, host
        self.replicas = {}
        self.target = 0  # floor written by SharedCapacity through PrimaryPool.update_autoscaler
        self.maximum = 0  # 0 until the controller configures the pool: never launch before that
        self.waiters = 0
        self._changed = asyncio.Condition()
        self.capacity = sequence_capacity(model)
        self.router = None  # reserved.Router once reserved replicas are synced in
        # On-demand workers: adapter affinity keyed by owner id (vm/affinity.py).
        self.affinity = affinity.Router()

    # ---- reserved H100 slots (vm/reserved.py) -------------------------------------------------
    def _reserved(self):
        return [r for r in self.replicas.values() if r.reserved_slot is not None and r.routable()]

    @property
    def exclusive(self):
        """Served only by its reserved slots: no on-demand launches, no Modal fallback."""
        return bool(self._reserved())

    async def sync_reserved(self, serving, transport_factory):
        """Make the pool's reserved replicas match ``serving`` (qualified records by slot)."""
        from . import reserved

        if self.router is None:
            self.router = reserved.Router()
        for slot, record in serving.items():
            replica = self.replicas.get(reserved.owner(slot))
            if replica is not None and (
                replica.retiring
                or (replica.instance_id, replica.ip) != (record["instance_id"], record["ip"])
            ):
                self._drop_reserved(replica)
                replica = None
            if replica is None:
                replica = Replica(reserved.owner(slot), self.model, record["revision"], None)
                replica.reserved_slot, replica.tls = slot, record["tls"]
                replica.instance_id, replica.ip = record["instance_id"], record["ip"]
                replica.transport = transport_factory(record["ip"], record["tls"])
                replica.ready = replica.was_ready = replica.launched = True
                self.replicas[replica.owner] = replica
                logger.info("Reserved H100 slot %s routed (%s)", slot, record["instance_id"])
            health = reserved.SlotState.load(record.get("health"))
            replica.quarantined = not health.healthy
        for replica in list(self.replicas.values()):
            if replica.reserved_slot is not None and replica.reserved_slot not in serving:
                self._drop_reserved(replica)
        await self._notify()

    def _drop_reserved(self, replica):
        """Stop routing to a reserved replica; its transport closes once its requests finish."""
        replica.retiring = True
        self.replicas.pop(replica.owner, None)
        logger.info("Reserved H100 slot %s unrouted", replica.reserved_slot)
        if not replica.in_flight:
            asyncio.get_running_loop().create_task(replica.aclose())

    async def register_reserved(self, call, key):
        """Register on ``key``'s home slots; succeed if any slot does."""
        from .reserved import REGISTER_TIMEOUT_SECONDS

        homes = self.router.home(self._reserved(), key)

        async def bounded(replica):
            async with asyncio.timeout(REGISTER_TIMEOUT_SECONDS):
                return await call(replica.transport)

        results = await asyncio.gather(*(bounded(r) for r in homes), return_exceptions=True)
        failures = [r for r in results if isinstance(r, BaseException)]
        for replica, result in zip(homes, results, strict=True):
            if isinstance(result, BaseException):
                logger.warning(
                    "Reserved slot %s register failed: %r", replica.reserved_slot, result
                )
        if failures and len(failures) == len(homes):
            raise failures[0]

    # ---- routing -------------------------------------------------------------------------------
    def stats(self):
        running = sum(r.in_flight for r in self.replicas.values())
        overflow = sum(max(0, r.in_flight - self.capacity) for r in self.replicas.values())
        return SimpleNamespace(
            num_total_runners=len(self.replicas),
            num_running_inputs=running,
            backlog=self.waiters + overflow,
        )

    def _pick(self, avoid=None, key=None):
        if reserved := self._reserved():
            return self.router.pick(reserved, self.capacity, avoid, key)
        routable = [r for r in self.replicas.values() if r.routable() and r.owner != avoid]
        # Prefer this release's workers (adapter affinity among them); older releases only drain,
        # taking requests only while every current worker is full.
        newest = [r for r in routable if r.revision == self.host.revision]
        replica = self.affinity.choose(newest, self.capacity, key)
        if replica is None:
            replica = self.affinity.choose(routable, self.capacity, key)
        return replica

    @contextlib.asynccontextmanager
    async def acquire(self, deadline, avoid=None, key=None):
        """A routable replica with a free sequence slot, waiting (as a queued Modal input did).

        ``key``: the checkpoint's affinity key (``vm/affinity.py``): it places the request on the
        worker, reserved or on-demand, most likely to hold that adapter; None for base requests.
        """
        replica = self._pick(avoid, key)
        if replica is None:
            self.waiters += 1
            try:
                async with self._changed:
                    while (replica := self._pick(avoid, key)) is None:
                        if avoid is not None and not self._others(avoid):
                            raise WorkerError("No other Lambda worker is available", 503)
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise WorkerError("No Lambda worker became available", 503)
                        with contextlib.suppress(TimeoutError):
                            await asyncio.wait_for(self._changed.wait(), min(remaining, 5))
            finally:
                self.waiters -= 1
        replica.in_flight += 1
        replica.last_active = time.monotonic()
        try:
            yield replica
        finally:
            replica.in_flight -= 1
            replica.last_active = time.monotonic()
            if replica.reserved_slot is not None and replica.retiring and not replica.in_flight:
                await replica.aclose()  # unrouted while this request ran
            await self._notify()

    def _others(self, avoid):
        candidates = self._reserved() or self.replicas.values()
        return any(r.routable() for r in candidates if r.owner != avoid)

    async def _notify(self):
        async with self._changed:
            self._changed.notify_all()

    # ---- scaling -------------------------------------------------------------------------------
    def wanted(self):
        busy = sum(r.in_flight for r in self.replicas.values()) + self.waiters
        return min(self.maximum, max(self.target, math.ceil(busy / self.capacity)))

    async def tick(self):
        """Launch toward ``wanted`` (one at a time) and retire idle replicas above the floor."""
        if self.maximum == 0:
            return
        live = [r for r in self.replicas.values() if not r.retiring and r.reserved_slot is None]
        if self.exclusive:
            # Reserved slots serve this model: launch nothing; on-demand workers drain and go.
            for replica in live:
                if replica.ready and not replica.in_flight:
                    self.retire(replica)
            return
        # Older-release workers only drain: they neither count toward nor block new launches.
        current = [r for r in live if r.revision == self.host.revision]
        booting = [r for r in current if not (r.ready or r.was_ready)]
        if len(current) < self.wanted() and not booting:
            self.start(self._new_replica())
        now = time.monotonic()
        newest_ready = any(r.ready and r.revision == self.host.revision for r in live)
        for replica in sorted(live, key=lambda r: r.last_active):
            if replica.in_flight or not replica.ready:
                continue
            current = replica.revision == self.host.revision
            old = not current and newest_ready
            idle = now - replica.last_active > LAMBDA_PROXY_SCALEDOWN_SECONDS
            remaining = [
                r for r in self.replicas.values() if not r.retiring and r.reserved_slot is None
            ]
            above_floor = len(remaining) > self.target
            # Never scale away the last current-release worker while an old release drains.
            last_current = current and not any(
                r is not replica and r.ready and r.revision == self.host.revision for r in remaining
            )
            draining = any(r.revision != self.host.revision for r in remaining)
            if old or (idle and above_floor and not (last_current and draining)):
                self.retire(replica)

    def _new_replica(self):
        from flash.serving.lambda_cloud.bootstrap import identity

        replica = Replica(uuid.uuid4().hex, self.model, self.host.revision, None)
        replica.tls = identity()  # synchronous openssl, ~0.1 s, only on scale-up
        return replica

    def start(self, replica, *, adopted=False):
        self.replicas[replica.owner] = replica
        replica.task = asyncio.create_task(self._run(replica, adopted))

    def retire(self, replica):
        replica.retiring = True
        logger.info("Lambda %s replica %s retiring", self.model, replica.owner)
        if replica.task is not None:
            replica.task.cancel()

    async def _run(self, replica, adopted):
        try:
            if not adopted:
                await self.host.tls_store.put(
                    replica.owner, {"cert": replica.tls["cert"], "token": replica.tls["token"]}
                )
                await self._launch(replica)
            replica.launched = True
            async with asyncio.timeout(STARTUP_TIMEOUT_SECONDS):
                await self._wait_ready(replica)
            await self._notify()
            while True:
                await asyncio.sleep(HEARTBEAT_SECONDS)
                await self._heartbeat(replica)
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.warning("Lambda %s replica %s stopped: %r", self.model, replica.owner, exc)
        finally:
            replica.ready = False
            if self.host.shutting_down:
                # Host restart: keep the lease and pin so the next process re-adopts the worker.
                self.replicas.pop(replica.owner, None)
                await replica.aclose()
            else:
                await self._release(replica)

    async def _launch(self, replica):
        from flash.serving.lambda_cloud.bootstrap import user_data

        bootstrap = user_data(self.model, replica.revision, self.host.credentials, replica.tls)
        deadline = time.monotonic() + CAPACITY_WAIT_SECONDS
        while True:
            try:
                await self.host.fleet_call(
                    "launch", replica.owner, self.model, bootstrap, replica.revision
                )
                return
            except NoCapacityError as exc:
                current = [
                    r
                    for r in self.replicas.values()
                    if not r.retiring and r.revision == self.host.revision
                ]
                if len(current) > self.wanted() or time.monotonic() >= deadline:
                    raise RuntimeError("launch abandoned: " + str(exc)) from None
                logger.warning("Lambda %s capacity: %s; retrying", self.model, exc)
                await asyncio.sleep(LAMBDA_SCALE_POLL_SECONDS)

    async def _wait_ready(self, replica):
        while True:
            instance = await self.host.fleet.inspect(replica.owner)
            if instance["status"] in {"terminated", "terminating", "unhealthy"}:
                raise RuntimeError("Lambda worker failed during startup")
            if instance.get("ip") and replica.transport is None:
                replica.transport = WorkerTransport(instance["ip"], replica.tls)
            if replica.transport is not None:
                try:
                    async with asyncio.timeout(10):
                        health = await replica.transport.call("/health")
                except (WorkerError, TimeoutError):
                    health = {}
                if health.get("ok") is True:
                    if (
                        health.get("base_model") != self.model
                        or health.get("deployment_sha") != replica.revision
                    ):
                        raise RuntimeError("Lambda worker readiness identity mismatch")
                    replica.health = health
                    await self.host.fleet.heartbeat(replica.owner, health)
                    replica.ready = replica.was_ready = True
                    logger.info("Lambda %s replica %s ready", self.model, replica.owner)
                    return
            await asyncio.sleep(READY_POLL_SECONDS)

    async def _heartbeat(self, replica):
        try:
            async with asyncio.timeout(10):
                replica.health = await replica.transport.call("/health")
            replica.ready = replica.health.get("ok") is True
        except Exception:
            replica.health = {"ok": False, "base_model": self.model}
            replica.ready = False
        now = time.monotonic()
        if replica.ready:
            replica.unhealthy_since = None
        elif replica.unhealthy_since is None:
            replica.unhealthy_since = now
        elif now - replica.unhealthy_since > UNHEALTHY_GRACE_SECONDS:
            raise RuntimeError(f"unhealthy for {UNHEALTHY_GRACE_SECONDS} s")
        # Raises once the lease is released (e.g. reaped): the replica then shuts down.
        await self.host.fleet.heartbeat(replica.owner, replica.health)

    async def _release(self, replica):
        self.replicas.pop(replica.owner, None)
        self.affinity.forget(replica.owner)
        await replica.aclose()
        # Always: a launch cancelled mid-call may still have created the VM. Release is by owner
        # and a no-op without a lease; the durable lease and the reaper cover a failed release.
        with contextlib.suppress(Exception):
            async with asyncio.timeout(60):
                await self.host.fleet_call("release", replica.owner)
        with contextlib.suppress(Exception):
            await self.host.tls_store.delete(replica.owner)
        await self._notify()

    async def each_routable(self, call):
        for replica in [r for r in self.replicas.values() if r.routable()]:
            await call(replica.transport)


class PrimaryPool:
    """The ``pools()[0]`` surface SharedCapacity expects from a Modal proxy class."""

    def __init__(self, pool):
        self._pool = pool
        self.health = SimpleNamespace(get_current_stats=SimpleNamespace(aio=self._stats))
        self.update_autoscaler = SimpleNamespace(aio=self._update)

    async def _stats(self):
        return self._pool.stats()

    async def _update(self, *, min_containers=None, max_containers=None, **_):
        if min_containers is not None:
            self._pool.target = min_containers
        if max_containers is not None:
            self._pool.maximum = max_containers
