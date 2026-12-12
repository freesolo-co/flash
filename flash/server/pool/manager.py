"""The Flash Pool manager: health, scaling, migration, idle close and billing, run by the leader.

Only the control-plane lease holder runs ``PoolManager.tick`` (see ``flash.server.asgi.app``); the
API routes on any plane only read the registry and talk to workers, and they ask for capacity by
joining the waiter queue, which the next tick turns into a scale-up.

Lifecycle of a provisioned worker::

    launching -> booting -> ready <-> unhealthy -> (lost: sessions migrate) -> terminated
                                  \\-> draining (idle past the window, above the floor) -> terminated

Static workers (operator-run, ``FLASH_POOL_STATIC_WORKERS``) take part in placement and health but
are never launched or terminated.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections.abc import Callable

from flash.server.pool import billing, sessions, store
from flash.server.pool.config import ModelPool, PoolSettings, settings
from flash.server.pool.provisioners import (
    Provisioner,
    WorkerLaunch,
    configured_provisioners,
)
from flash.server.pool.tokens import worker_tls
from flash.server.pool.worker_client import WorkerError

_log = logging.getLogger("flash.server.pool")

ORPHAN_SWEEP_INTERVAL_S = 600.0
# An unhealthy worker the provider still reports alive gets this long to recover before its
# sessions move elsewhere.
UNHEALTHY_GRACE_S = 180.0
# After a launch every provider refused, wait this long before asking again (no create storms).
LAUNCH_RETRY_S = 120.0


def _checkpoints_from(health: dict) -> dict[str, str]:
    """Optional ``{"checkpoints": {session_id: path}}`` in a health report: the last durable save."""
    raw = health.get("checkpoints")
    if not isinstance(raw, dict):
        return {}
    return {k: v for k, v in raw.items() if isinstance(k, str) and isinstance(v, str) and v}


class PoolManager:
    def __init__(
        self,
        *,
        settings_fn: Callable[[], PoolSettings] = settings,
        provisioners: list[Provisioner] | None = None,
        client_factory: sessions.ClientFactory = sessions.default_client,
        post_charge: Callable[[dict], dict] | None = None,
        launch_in_thread: bool = True,
    ) -> None:
        self.settings_fn = settings_fn
        self._provisioners = provisioners
        self.client_factory = client_factory
        self.post_charge = post_charge
        self.launch_in_thread = launch_in_thread
        self._last_settle = 0.0
        self._last_sweep = 0.0
        self._lock = threading.Lock()

    # --- configuration -------------------------------------------------------------------------

    def provisioners(self, config: PoolSettings) -> list[Provisioner]:
        if self._provisioners is not None:
            return self._provisioners
        return configured_provisioners(config.providers)

    def _provisioner(self, config: PoolSettings, name: str) -> Provisioner | None:
        return next((p for p in self.provisioners(config) if p.name == name), None)

    def sync_static_workers(self, config: PoolSettings) -> None:
        listed = {w.worker_id for w in config.static_workers}
        for static in config.static_workers:
            found = store.worker(static.worker_id)
            if found is None or found["state"] in ("terminated", "failed"):
                store.execute("DELETE FROM pool_workers WHERE worker_id = ?", (static.worker_id,))
                store.insert_worker(
                    worker_id=static.worker_id,
                    base_model=static.base_model,
                    provider="static",
                    url=static.url,
                    tls_cert=static.tls_cert,
                    state="booting",
                )
            elif (found["url"], found["tls_cert"]) != (static.url, static.tls_cert):
                store.update_worker(static.worker_id, url=static.url, tls_cert=static.tls_cert)
        for row in store.workers():
            if row["provider"] == "static" and row["worker_id"] not in listed:
                self._retire(config, row, reason="removed from FLASH_POOL_STATIC_WORKERS")

    # --- health --------------------------------------------------------------------------------

    def poll_health(self, config: PoolSettings) -> None:
        now = time.time()
        for worker in store.workers(states=("booting", "ready", "unhealthy")):
            if not worker.get("url"):
                continue
            try:
                health = self.client_factory(worker).health()
            except WorkerError as error:
                self._health_failed(config, worker, error, now)
                continue
            self._health_ok(worker, health, now)

    def _health_ok(self, worker: dict, health: dict, now: float) -> None:
        active = int(health.get("sessions_active") or 0)
        paged = int(health.get("sessions_paged") or 0)
        empty = active + paged == 0 and not store.open_sessions(worker_id=worker["worker_id"])
        store.update_worker(
            worker["worker_id"],
            state="ready",
            ready_at=worker.get("ready_at") or now,
            last_health_at=now,
            health_failures=0,
            sessions_active=active,
            sessions_paged=paged,
            queue_depth=int(health.get("queue_depth") or 0),
            health_json=json.dumps(health, sort_keys=True, default=str)[:4000],
            empty_since=(worker.get("empty_since") or now) if empty else None,
        )
        for session_id, path in _checkpoints_from(health).items():
            store.execute(
                "UPDATE pool_sessions SET checkpoint = ? WHERE session_id = ? AND worker_id = ?",
                (path, session_id, worker["worker_id"]),
            )

    def _health_failed(self, config: PoolSettings, worker: dict, error, now: float) -> None:
        failures = int(worker.get("health_failures") or 0) + 1
        fields: dict = {"health_failures": failures, "detail": str(error)[:500]}
        if worker["state"] == "ready" and failures >= config.unhealthy_after:
            fields["state"] = "unhealthy"
            fields["empty_since"] = now  # reused as "unhealthy since" for the grace window
            _log.warning(
                "pool worker %s unhealthy after %d failures", worker["worker_id"], failures
            )
        store.update_worker(worker["worker_id"], **fields)

    # --- provisioning --------------------------------------------------------------------------

    def _launch_spec(self, config: PoolSettings, pool: ModelPool, worker_id: str) -> WorkerLaunch:
        from flash.providers._lifecycle.net.worker import worker_image_for_gpu

        return WorkerLaunch(
            worker_id=worker_id,
            base_model=pool.base_model,
            gpu=pool.gpu,
            image=config.worker_image or worker_image_for_gpu(pool.gpu),
            command=config.worker_command,
            port=config.worker_port,
            max_sessions=pool.sessions_per_worker,
            disk_gb=config.worker_disk_gb,
            tls=worker_tls(worker_id) if config.worker_scheme == "https" else None,
        )

    def launch_worker(self, config: PoolSettings, pool: ModelPool) -> str | None:
        """Record a new worker and start renting its VM; the worker id, or None without providers."""
        candidates = self.provisioners(config)
        if not candidates:
            _log.warning("Flash Pool wants a %s worker but no provider is configured", pool.gpu)
            return None
        worker_id = "pw-" + uuid.uuid4().hex[:12]
        store.insert_worker(
            worker_id=worker_id,
            base_model=pool.base_model,
            provider=candidates[0].name,
            gpu=pool.gpu,
            state="launching",
        )
        spec = self._launch_spec(config, pool, worker_id)
        if self.launch_in_thread:
            threading.Thread(
                target=self._run_launch, args=(config, spec), name=f"pool-{worker_id}", daemon=True
            ).start()
        else:
            self._run_launch(config, spec)
        return worker_id

    def _run_launch(self, config: PoolSettings, spec: WorkerLaunch) -> None:
        errors = []
        for provisioner in self.provisioners(config):
            try:
                launched = provisioner.launch(spec)
            except Exception as error:  # every provider failure falls through to the next one
                errors.append(f"{provisioner.name}: {error}")
                continue
            store.update_worker(
                spec.worker_id,
                provider=launched.provider,
                instance_id=launched.instance_id,
                region=launched.region,
                gpu=launched.gpu,
                hourly_usd=launched.hourly_usd,
                tls_cert=spec.tls["cert"] if spec.tls else None,
                state="booting",
            )
            _log.info("pool worker %s launched on %s", spec.worker_id, launched.provider)
            return
        store.update_worker(spec.worker_id, state="failed", detail="; ".join(errors)[:500])
        _log.warning("pool worker %s launch failed: %s", spec.worker_id, errors)

    def advance_booting(self, config: PoolSettings) -> None:
        now = time.time()
        for worker in store.workers(states=("launching", "booting")):
            if worker["provider"] == "static":
                continue
            if now - worker["created_at"] > config.boot_timeout_s:
                self._retire(config, worker, reason="boot timeout", state="failed")
                continue
            if worker["state"] != "booting" or worker.get("url") or not worker.get("instance_id"):
                continue
            provisioner = self._provisioner(config, worker["provider"])
            address = provisioner.address(worker["instance_id"]) if provisioner else None
            if address:
                # a provisioner may answer a full URL (e.g. behind a port map); else an IP/host
                url = (
                    address.rstrip("/")
                    if "://" in address
                    else f"{config.worker_scheme}://{address}:{config.worker_port}"
                )
                store.update_worker(worker["worker_id"], url=url)

    def _retire(self, config: PoolSettings, worker: dict, *, reason: str, state="terminated"):
        """Return a worker's VM (provisioned workers only) and drop it from placement."""
        store.update_worker(worker["worker_id"], state="draining", detail=reason)
        provisioner = self._provisioner(config, worker["provider"])
        if worker.get("instance_id") and provisioner is not None:
            try:
                provisioner.terminate(worker["instance_id"])
            except Exception:
                _log.warning(
                    "terminating pool worker %s failed", worker["worker_id"], exc_info=True
                )
                return  # stays draining; the next tick retries the terminate
        store.update_worker(worker["worker_id"], state=state, detail=reason)

    # --- lost workers and migration ------------------------------------------------------------

    def handle_lost(self, config: PoolSettings) -> None:
        now = time.time()
        for worker in store.workers(states=("ready", "unhealthy", "draining")):
            lost = False
            provisioner = self._provisioner(config, worker["provider"])
            if worker.get("instance_id") and provisioner is not None:
                try:
                    lost = provisioner.alive(worker["instance_id"]) is False
                except Exception:
                    lost = False
            if worker["state"] == "unhealthy":
                lost = lost or now - (worker.get("empty_since") or now) > UNHEALTHY_GRACE_S
            if worker["state"] == "draining" and worker["provider"] != "static":
                self._retire(config, worker, reason=worker.get("detail") or "draining")
                continue
            if not lost:
                continue
            moved = sessions.evacuate(worker, reachable=False, client_factory=self.client_factory)
            _log.warning("pool worker %s lost; %d session(s) migrating", worker["worker_id"], moved)
            if worker["provider"] == "static":
                store.update_worker(worker["worker_id"], state="booting", url=worker["url"])
            else:
                self._retire(config, worker, reason="lost (preempted or unreachable)")

    def drain(self, worker_id: str, *, reason: str = "operator drain") -> int:
        """Migrate every session off a worker (saving first) and retire it."""
        config = self.settings_fn()
        worker = store.worker(worker_id)
        if worker is None:
            raise KeyError(worker_id)
        store.update_worker(worker_id, state="draining", detail=reason)
        moved = sessions.evacuate(worker, reachable=True, client_factory=self.client_factory)
        sessions.place_migrating(config, client_factory=self.client_factory)
        if worker["provider"] != "static":
            self._retire(config, worker, reason=reason)
        return moved

    # --- scaling -------------------------------------------------------------------------------

    def scale(self, config: PoolSettings) -> None:
        for pool in config.models.values():
            live = store.workers(base_model=pool.base_model)
            provisioned = [w for w in live if w["provider"] != "static"]
            pending = [w for w in live if w["state"] in ("launching", "booting")]
            demand = store.waiting(pool.base_model) + len(
                [
                    s
                    for s in store.open_sessions(state="migrating")
                    if s["base_model"] == pool.base_model
                ]
            )
            can_grow = len(live) < pool.max_workers and not self._recently_failed(pool)
            wanted = len(live) < pool.min_workers or (
                demand > 0 and not pending and not self._has_room(config, pool)
            )
            if can_grow and wanted:
                self.launch_worker(config, pool)
                continue
            self._scale_down(config, pool, provisioned, demand)

    def _recently_failed(self, pool: ModelPool) -> bool:
        found = store.row(
            "SELECT MAX(created_at) AS at FROM pool_workers WHERE base_model = ? AND state = 'failed'",
            (pool.base_model,),
        )
        return bool(found and found["at"] and time.time() - found["at"] < LAUNCH_RETRY_S)

    def _has_room(self, config: PoolSettings, pool: ModelPool) -> bool:
        return sessions.pick_worker(config, pool.base_model, "") is not None

    def _scale_down(self, config: PoolSettings, pool: ModelPool, provisioned, demand) -> None:
        if demand > 0:
            return
        ready = [w for w in provisioned if w["state"] == "ready"]
        floor = pool.min_workers
        now = time.time()
        for worker in ready:
            if len(store.workers(base_model=pool.base_model)) <= floor:
                return
            empty_since = worker.get("empty_since")
            if empty_since is None or now - empty_since < config.worker_idle_s:
                continue
            if store.open_sessions(worker_id=worker["worker_id"]):
                continue
            _log.info("pool worker %s idle past the window; scaling down", worker["worker_id"])
            self._retire(config, worker, reason="idle scale-down")

    # --- sessions ------------------------------------------------------------------------------

    def close_idle_sessions(self, config: PoolSettings) -> int:
        cutoff = time.time() - config.session_idle_s
        closed = 0
        for session in store.open_sessions(state="active"):
            if session["last_activity_at"] < cutoff:
                sessions.close_session(
                    session, save=True, reason="idle", client_factory=self.client_factory
                )
                closed += 1
        return closed

    def close_org_sessions(self, org_id: str, *, reason: str) -> int:
        closed = 0
        for session in store.sessions_for_org(org_id):
            if session["state"] != "closing":
                sessions.close_session(
                    session, save=True, reason=reason, client_factory=self.client_factory
                )
                closed += 1
        return closed

    # --- billing -------------------------------------------------------------------------------

    def run_billing(self, config: PoolSettings, *, force: bool = False) -> None:
        workers = store.workers(states=("booting", "ready", "unhealthy", "draining"))
        for worker in workers:
            if not worker.get("url"):
                continue
            try:
                billing.drain_worker(worker, self.client_factory(worker))
            except Exception:
                _log.warning("pool usage drain failed for %s", worker["worker_id"], exc_info=True)
        now = time.time()
        if not force and now - self._last_settle < config.settle_interval_s:
            return
        self._last_settle = now
        billing.settle(final_grace_s=config.final_settle_grace_s, now=now)
        if self.post_charge is not None or billing.billing_enabled():
            billing.deliver(
                post=self.post_charge,
                on_unpaid=lambda org: self.close_org_sessions(org, reason="insufficient_balance"),
                now=now,
            )

    # --- orphan VMs ----------------------------------------------------------------------------

    def sweep_orphans(self, config: PoolSettings) -> int:
        tracked = {w["worker_id"] for w in store.workers()}
        torn = 0
        for provisioner in self.provisioners(config):
            try:
                owned = provisioner.owned()
            except Exception:
                _log.warning("pool orphan listing failed on %s", provisioner.name, exc_info=True)
                continue
            for instance_id, worker_id in owned:
                if worker_id in tracked or not instance_id:
                    continue
                try:
                    provisioner.terminate(instance_id)
                    torn += 1
                except Exception:
                    _log.warning("pool orphan %s terminate failed", instance_id, exc_info=True)
        return torn

    # --- the loop ------------------------------------------------------------------------------

    def tick(self) -> None:
        """One pass of every duty; each duty's failure is logged and never skips the others."""
        with self._lock:
            config = self.settings_fn()
            if not config.enabled:
                return
            duties = [
                self.sync_static_workers,
                self.advance_booting,
                self.poll_health,
                self.handle_lost,
                lambda c: sessions.place_migrating(c, client_factory=self.client_factory),
                self.close_idle_sessions,
                self.scale,
                self.run_billing,
            ]
            now = time.time()
            if now - self._last_sweep > ORPHAN_SWEEP_INTERVAL_S:
                self._last_sweep = now
                duties.append(self.sweep_orphans)
            for duty in duties:
                try:
                    duty(config)
                except Exception:
                    _log.exception("Flash Pool duty %s failed", getattr(duty, "__name__", duty))


_MANAGER: PoolManager | None = None


def manager() -> PoolManager:
    global _MANAGER
    if _MANAGER is None:
        _MANAGER = PoolManager()
    return _MANAGER


def set_manager(value: PoolManager | None) -> None:
    global _MANAGER
    _MANAGER = value


def pool_enabled() -> bool:
    try:
        return settings().enabled
    except Exception:
        _log.exception("Flash Pool configuration is invalid; the pool stays off")
        return False


async def pool_loop() -> None:
    """The leader's background loop; ``create_app`` spawns it when Flash Pool is configured."""
    import asyncio

    while True:
        interval = 15.0
        try:
            config = settings()
            interval = max(1.0, config.health_interval_s)
            await asyncio.to_thread(manager().tick)
        except asyncio.CancelledError:
            raise
        except Exception:
            _log.exception("Flash Pool tick failed; retrying")
        await asyncio.sleep(interval)
