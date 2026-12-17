"""Engine pool for the Azure serving host: Lambda workers direct, Modal only for GPU engines.

Replaces three Modal CPU pieces with one process:

- the router's ``_ModalEnginePool`` (``app/modal_app.py``): same routing contract, same
  ``SharedCapacity`` provider choice, same Modal ``*_ModalGPU`` fallback engines and DeepInfer;
- the Lambda proxy classes: ``LambdaPool`` owns each Lambda VM and calls it over the pinned
  ``WorkerTransport`` (one retry on another worker before any output, as ``reserved_retry``);
- ``freesolo-lambda-serving-control``: ``Fleet`` mutations serialized behind one lock, the
  one-minute reaper/reconcile tick, provider choice, and DeepSeek's ``scale_pool`` loop;
- the reserved-H100 acquire and watchdog functions and per-slot proxies (``reserved.py``).
"""

import asyncio
import contextlib
import logging
import time

from flash.serving.app.inference_provider import lambda_models
from flash.serving.app.provider_selection import ProviderSelection, unregister_active
from flash.serving.app.rollout import model_engine_name
from flash.serving.app.timeouts import LAMBDA_STARTUP_TIMEOUT_SECONDS, ROUTER_TIMEOUT_SECONDS
from flash.serving.lambda_cloud.config import LEASE_SECONDS
from flash.serving.lambda_cloud.fleet import Fleet
from flash.serving.lambda_cloud.pool_capacity import BackgroundRefresh, SharedCapacity
from flash.serving.lambda_cloud.transport import WorkerError
from flash.serving.src.engine.model_config import gpu_for

from . import reserved
from .lambda_pool import LambdaPool, PrimaryPool, Replica
from .ledger import SqliteLedger, open_database
from .resume import MAX_STREAM_RESUMES, RESUME_WAIT_SECONDS, ModalResumeError, StreamProgress

logger = logging.getLogger(__name__)

SERVING_APP = "freesolo-lora-serving"
TICK_SECONDS = 2
RECONCILE_SECONDS = 60
ACTIVATE_RETRY_SECONDS = 30


class VmEnginePool:
    def __init__(
        self,
        *,
        environment,
        revision,
        credentials,
        database_path,
        lambda_control,
        deepseek_scaler,
        reserved_mode="off",
        lambda_api=None,
        modal_engine=None,
        deepinfer=None,
        nebius=None,
        nebius_cli=None,
    ):
        if environment not in {"main", "dev"}:
            raise ValueError("serving host environment must be main or dev")
        self.environment, self.revision, self.credentials = environment, revision, credentials
        self.lambda_control, self.deepseek_scaler = lambda_control, deepseek_scaler
        db = open_database(database_path)
        self.tls_store = SqliteLedger(db, "worker_tls")
        self._lock = asyncio.Lock()  # Modal ran LambdaFleet with max_inputs=1
        self.nebius = nebius
        if nebius is not None and nebius.enabled and not lambda_control:
            raise ValueError("Nebius Spot serving needs FLASH_VM_LAMBDA_CONTROL=1")
        # Spot leases outlive the switch: with Spot off, existing workers are still adopted,
        # drained and reaped as long as their sites are configured.
        self._nebius_ledger = SqliteLedger(db, "nebius_leases")
        if lambda_control:
            if lambda_api is None:
                from flash.serving.lambda_cloud.api import LambdaAPI

                lambda_api = LambdaAPI(credentials["LAMBDA_API_KEY"])
            self.fleet = Fleet(lambda_api, SqliteLedger(db, "leases"), environment)
            if nebius is not None and (nebius.enabled or nebius.sites):
                from flash.serving.nebius_cloud.chooser import FleetChooser
                from flash.serving.nebius_cloud.fleet import NebiusFleet

                # Launches follow ``nebius.mode``; lifecycle (adopt, drain, reap) runs regardless.
                spot = NebiusFleet(nebius, self._nebius_ledger, environment, cli=nebius_cli)
                self.fleet = FleetChooser(self.fleet, spot, nebius, capacity_lock=self._lock)
        else:
            self.fleet = None
        self._lambda_api = lambda_api
        self._modal_engine = modal_engine or self._modal_gpu_engine
        self._engines = {}
        self.pools = {m: LambdaPool(m, self) for m in lambda_models()}
        self.capacity = SharedCapacity(
            self.fleet,
            lambda m: (PrimaryPool(self.pools[m]), self._modal_engine(m)),
            SqliteLedger(db, "pools"),
            revision,
            refresh=BackgroundRefresh(self._refresh_capacity),
        )
        if self.fleet is not None:
            self.fleet.shared_capacity = self.capacity
        self.active = False  # this host's release activated in the shared-capacity state
        self.selection = ProviderSelection(self._choose)
        if deepinfer is None:
            from flash.serving.deepinfer.app.client import HostedDeepInfer

            deepinfer = HostedDeepInfer()
        self._deepinfer = deepinfer
        self._tasks = []
        self.shutting_down = False
        self.reserved = None
        if reserved_mode != "off":
            if self.fleet is None or environment != "main":
                raise ValueError("reserved H100 serving needs main with Lambda control")
            self.reserved = reserved.ReservedFleet(
                self, reserved_mode, SqliteLedger(db, reserved.LEDGER_TABLE)
            )

    # ---- Modal GPU engines (the only Modal compute left) -----------------------------------------
    def _modal_gpu_engine(self, model):
        engine = self._engines.get(model)
        if engine is None:
            import modal

            cls = modal.Cls.from_name(
                SERVING_APP,
                model_engine_name(model) + "_ModalGPU",
                environment_name=self.environment,
            )
            engine = self._engines[model] = cls(base_model=model)
        return engine

    # ---- Lambda fleet control (formerly freesolo-lambda-serving-control) ------------------------
    @property
    def _chooser(self):
        return hasattr(self.fleet, "fleets")

    async def fleet_call(self, name, *args, providers=None, shadow=False, rebalance=False):
        if self._chooser:
            # Per-provider locks inside the chooser: a slow Spot create never blocks the rest.
            kwargs = (
                {"providers": providers, "shadow": shadow, "rebalance": rebalance}
                if name == "launch"
                else {}
            )
            return await getattr(self.fleet, name)(*args, **kwargs)
        if providers or shadow:
            from flash.serving.lambda_cloud.config import NoCapacityError

            raise NoCapacityError("Nebius Spot serving is off")
        async with self._lock:
            return await getattr(self.fleet, name)(*args)

    def spot_serves(self, model):
        """``serve`` mode: Spot workers are the first launch provider for ``model``."""
        pool = self.pools.get(model)
        return self._chooser and self.fleet.spot_serves(model) and not (pool and pool.exclusive)

    def spot_keeps(self, model):
        """Whether ``model``'s serving Spot workers stay (``serve`` mode, model enabled).

        A storm-blocked model keeps its running workers; only new launches stop.
        """
        return self._chooser and self.nebius.mode == "serve" and self.nebius.serves(model)

    def spot_shadow_keeps(self, model):
        """Whether ``model``'s Spot soak worker stays (``shadow`` mode, model enabled)."""
        return self._chooser and self.nebius.mode == "shadow" and self.nebius.serves(model)

    def spot_shadow(self, model):
        """``shadow`` mode: one never-routed Spot worker per enabled model."""
        return (
            self._chooser
            and self.active
            and self.nebius.mode == "shadow"
            and self.nebius.serves(model)
            and not self.fleet.nebius.storm.model_blocked(model)
        )

    async def _refresh_capacity(self, model):
        if not self.active:
            raise RuntimeError("Cannot refresh a superseded capacity controller")
        async with self._lock:
            await self.capacity.reconcile_model(model)

    async def _choose(self, model):
        if self.pools.get(model) is not None and self.pools[model].exclusive:
            return "lambda"  # reserved H100 slots only: no on-demand pool, no Modal fallback
        if not self.active:
            return "modal"
        choice = await self.capacity.choose(model)
        if choice == "lambda" and self.pools[model].maximum == 0:
            return "modal"  # not configured yet: never queue behind a pool that cannot launch
        return choice

    async def start(self):
        if self.lambda_control:
            self._tasks.append(asyncio.create_task(self._control()))
        if self.deepseek_scaler:
            self._tasks.append(asyncio.create_task(self._scale_deepseek()))
        if self.reserved is not None:
            self._tasks.append(asyncio.create_task(self.reserved.run()))

    async def _control(self):
        while not self.active:
            try:
                async with self._lock:
                    await self.capacity.activate(self.revision)
                self.active = True
            except Exception as exc:
                logger.warning("Capacity activation failed (%r); retrying", exc)
                await asyncio.sleep(ACTIVATE_RETRY_SECONDS)
        await self._adopt()
        last_reconcile = 0.0
        while True:
            try:
                if time.monotonic() - last_reconcile >= RECONCILE_SECONDS:
                    last_reconcile = time.monotonic()
                    if self._chooser:
                        reaped = await self.fleet.reap()  # per-provider locks
                        async with self._lock:
                            await self.capacity.reconcile()
                    else:
                        async with self._lock:
                            reaped = await self.fleet.reap()
                            await self.capacity.reconcile()
                    if reaped.get("expired_owners"):
                        logger.warning("Reaped %s expired Lambda leases", reaped["expired_owners"])
                for pool in self.pools.values():
                    await pool.tick()
            except Exception:
                logger.exception("Serving host control tick failed")
            await asyncio.sleep(TICK_SECONDS)

    async def _adopt(self):
        """Resume heartbeats for this host's live leases after a restart (no orphaned GPUs).

        A pin whose launch never wrote a lease (capacity wait interrupted by the restart) is
        dropped: no VM was created for it.
        """
        now = time.time()
        async for owner, _ in self.tls_store.items():  # noqa: PERF102 (async ledger, no keys())
            # Pins are shared by both providers: never drop a Spot worker's pin just because the
            # Lambda ledger (all ``self.fleet`` is without Nebius sites) does not know it.
            if (
                await self.fleet.ledger.get(owner) is None
                and await self._nebius_ledger.get(owner) is None
            ):
                await self.tls_store.delete(owner)
        if not self._chooser:
            async for owner, record in self._nebius_ledger.items():
                if not record.get("released"):
                    logger.error(
                        "Nebius Spot worker %s has a live lease but no configured site "
                        "(FLASH_VM_NEBIUS_SITES); it cannot be drained or deleted from here",
                        owner,
                    )
        async for owner, record in self.fleet.ledger.items():
            if record.get("released") or now - record["heartbeat"] > LEASE_SECONDS:
                continue
            tls = await self.tls_store.get(owner)
            pool = self.pools.get(record["model"])
            if tls is None or pool is None:
                continue  # the reaper releases it once the lease expires
            replica = Replica(owner, record["model"], record["revision"], tls)
            replica.provider = record.get("provider", "lambda")
            replica.shadow = bool(record.get("shadow"))
            replica.site, replica.spot_gpu = record.get("site"), record.get("spot_gpu")
            replica.bid_usd = record.get("bid_usd")
            pool.start(replica, adopted=True)
            logger.info("Adopted Lambda %s worker %s", record["model"], owner)

    async def _scale_deepseek(self):
        """DeepSeek's former Modal ``scale_pool`` cron (main only): adjust the pool floor."""
        import modal

        from flash.serving.deepinfer.app.autoscaling import update_pool_capacity
        from flash.serving.deepinfer.contract.config import (
            APP_NAME,
            POOL_SAMPLE_SECONDS,
            POOL_STATE_NAME,
        )

        server = modal.Server.from_name(APP_NAME, "Engine", environment_name=self.environment)
        store = modal.Dict.from_name(POOL_STATE_NAME, environment_name=self.environment)

        def tick():
            # The Modal cron had its release's rollout id baked in; this long-lived host follows
            # whichever rollout deploy-deepinfer recorded, so the rollout maximum is restored.
            rollout = store.get("rollout") or {}
            update_pool_capacity(server, store, deployment_id=rollout.get("deployment_id", ""))

        while True:
            try:
                await asyncio.to_thread(tick)
            except Exception as exc:
                logger.warning("DeepSeek pool update failed: %r", exc)
            await asyncio.sleep(POOL_SAMPLE_SECONDS)

    async def aclose(self):
        # Leases stay: a restarted host re-adopts its workers (see _adopt). Replica tasks see the
        # flag and close their transports without releasing.
        self.shutting_down = True
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        replica_tasks = [
            replica.task
            for pool in self.pools.values()
            for replica in list(pool.replicas.values())
            if replica.task is not None
        ]
        for task in replica_tasks:
            task.cancel()
        await asyncio.gather(*replica_tasks, return_exceptions=True)
        for pool in self.pools.values():
            for replica in list(pool.replicas.values()):
                await replica.aclose()
        await self._deepinfer.aclose()
        if self._lambda_api is not None:
            with contextlib.suppress(Exception):
                await self._lambda_api.aclose()

    # ---- routing (the EnginePool contract) -------------------------------------------------------
    @staticmethod
    def _record_payload(record):
        from flash.serving.src.io.schemas import internal_adapter_payload

        return internal_adapter_payload(record)

    @staticmethod
    def _is_deepseek(model):
        from flash.serving.deepinfer.contract.config import MODEL_ID

        return model == MODEL_ID

    async def _provider(self, model):
        gpu_for(model)  # reject unsupported models before dispatch
        return await self.selection.choose(model)

    def _body(self, payload, record, expected_checkpoint):
        from flash.serving.src.io.cache_namespace import internal_generation_payload

        if not payload.generation_id:
            raise RuntimeError("generation id is required before dispatch")
        return {
            "payload": internal_generation_payload(payload),
            "record": self._record_payload(record),
            "expected_checkpoint": expected_checkpoint,
            "generation_id": payload.generation_id,
        }

    @staticmethod
    def _deadline():
        return time.monotonic() + LAMBDA_STARTUP_TIMEOUT_SECONDS

    async def generate(self, base_model, payload, record, *, expected_checkpoint=None):
        if self._is_deepseek(base_model):
            return await self._deepinfer.generate(
                base_model, payload, record, expected_checkpoint=expected_checkpoint
            )
        body = self._body(payload, record, expected_checkpoint)
        if await self._provider(base_model) == "modal":
            engine = self._modal_engine(base_model)
            return await engine.generate.remote.aio(
                body["payload"], body["record"], expected_checkpoint, body["generation_id"]
            )
        pool, deadline, avoid = self.pools[base_model], self._deadline(), None
        key = reserved.affinity_key(record)
        for attempt in range(2):
            owner = None
            try:
                async with pool.acquire(deadline, avoid, key) as replica:
                    owner = replica.owner
                    return await replica.transport.call("/generate", body)
            except WorkerError as exc:
                if owner is not None and getattr(exc, "migrated", False):
                    pool.mark_draining(owner)  # preemption notice: route elsewhere from now on
                if attempt or not exc.retryable or owner is None or not pool._others(owner):
                    raise
                logger.warning("Lambda %s worker %s failed; retrying once", base_model, owner)
                avoid = owner
        raise AssertionError("unreachable")

    async def stream_generate(self, base_model, payload, record, *, expected_checkpoint=None):
        if self._is_deepseek(base_model):
            stream = self._deepinfer.stream_generate(
                base_model, payload, record, expected_checkpoint=expected_checkpoint
            )
        elif await self._provider(base_model) == "modal":
            stream = self._modal_stream(base_model, payload, record, expected_checkpoint)
        else:
            stream = self._lambda_stream(
                base_model,
                self._body(payload, record, expected_checkpoint),
                reserved.affinity_key(record),
            )
        try:
            async for event in stream:
                yield event
        finally:
            await stream.aclose()

    async def _modal_stream(self, base_model, payload, record, expected_checkpoint):
        import uuid

        from flash.serving.src.io.cache_namespace import internal_generation_payload
        from flash.serving.src.stream_channel.client import CancellableStreamChannel

        if not payload.generation_id:
            raise RuntimeError("generation id is required before dispatch")
        engine = self._modal_engine(base_model)
        channel = CancellableStreamChannel(
            spawn_method=engine.stream_generate_call,
            payload_dict=internal_generation_payload(payload),
            record_dict=self._record_payload(record),
            expected_checkpoint=expected_checkpoint,
            generation_id=payload.generation_id,
            dispatch_deadline_unix=time.time() + ROUTER_TIMEOUT_SECONDS,
            invocation_nonce=uuid.uuid4().hex,
        )
        async with contextlib.aclosing(channel) as events:
            async for event in events:
                yield event

    async def _lambda_stream(self, base_model, body, key=None):
        pool, deadline, avoid = self.pools[base_model], self._deadline(), None
        progress = StreamProgress()
        retried = False
        while True:
            owner = None
            try:
                if progress.resumes and not pool.exclusive and not pool._others(avoid):
                    # No other replica to continue on (a one-worker pool lost its worker): the
                    # Modal engines run the same code and take the same ``resume``.
                    owner = "modal"
                    events = self._modal_resume_stream(base_model, body, progress)
                    async with contextlib.aclosing(events) as stream:
                        async for event in stream:
                            if (event := progress.forward(event)) is not None:
                                yield event
                    return
                async with pool.acquire(deadline, avoid, key) as replica:
                    owner = replica.owner
                    request = progress.request(body)
                    async with contextlib.aclosing(replica.transport.stream(request)) as events:
                        async for event in events:
                            if (event := progress.forward(event)) is not None:
                                yield event
                return
            except WorkerError as exc:
                if exc.migrated and owner is not None:
                    pool.mark_draining(owner)  # out of routing now, not at its next heartbeat
                if not progress.started:
                    # Nothing reached the client: run it once more elsewhere, as before.
                    if retried or not exc.retryable or owner is None or not pool._others(owner):
                        raise
                    retried = True
                    logger.warning(
                        "Lambda %s stream on %s failed; retrying once", base_model, owner
                    )
                    avoid = owner
                    continue
                if owner is None and progress.failure is not None:
                    raise progress.failure from exc  # no replica took the resume in time
                if owner == "modal" or not progress.can_resume():
                    raise
                progress.begin_resume(exc)
                avoid, deadline = owner, time.monotonic() + RESUME_WAIT_SECONDS
                logger.warning(
                    "Lambda %s stream on %s %s after %d tokens; resuming (%d/%d)",
                    base_model,
                    owner,
                    "migrated" if exc.migrated else "failed",
                    len(progress.token_ids),
                    progress.resumes,
                    MAX_STREAM_RESUMES,
                )
            except (ValueError, TimeoutError, ModalResumeError) as exc:
                # A resume the target cannot take (structured output, image prompt, older
                # engine) or no replica in time: the client gets the original failure.
                if progress.failure is None:
                    raise
                logger.warning("Lambda %s stream resume failed: %r", base_model, exc)
                raise progress.failure from exc

    async def _modal_resume_stream(self, base_model, body, progress):
        import uuid

        from flash.serving.src.stream_channel.client import CancellableStreamChannel

        engine = self._modal_engine(base_model)
        channel = CancellableStreamChannel(
            spawn_method=engine.stream_generate_call,
            payload_dict=body["payload"],
            record_dict=body["record"],
            expected_checkpoint=body["expected_checkpoint"],
            generation_id=body["generation_id"],
            dispatch_deadline_unix=time.time() + ROUTER_TIMEOUT_SECONDS,
            invocation_nonce=uuid.uuid4().hex,
            resume=progress.resume() if progress.token_ids else None,
        )
        try:
            async with contextlib.aclosing(channel) as events:
                async for event in events:
                    yield event
        except (ValueError, WorkerError):
            raise
        except Exception as exc:
            raise ModalResumeError(repr(exc)) from exc

    async def register(self, base_model, record):
        payload = self._record_payload(record)
        generation = getattr(record, "deployment_generation", None)
        if await self._provider(base_model) == "lambda":
            body = {"record": payload, "deployment_generation": generation}
            pool = self.pools[base_model]
            if pool.exclusive:
                key = reserved.affinity_key(record)
                await pool.register_reserved(lambda t: t.call("/register", body), key)
                return
            await pool.each_routable(lambda t: t.call("/register", body))
            return
        await self._modal_engine(base_model).register.remote.aio(payload, generation)

    async def unregister(self, base_model, org_id, model_id, expected_generation=None):
        gpu_for(base_model)
        body = {"org_id": org_id, "model_id": model_id, "expected_generation": expected_generation}
        await self.pools[base_model].each_routable(lambda t: t.call("/unregister", body))
        engine = self._modal_engine(base_model)
        await unregister_active([engine], org_id, model_id, expected_generation)

    def status(self):
        """Operator snapshot (no secrets): per-model replicas, load and controller floor."""
        return {
            "environment": self.environment,
            "revision": self.revision,
            "lambda_control": self.lambda_control,
            "active": self.active,
            "pools": {
                model: {
                    "target": pool.target,
                    "maximum": pool.maximum,
                    "waiters": pool.waiters,
                    "replicas": [
                        {
                            "owner": r.owner,
                            "ready": r.ready,
                            "retiring": r.retiring,
                            "in_flight": r.in_flight,
                            "revision": r.revision[:12],
                            "gpu": r.health.get("configured_gpu"),
                            "affinity_picks": pool.affinity.picks[r.owner],
                            "affinity_spills": pool.affinity.spills[r.owner],
                            "reserved_slot": r.reserved_slot,
                            "provider": r.provider,
                            "site": r.site,
                            "spot_gpu": r.spot_gpu,
                            "bid_usd": r.bid_usd,
                            "shadow": r.shadow,
                        }
                        for r in pool.replicas.values()
                    ],
                }
                for model, pool in self.pools.items()
                if pool.replicas or pool.target or pool.waiters
            },
            "nebius_spot": self._spot_status(),
            "reserved_h100": (
                None if self.reserved is None else self.reserved.status(self.pools[reserved.MODEL])
            ),
        }

    def _spot_status(self):
        if not self._chooser:
            return None
        spot = self.fleet.nebius
        now = time.time()
        return {
            "mode": self.nebius.mode,
            "max_usd": str(self.nebius.max_usd),
            "sites": [site.key for site in self.nebius.sites],
            "blocked_sites": sorted(k for k, until in spot.storm.site_until.items() if until > now),
            "blocked_models": sorted(
                k for k, until in spot.storm.model_until.items() if until > now
            ),
            "preemptions": {k: len(v) for k, v in spot.storm.models.items()},
        }
