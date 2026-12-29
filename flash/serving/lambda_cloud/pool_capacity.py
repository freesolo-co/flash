"""One replica budget shared by Lambda and its scale-to-zero Modal fallback."""

import asyncio
import logging
import math
import time

from flash.serving.app.inference_provider import lambda_models, minimum_for, policy_for
from flash.serving.src.engine.model_config import engine_overrides_for

from .config import NoCapacityError

logger = logging.getLogger(__name__)

# A replacement boots before the old GPU drains. Never start a second handoff
# until the first has completed and the shared pool is back within its budget.
HANDOFF_SURGE = 1
# Routing waits this long for the serialized controller to recheck a pool, well
# under the router's provider-selection timeout. A slower recheck keeps running.
REFRESH_WAIT_SECONDS = 1
# A request keeps a model's demand streak alive this long; a longer gap starts a new streak.
DEMAND_WINDOW_SECONDS = 120
# A Lambda H100 bills by the hour and, once launched, is held through its proxy's idle window
# (LAMBDA_PROXY_SCALEDOWN_SECONDS), so a single request used to buy ~37 minutes of GPU. Launch
# one only for demand that lasts: a streak of at least this long, or more concurrent work than one
# engine holds. Sporadic requests stay on the Modal fallback, which scales down within a minute.
SUSTAINED_DEMAND_SECONDS = 180


def sequence_capacity(model):
    return int(engine_overrides_for(model).get("max_num_seqs", 64))


class BackgroundRefresh:
    """Single-flight controller recheck that routing waits on only briefly.

    The controller serializes VM launches behind the same queue, so a recheck can
    take minutes while Lambda VMs boot. Routing then decides from the allocation
    the controller last published; the recheck still lands for later requests.
    """

    def __init__(self, refresh, *, wait=REFRESH_WAIT_SECONDS, clock=time.monotonic):
        self.refresh, self.wait, self.clock = refresh, wait, clock
        self.tasks = {}

    async def __call__(self, model):
        task = self.tasks.get(model)
        if task is None:
            task = self.tasks[model] = asyncio.create_task(self._run(model))
        await asyncio.wait({task}, timeout=self.wait)  # Never cancels the recheck.

    async def _run(self, model):
        started = self.clock()
        try:
            await self.refresh(model)
        except Exception:
            logger.warning("Capacity recheck failed for %s; routing on last allocation", model)
        finally:
            del self.tasks[model]
        elapsed = self.clock() - started
        if elapsed > self.wait:
            logger.warning("Capacity recheck for %s took %.1fs; routed without it", model, elapsed)


class SharedCapacity:
    def __init__(self, fleet, pools, state, revision, *, clock=time.time, refresh=None):
        self.fleet, self.pools, self.state, self.revision = fleet, pools, state, revision
        self.clock = clock
        self.refresh = refresh

    async def serving_release(self):
        release = await self.state.get("serving_release")
        return release if release is not None else {"revision": None, "retired": []}

    async def activate(self, revision):
        release = await self.serving_release()
        if revision and revision == release["revision"]:
            return  # A new controller must still admit the existing router.
        if not revision or revision != self.revision or revision in release["retired"]:
            raise RuntimeError("Cannot activate a superseded Lambda capacity controller")
        # Do not retire the serving release if configuring its replacement fails.
        await self.reconcile(strict=True, activating=True)
        retired = release["retired"] + ([release["revision"]] if release["revision"] else [])
        # Publish activation and retirement together: an old router cannot
        # reactivate itself after the replacement has taken over.
        await self.state.put("serving_release", {"revision": revision, "retired": retired})

    async def active(self):
        release = await self.serving_release()
        return (
            bool(self.revision and release["revision"]) and self.revision not in release["retired"]
        )

    async def reconcile(self, *, strict=False, activating=False):
        if not activating and not await self.active():
            return
        errors = []
        for model in lambda_models():
            try:
                await self.reconcile_model(model, revision=self.revision if activating else None)
            except Exception as exc:
                errors.append(exc)
                logger.warning(
                    "Capacity reconciliation failed for %s; retrying in one minute", model
                )
        if strict and errors:
            raise ExceptionGroup("Cannot configure shared serving capacity", errors)

    async def serving_ready_count(self, model, revision=None):
        revision = revision or (await self.serving_release())["revision"]
        if not revision:
            return 0
        return await self.fleet.ready_count(model, revision=revision)

    async def _modal_is_cheapest(self, model, running=False):
        check = getattr(self.fleet, "modal_is_cheapest", None)  # only the Spot chooser compares
        if check is None:
            return False
        try:
            return await check(model, running=running)
        except Exception as exc:
            logger.warning("Price comparison for %s failed: %r", model, exc)
            return False

    async def reconcile_model(self, model, *, revision=None):
        revision = revision or (await self.serving_release())["revision"]
        policy = policy_for(model)
        primary, fallback = self.pools(model)
        ready = await self.serving_ready_count(model, revision)
        primary_stats = await primary.health.get_current_stats.aio()
        fallback_stats = await fallback.health.get_current_stats.aio()
        inputs = sum(s.num_running_inputs + s.backlog for s in (primary_stats, fallback_stats))
        # Remember short requests that finish between minute samples, so a
        # zero-floor model still moves to Lambda while requests keep arriving.
        now = self.clock()
        last_request = await self.state.get("demand:" + model)
        recent_demand = last_request is not None and now - last_request < DEMAND_WINDOW_SECONDS
        streak_start = await self.state.get("demand_since:" + model)
        sustained = (
            recent_demand
            and streak_start is not None
            and now - streak_start >= SUSTAINED_DEMAND_SECONDS
        )
        # Ready workers stay while requests keep arriving; a new one needs lasting demand or a
        # burst larger than one engine, so one-off requests never launch a GPU VM.
        burst = inputs > sequence_capacity(model)
        demand = (
            max(int(recent_demand), math.ceil(inputs / sequence_capacity(model)))
            if ready or sustained or burst
            else 0
        )
        # Modal's GPU cheaper per GPU-hour than any VM it could launch: no VM is wanted. Cheaper
        # than the running ones too: traffic moves to Modal and they drain through the handoff
        # below as they go idle.
        block = bool(demand or ready) and await self._modal_is_cheapest(model)
        modal_cheaper = block and bool(ready) and await self._modal_is_cheapest(model, True)
        demand = 0 if block else demand
        serving = 0 if modal_cheaper else ready  # VMs that keep Modal's share down
        desired = min(
            policy.max_capacity,
            max(minimum_for(model, self.fleet.environment), demand),
        )
        # Modal uses unoccupied slots until current-release Lambda workers
        # become healthy, then reduces its ceiling and drains idle GPUs.
        allocated = await self.fleet.allocated_count(model)
        old_allocated = await self.fleet.allocated_count(model, exclude_revision=revision)
        # Draining old releases occupy steady slots. Leave one handoff slot for
        # a new Lambda worker instead of letting fallback consume all headroom.
        # At a completely old/full pool, the surge can serve one fallback until
        # an old worker drains. Never exceed the aggregate allocation budget.
        steady_slots = max(int(serving == 0), policy.max_capacity - old_allocated - serving)
        remaining = max(
            0,
            min(
                steady_slots,
                policy.max_capacity - serving,
                policy.max_capacity + HANDOFF_SURGE - allocated,
            ),
        )
        await fallback.update_autoscaler.aio(
            min_containers=0,
            max_containers=max(1, remaining),
            buffer_containers=0,
            scaledown_window=2 if serving >= desired and serving else 60,
        )
        await self.state.put(model, {"modal_slots": remaining, "modal_cheaper": modal_cheaper})
        await primary.update_autoscaler.aio(
            min_containers=desired, max_containers=policy.max_capacity, buffer_containers=0
        )
        return ready, old_allocated, fallback_stats, desired

    async def before_launch(self, model, revision, allocated):
        release = await self.serving_release()
        if revision != release["revision"] or not await self.active():
            raise NoCapacityError("Lambda pool is not active for this deployment")
        from flash.core.inkling import INKLING_ID

        if model == INKLING_ID:
            # Its demand-driven pool has no Modal counterpart and never surges.
            if allocated:
                raise NoCapacityError("Inkling already has an allocated replica")
            return
        ready, old_allocated, fallback_stats, desired = await self.reconcile_model(model)
        if desired == 0:
            raise NoCapacityError("Model is idle; waiting for new demand before allocating Lambda")
        maximum = policy_for(model).max_capacity
        # Reserve room for requests that can still scale Modal up to its ceiling,
        # as well as old containers that have not finished draining yet.
        routing = await self.state.get(model)
        modal_reserved = max(routing["modal_slots"], fallback_stats.num_total_runners)
        if (
            allocated >= maximum + HANDOFF_SURGE
            or allocated + modal_reserved >= maximum + HANDOFF_SURGE
        ):
            raise NoCapacityError("Waiting for the previous GPU handoff to drain")
        # Draining old workers (healthy or not) consume budget, but only an
        # unready current-release allocation is a second booting replacement.
        if allocated - old_allocated > ready:
            raise NoCapacityError("A Lambda replacement is already starting")

    async def choose(self, model):
        now = self.clock()
        last_request = await self.state.get("demand:" + model)
        if last_request is None or now - last_request >= DEMAND_WINDOW_SECONDS:
            await self.state.put("demand_since:" + model, now)
        await self.state.put("demand:" + model, now)
        ready = await self.serving_ready_count(model)
        routing = await self.state.get(model)
        if routing is None:
            raise RuntimeError("Serving capacity has not been configured")
        if routing["modal_slots"] == 0 and ready < policy_for(model).max_capacity:
            # A healthy pool may have filled every slot at the last minute tick.
            # Recheck the allocation budget before routing to a now-unhealthy
            # primary; the handoff surge may already be occupied, so do not
            # blindly start a fallback GPU. Routing waits on the serialized
            # controller only briefly (BackgroundRefresh); a slow recheck keeps
            # the last published allocation, as the minute tick would.
            if self.refresh is None:
                await self.reconcile_model(model)
            else:
                await self.refresh(model)
            routing = await self.state.get(model)
        if routing["modal_slots"] == 0:
            return "lambda"
        if not ready:
            return "modal"
        if routing.get("modal_cheaper"):
            _, fallback = self.pools(model)
            stats = await fallback.health.get_current_stats.aio()
            if not stats.backlog:  # VMs only take what a backlogged Modal cannot
                return "modal"
        maximum = policy_for(model).max_capacity
        if ready >= maximum:
            return "lambda"  # Queue on the full preferred pool; never boot GPU N+1.
        primary, _ = self.pools(model)
        stats = await primary.health.get_current_stats.aio()
        if stats.backlog or stats.num_running_inputs >= ready * sequence_capacity(model):
            return "modal"
        return "lambda"
