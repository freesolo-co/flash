"""One fleet surface over Lambda on-demand and Nebius Spot workers (docs/nebius-spot-serving.md §1).

``FleetChooser`` stands in for ``lambda_cloud.fleet.Fleet`` wherever the host, ``LambdaPool`` and
``SharedCapacity`` use one: counts are summed over both providers, a launch tries Nebius Spot first
and Lambda on ``NoCapacityError``, and every other call goes to the fleet that holds the owner's
lease. Each provider has its own lock, so a slow Nebius create (up to 300 s) never holds up Lambda
launches, releases or the capacity controller.
"""

import asyncio

from flash.serving.app.inference_provider import capacity_for
from flash.serving.lambda_cloud.config import NoCapacityError

PROVIDERS = ("nebius", "lambda")


class CombinedLedger:
    """Read view over both lease tables (``VmEnginePool._adopt`` iterates it)."""

    def __init__(self, fleets):
        self.fleets = fleets

    async def get(self, owner):
        for provider, fleet in self.fleets.items():
            record = await fleet.ledger.get(owner)
            if record is not None:
                return {"provider": provider, **record}
        return None

    async def items(self):
        for provider, fleet in self.fleets.items():
            async for owner, record in fleet.ledger.items():
                yield owner, {"provider": provider, **record}


class FleetChooser:
    def __init__(self, lambda_fleet, nebius_fleet, settings, *, capacity_lock=None):
        if lambda_fleet.environment != nebius_fleet.environment:
            raise ValueError("fleets must serve the same environment")
        self.environment = lambda_fleet.environment
        self.fleets = {"nebius": nebius_fleet, "lambda": lambda_fleet}
        self.settings = settings
        self.ledger = CombinedLedger(self.fleets)
        self.locks = {provider: asyncio.Lock() for provider in self.fleets}
        # Serializes the shared capacity check with the host's capacity controller.
        self.capacity_lock = capacity_lock or asyncio.Lock()
        self._shared_capacity = None

    @property
    def api(self):
        return self.fleets["lambda"].api  # reserved H100 slots are Lambda VMs

    @property
    def nebius(self):
        return self.fleets["nebius"]

    @property
    def shared_capacity(self):
        return self._shared_capacity

    @shared_capacity.setter
    def shared_capacity(self, value):
        self._shared_capacity = value
        for fleet in self.fleets.values():
            fleet.shared_capacity = value

    def spot_serves(self, model):
        """Whether ``serve`` mode may launch Spot workers for ``model`` right now."""
        return (
            self.settings.mode == "serve"
            and self.settings.serves(model)
            and not self.nebius.storm.model_blocked(model)
        )

    def providers_for(self, model):
        return PROVIDERS if self.spot_serves(model) else ("lambda",)

    async def provider_of(self, owner):
        for provider, fleet in self.fleets.items():
            if await fleet.ledger.get(owner) is not None:
                return provider
        return None

    async def _fleet_of(self, owner):
        provider = await self.provider_of(owner)
        return provider, self.fleets[provider or "lambda"]

    async def _check_capacity(self, model, revision, *, surge=False):
        """``surge``: a Spot rebalance may run one worker over the steady-state limit, because it
        replaces a Lambda worker that is drained as soon as the Spot worker is ready."""
        allocated = occupied = 0
        for fleet in self.fleets.values():
            a, o = await fleet.allocations(model, revision)
            allocated, occupied = allocated + a, occupied + o
        if self._shared_capacity is not None:
            await self._shared_capacity.before_launch(model, revision, allocated)
        if occupied >= capacity_for(model, "lambda")[1] + (1 if surge else 0):
            raise NoCapacityError("model/release replica limit reached; pending cleanup")

    async def launch(
        self, owner, model, bootstrap, revision, *, providers=None, shadow=False, rebalance=False
    ):
        """Launch through the first provider with capacity.

        ``bootstrap(provider, site)`` renders the worker's cloud-init; ``providers`` restricts the
        order (a rebalance or shadow launch is Nebius only); a shadow worker skips the shared
        capacity check and is never counted or routed; a ``rebalance`` launch (Nebius only) may
        surge one worker over the limit while it replaces a Lambda worker.
        """
        provider, fleet = await self._fleet_of(owner)
        if provider is not None:  # an earlier (possibly ambiguous) launch: never a second VM
            async with self.locks[provider]:
                result = await fleet.launch(
                    owner, model, _renderer(bootstrap, provider), revision, checked=True
                )
            return {**result, "provider": provider}
        order = tuple(providers or self.providers_for(model))
        if shadow:
            order = ("nebius",)
        else:
            async with self.capacity_lock:
                await self._check_capacity(model, revision, surge=rebalance)
        failure = None
        for name in order:
            async with self.locks[name]:
                try:
                    kwargs = {"shadow": True} if shadow else {}
                    result = await self.fleets[name].launch(
                        owner, model, _renderer(bootstrap, name), revision, checked=True, **kwargs
                    )
                except NoCapacityError as exc:
                    failure = exc
                    continue
            return {**result, "provider": name}
        raise failure or NoCapacityError("no serving provider has capacity")

    async def record(self, owner):
        return await self.ledger.get(owner)

    async def inspect(self, owner):
        return await (await self._fleet_of(owner))[1].inspect(owner)

    async def heartbeat(self, owner, health=None):
        await (await self._fleet_of(owner))[1].heartbeat(owner, health)

    async def release(self, owner):
        provider, fleet = await self._fleet_of(owner)
        async with self.locks[provider or "lambda"]:
            await fleet.release(owner)

    async def reap(self):
        count = 0
        for provider, fleet in self.fleets.items():
            async with self.locks[provider]:
                count += (await fleet.reap()).get("expired_owners", 0)
        return {"expired_owners": count}

    async def allocated_count(self, model, *, exclude_revision=None):
        return sum(
            [
                await fleet.allocated_count(model, exclude_revision=exclude_revision)
                for fleet in self.fleets.values()
            ]
        )

    async def ready_count(self, model, *, revision=None):
        return sum(
            [await fleet.ready_count(model, revision=revision) for fleet in self.fleets.values()]
        )


def _renderer(bootstrap, provider):
    """The fleet-facing cloud-init: a string (Lambda) or ``site -> str`` (Nebius)."""
    if not callable(bootstrap):
        return bootstrap
    if provider == "lambda":
        return bootstrap("lambda", None)
    return lambda site: bootstrap("nebius", site)
