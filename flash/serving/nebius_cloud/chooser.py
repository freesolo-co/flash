"""One fleet surface over Lambda on-demand and Nebius Spot workers (docs/nebius-spot-serving.md §1).

``FleetChooser`` stands in for ``lambda_cloud.fleet.Fleet`` wherever the host, ``LambdaPool`` and
``SharedCapacity`` use one: counts are summed over both providers, a launch tries the provider
with the cheapest current USD per GPU-hour for the model first and the other on
``NoCapacityError``, and every other call goes to the fleet that holds the owner's lease. Each provider has its own lock, so a slow Nebius create (up to 300 s) never holds up Lambda
launches, releases or the capacity controller.
"""

import asyncio
import logging
import time
from decimal import Decimal

from flash.core.inkling import INKLING_ID
from flash.serving.app.inference_provider import capacity_for, modal_gpus_for
from flash.serving.lambda_cloud.config import NoCapacityError

logger = logging.getLogger(__name__)

PROVIDERS = ("nebius", "lambda")
QUOTE_SECONDS = 60  # price quotes are reused this long (the capacity controller asks every tick)
MODAL_CATALOG_GPU = {"A10G": "A10", "A100-80GB": "A100 SXM"}


def modal_quote(model):
    """USD per GPU-hour of the cheapest GPU class ``model``'s Modal engine runs on (list price)."""
    from flash.providers.core.base import get_gpu_info

    return min(
        Decimal(str(get_gpu_info(MODAL_CATALOG_GPU.get(gpu, gpu)).hourly_usd))
        for gpu in modal_gpus_for(model)
    )


class CombinedLedger:
    """Read view over both lease tables (``VmEnginePool._adopt`` iterates it)."""

    def __init__(self, fleets):
        self.fleets = fleets

    async def get(self, owner):
        for provider, fleet in self.fleets.items():
            record = await fleet.ledger.get(owner)
            if record is not None:
                return {**record, "provider": provider}
        return None

    async def items(self):
        for provider, fleet in self.fleets.items():
            async for owner, record in fleet.ledger.items():
                yield owner, {**record, "provider": provider}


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
        self._quotes = {}  # model -> (monotonic time, {provider: USD per GPU-hour or None})
        # Set by the host: raises once this process no longer controls the fleet. Checked again
        # inside each provider lock, since control can move on while a mutation waits for one.
        self.fence = lambda name: None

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
        if model == INKLING_ID:
            return ("nebius",) if self.spot_serves(model) else ()
        return PROVIDERS if self.spot_serves(model) else ("lambda",)

    async def quotes(self, model):
        """``{provider: USD per GPU-hour, None (no capacity) or an exception (lookup failed)}``
        for the providers ``model`` may launch on."""
        providers = self.providers_for(model)
        cached = self._quotes.get(model)
        if (
            cached
            and time.monotonic() - cached[0] < QUOTE_SECONDS
            and set(cached[1]) == set(providers)
        ):
            return cached[1]
        quotes = {}
        for name in providers:
            try:
                quotes[name] = await self.fleets[name].quote(model)
            except Exception as exc:
                logger.warning("%s price quote for %s failed: %r", name, model, exc)
                quotes[name] = exc
        self._quotes[model] = (time.monotonic(), quotes)
        return quotes

    async def cheapest_first(self, model):
        """The providers ``model`` may launch on, by current USD per GPU-hour (Spot on a tie;
        a provider without a price goes last)."""
        quotes = {
            n: q if isinstance(q, Decimal) else None for n, q in (await self.quotes(model)).items()
        }
        return sorted(quotes, key=lambda n: (quotes[n] is None, quotes[n] or 0))

    async def modal_is_cheapest(self, model, *, running=False):
        """Whether ``model``'s Modal engine GPU costs less per GPU-hour than any VM it could
        launch now (then no VM is launched) and, with ``running``, than every worker it already
        runs (then those drain to Modal). Raises when a price lookup failed, so the caller
        keeps its VM decision."""
        if model == INKLING_ID:
            return False  # No Modal engine for native Inkling, even during Spot shortages.
        prices = list((await self.quotes(model)).values())
        if running:
            for fleet in self.fleets.values():
                try:
                    prices.append(await fleet.running_price(model))
                except Exception as exc:
                    prices.append(exc)
        failed = [q for q in prices if isinstance(q, Exception)]
        if failed:
            raise RuntimeError(f"price comparison incomplete: {failed[0]!r}")
        vm = [q for q in prices if q is not None]
        return not vm or modal_quote(model) < min(vm)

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
        maximum = 1 if model == INKLING_ID else capacity_for(model, "lambda")[1] + int(surge)
        if occupied >= maximum:
            raise NoCapacityError("model/release replica limit reached; pending cleanup")

    async def launch(self, owner, model, user_data, revision, *, rebalance=False):
        """Launch through the cheapest provider with capacity.

        ``user_data(site)`` renders the worker's cloud-init (``site`` None for Lambda). A
        ``rebalance`` launch is Spot only, only while Spot is the cheaper, and may surge one
        worker over the limit while it replaces a Lambda worker.
        """
        provider, fleet = await self._fleet_of(owner)
        if model == INKLING_ID and (provider == "lambda" or not self.spot_serves(model)):
            raise NoCapacityError("Inkling requires Nebius Spot capacity")
        if provider is not None:  # an earlier (possibly ambiguous) launch: never a second VM
            async with self.locks[provider]:
                self.fence("launch")
                result = await fleet.launch(owner, model, user_data, revision, checked=True)
            return {**result, "provider": provider}
        async with self.capacity_lock:
            await self._check_capacity(model, revision, surge=rebalance)
        order = await self.cheapest_first(model)
        if rebalance and order[:1] != ["nebius"]:
            raise NoCapacityError("Spot is not cheaper than Lambda for this model now")
        failure, refused = None, set()
        for name in order[:1] if rebalance else order:
            # Never dearer than the next option still open: an untried provider or Modal's GPU.
            # Native Inkling has no alternative provider. Nebius enforces its configured cap.
            below = None if model == INKLING_ID else await self._next_price(model, {name, *refused})
            quote = (await self.quotes(model)).get(name)
            if name == "lambda" and isinstance(quote, Decimal) and quote >= below:
                failure = NoCapacityError(f"Lambda ${quote}/h is not below ${below}/h")
                refused.add(name)
                continue
            async with self.locks[name]:
                self.fence("launch")
                try:
                    result = await self.fleets[name].launch(
                        owner, model, user_data, revision, checked=True, below=below
                    )
                except NoCapacityError as exc:
                    failure = exc
                    refused.add(name)
                    continue
            return {**result, "provider": name}
        raise failure or NoCapacityError("no serving provider has capacity")

    async def _next_price(self, model, excluded):
        """The cheapest option for ``model`` outside ``excluded``: another VM provider's quote
        or its Modal engine GPU."""
        others = [
            q
            for n, q in (await self.quotes(model)).items()
            if n not in excluded and isinstance(q, Decimal)
        ]
        return min([modal_quote(model), *others])

    async def record(self, owner):
        return await self.ledger.get(owner)

    async def inspect(self, owner):
        return await (await self._fleet_of(owner))[1].inspect(owner)

    async def heartbeat(self, owner, health=None):
        await (await self._fleet_of(owner))[1].heartbeat(owner, health)

    async def release(self, owner):
        provider, fleet = await self._fleet_of(owner)
        async with self.locks[provider or "lambda"]:
            self.fence("release")
            await fleet.release(owner)

    async def reap(self):
        """Every provider each time: one provider's failure never blocks the other's cleanup."""
        count = 0
        for provider, fleet in self.fleets.items():
            async with self.locks[provider]:
                self.fence("reap")
                try:
                    count += (await fleet.reap()).get("expired_owners", 0)
                except Exception:
                    logger.exception("%s reap failed", provider)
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
