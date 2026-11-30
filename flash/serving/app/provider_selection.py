"""Pick a backend before dispatch, never retry a generation on another provider."""

import asyncio
import logging
import time

logger = logging.getLogger(__name__)

PROVIDERS = frozenset({"lambda", "modal"})
# With no earlier decision, use the scale-to-zero Modal fallback. Its autoscaler
# ceiling (at least one GPU, set by the capacity controller) still bounds it,
# while "lambda" with no ready worker would queue the request behind a VM boot.
DEFAULT_PROVIDER = "modal"
FRESH_SECONDS = 1
TIMEOUT_SECONDS = 5
# Requests arriving this soon after a refresh starts wait for it (the normal,
# fast path then routes on the fresh choice); later ones keep the stale choice.
REVALIDATE_SECONDS = 2
LOG_EVERY_SECONDS = 60


class ProviderSelection:
    """Per-model provider choice that never fails or queues a request on the decision.

    A fresh choice is reused for one second. After that one refresh runs per model;
    requests wait for it only within REVALIDATE_SECONDS of its start and otherwise
    keep the previous choice. A slow or failing decision keeps the last choice (or
    DEFAULT_PROVIDER before the first one) and is logged once per model per minute.
    """

    def __init__(
        self,
        capacity,
        *,
        clock=time.monotonic,
        timeout=TIMEOUT_SECONDS,
        revalidate=REVALIDATE_SECONDS,
    ):
        self.capacity = capacity
        self.clock = clock
        self.timeout = timeout
        self.revalidate = revalidate
        self._choices = {}
        self._refreshing = {}
        self._logged = {}

    async def choose(self, model):
        choice, expires = self._choices.get(model, (None, 0))
        if self.clock() < expires:
            return choice
        loop = asyncio.get_running_loop()
        if model not in self._refreshing:
            task = asyncio.create_task(self._refresh(model))
            self._refreshing[model] = task, loop.time()
        task, started = self._refreshing[model]
        # A first decision waits for the refresh, which its own timeout bounds.
        wait = self.revalidate if choice is not None else self.timeout
        remaining = started + wait - loop.time()
        if remaining > 0:
            await asyncio.wait({task}, timeout=remaining)  # Never cancels the refresh.
        return self._choices.get(model, (choice or DEFAULT_PROVIDER, 0))[0]

    async def _refresh(self, model):
        try:
            async with asyncio.timeout(self.timeout):
                choice = await self.capacity(model)
            if choice not in PROVIDERS:
                raise RuntimeError(f"Invalid serving provider choice {choice!r}")
        except Exception as exc:
            choice = self._choices.get(model, (DEFAULT_PROVIDER, 0))[0]
            self._log_failure(model, choice, exc)
        finally:
            self._refreshing.pop(model, None)
        # A failure retries after the same freshness window instead of on every request.
        self._choices[model] = choice, self.clock() + FRESH_SECONDS

    def _log_failure(self, model, choice, exc):
        now = self.clock()
        if now < self._logged.get(model, -LOG_EVERY_SECONDS) + LOG_EVERY_SECONDS:
            return
        self._logged[model] = now
        logger.warning(
            "Provider selection for %s failed (%s: %s); routing to %s",
            model,
            type(exc).__name__,
            exc,
            choice,
        )


async def unregister_active(engines, org_id, model_id, expected_generation):
    """Evict an adapter from both live pools without booting an idle GPU."""
    for engine in engines:
        stats = await engine.health.get_current_stats.aio()
        if any((stats.num_total_runners, stats.num_running_inputs, stats.backlog)):
            await engine.unregister.remote.aio(org_id, model_id, expected_generation)


def bind_lambda_control():
    """Keep request routing independent of the serialized VM mutation queue."""
    import modal

    from flash.serving.lambda_cloud.config import APP_NAME

    fleet = modal.Cls.from_name(APP_NAME, "LambdaFleet")()
    chooser = modal.Function.from_name(APP_NAME, "choose_provider")
    return fleet, ProviderSelection(chooser.remote.aio)
