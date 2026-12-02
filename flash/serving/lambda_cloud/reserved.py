"""Explicitly provisioned H100s: CPU proxies never launch or release their VMs.

Eight Lambda H100 workers serve ``Qwen/Qwen3.5-9B-Base`` (``SLOT_MODELS``), one engine each.
No slot is reserved for ``Qwen/Qwen3.8-27B`` since 2026-11-29 (``LARGE_SLOTS`` is empty), so 27B,
like every other hosted model (Qwen3.5-0.8B-Base included), is served by the on-demand Lambda
pool with its Modal GPU fallback. Listing slots in ``LARGE_SLOTS`` makes 27B a preferred model
again (below).

``active(environment)`` is the single switch. Reserved serving is on only in ``main`` and only
when the workers secret exists there. The deploy process decides once by looking the secret
up, and bakes the decision into every image as ``FLASH_RESERVED_H100_ACTIVE`` so that remote
containers (router, proxies, watchdog, fleet controller) follow the same decision.

- On: 9B Base (``MODELS``) is served only by its slots, with no on-demand Lambda allocation
  and no Modal GPU fallback. A model with reserved ``LARGE_SLOTS`` (``PREFERRED_MODELS``, empty
  while no 27B slot is declared) goes to its slots while one is configured and passed its last
  probe, and otherwise keeps its on-demand Lambda pool and Modal fallback, which stay deployed
  (``preferred``).
- Off (secret not created yet, or dev): both use the ordinary on-demand Lambda pool and Modal
  GPU fallback like every other model, and the deploy references no reserved secret.

The workers secret lists exactly the configured workers. Every entry names its model, which
must be its slot's model, so a worker can never be routed requests for another model.

The proxies never launch, renew or terminate instances. ``reserved_acquire`` (scheduled on the
main serving app) launches and qualifies workers for slots the secret does not hold yet; the
operator procedure (switching them on, replacing a worker, retiring the fleet) is
docs/reserved-h100-serving.md.
"""

import asyncio
import json
import os

from .proxy import LambdaEngineProxy
from .transport import WorkerTransport

MODEL = "Qwen/Qwen3.5-9B-Base"
SLOT_COUNT = 5  # 9B Base slots 1..5 since 2026-11-30 (was 1..8; 1..10 before 2026-11-29)
LARGE_MODEL = "Qwen/Qwen3.8-27B"
LARGE_SLOTS = ()  # no reserved 27B slot since 2026-11-29 (was 11, before that 11-12)
SLOT_MODELS = {
    **dict.fromkeys(range(1, SLOT_COUNT + 1), MODEL),
    **dict.fromkeys(LARGE_SLOTS, LARGE_MODEL),
}
# Served only by their slots while reserved serving is on.
MODELS = (MODEL,)
# Served by their slots while one is healthy, else by the on-demand pool and Modal fallback.
# Empty while LARGE_SLOTS is: a model without slots is simply an on-demand model.
PREFERRED_MODELS = tuple(dict.fromkeys(SLOT_MODELS[s] for s in LARGE_SLOTS))
# Fresh names (2026-11-27): the earlier fleets' secrets and health Dicts hold entries for other
# slot layouts (15 x 9B Base, then 5 x 27B + 3 x 0.8B Base) and must never be read as this one.
SECRET_NAME = "flash-reserved-h100-workers-20261127"
# Off since 2026-12-02 (user): every reserved H100 was terminated and its workers secret deleted.
# 9B Base uses the on-demand Lambda pool with Modal fallback; nothing is acquired. Set True (and
# recreate the secret from the acquire Dict) to bring reserved serving back.
ENABLED = False
WORKERS_ENV = "FLASH_RESERVED_H100_WORKERS"
# Deploy-time decision ("1" or "0") baked into images; see ``active``.
ACTIVE_ENV = "FLASH_RESERVED_H100_ACTIVE"
_decisions: dict[str, bool] = {}
REGISTER_TIMEOUT_SECONDS = 10 * 60  # a hung worker must not hold every adapter promotion
POOL_LOG_SECONDS = 60


def model_for(slot):
    try:
        return SLOT_MODELS[slot]
    except KeyError:
        raise ValueError(f"Reserved slot {slot} is not declared") from None


def slots_for(model):
    return tuple(slot for slot, slot_model in SLOT_MODELS.items() if slot_model == model)


def secret_exists(environment):
    """Whether the workers secret exists in ``environment``; only a not-found result is False."""
    import modal  # modal.exception is loaded by the package itself

    try:
        modal.Secret.from_name(SECRET_NAME, environment_name=environment).hydrate()
    except modal.exception.NotFoundError:
        return False
    return True


def active(environment=None):
    """Whether reserved serving is on: main only, and only when its workers secret exists.

    Modal resolves an unset environment to main. A baked ``FLASH_RESERVED_H100_ACTIVE`` wins;
    otherwise (the deploy process) the secret is looked up once and the result logged.
    """
    environment = environment or "main"
    if environment != "main" or not ENABLED:
        return False
    baked = os.environ.get(ACTIVE_ENV, "").strip()
    if baked in {"0", "1"}:
        return baked == "1"
    if environment not in _decisions:
        on = secret_exists(environment)
        _decisions[environment] = on
        print(
            f"reserved H100 serving {'ON' if on else 'OFF'} in {environment}: secret "
            f"{SECRET_NAME} {'found' if on else 'not found'}; "
            + (
                f"{', '.join(MODELS)} served only by reserved slots; "
                f"{', '.join(PREFERRED_MODELS)} prefer theirs"
                if on
                else f"{', '.join((*MODELS, *PREFERRED_MODELS))} use the on-demand Lambda pool"
            ),
            flush=True,
        )
    return _decisions[environment]


def baked_env(environment):
    """The image/secret environment that pins this deploy's decision in remote containers."""
    return {ACTIVE_ENV: "1" if active(environment) else "0"}


def enabled(model, environment):
    """Whether ``model`` is served only by reserved slots in ``environment``."""
    return model in MODELS and active(environment)


def preferred(model, environment):
    """Whether ``model`` goes to its reserved slots while healthy, keeping its on-demand pool."""
    return model in PREFERRED_MODELS and active(environment)


def parse_workers(raw):
    """Validated secret entries: unique declared slots, each naming its slot's model."""
    workers = json.loads(raw)
    if not isinstance(workers, list) or not workers:
        raise ValueError("Reserved fleet must configure at least one slot")
    slots = [w.get("slot") for w in workers]
    if any(type(s) is not int or s not in SLOT_MODELS for s in slots):
        raise ValueError(f"Reserved fleet slots must be integers 1..{len(SLOT_MODELS)}")
    if len(set(slots)) != len(slots):
        raise ValueError("Reserved fleet slots must be unique")
    if len({w["instance_id"] for w in workers}) != len(workers):
        raise ValueError("Reserved fleet instance IDs must be distinct")
    if any(w.get("model") != model_for(w["slot"]) for w in workers):
        raise ValueError("Every reserved worker must name its slot's model")
    return sorted(workers, key=lambda w: w["slot"])


def worker_config(slot, raw):
    worker = next((w for w in parse_workers(raw) if w["slot"] == slot), None)
    if worker is None:
        raise ValueError(f"Reserved slot {slot} is not configured")
    return worker


def identity_ok(health, revision, model):
    return (
        health.get("ok") is True
        and health.get("base_model") == model
        and health.get("deployment_sha") == revision
        and health.get("configured_gpu") == "H100"
    )


class ReservedLambdaEngineProxy(LambdaEngineProxy):
    """CPU proxy bound to one reserved slot's worker, read from the workers secret."""

    reserved_slot = 0

    async def _load(self):
        import os

        model = model_for(self.reserved_slot)
        if self.base_model != model:
            raise ValueError(f"Reserved slot {self.reserved_slot} serves {model}")
        worker = worker_config(self.reserved_slot, os.environ[WORKERS_ENV])
        transport = WorkerTransport(worker["ip"], worker["tls"])
        try:
            async with asyncio.timeout(30):
                health = await transport.call("/health")
            if not identity_ok(health, worker["revision"], model):
                raise RuntimeError("Reserved H100 model, revision, or hardware identity mismatch")
        except BaseException:
            await transport.aclose()
            raise
        self._transport = transport
        self.engine, self._owner, self._health_cache = transport, worker["instance_id"], health
        self._pool_log_task = asyncio.create_task(self._log_pool())

    async def _log_pool(self):
        """One line a minute, so connections leaking in use show long before PoolTimeouts."""
        while True:
            await asyncio.sleep(POOL_LOG_SECONDS)
            try:
                stats = json.dumps(self._transport.pool_stats(), sort_keys=True)
            except Exception as exc:  # observability must never stop the proxy
                stats = f"unavailable ({type(exc).__name__})"
            print(f"reserved slot {self.reserved_slot} worker pool: {stats}", flush=True)

    async def _shutdown(self):
        task = getattr(self, "_pool_log_task", None)
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        transport = getattr(self, "_transport", None)
        if transport is not None:
            await transport.aclose()
