"""Control-plane side of the Nebius Spot base-model weight cache (host side: ``weight_cache_host``).

A site (account + region) with ``weight_cache_filesystem_id`` attaches that shared filesystem to
each Spot VM it creates, and the VM's launcher stages the run's base weights there while the worker
image pulls. Only trusted catalog models (public weights) ever land on the shared cross-tenant
filesystem, and only when the run carries the managed weight cache (``FLASH_WEIGHT_CACHE_DIR``;
``FLASH_WEIGHT_CACHE_DISABLED=1`` and a cacheless retry both drop it).

Unlike Modal's volume, this cache never constrains placement (a site without a filesystem simply
runs uncached) and every failure falls back to the worker's own download inside the VM, so
``SpotProvider.supports_weight_cache`` stays False: that flag arms retry_decision's "drop the cache
and retry cacheless" path for capacity and poll errors, which here would fix nothing and would
only turn one transient poll error into a cache-less remainder of the run.
"""

from flash.providers.nebius.config import weight_cache_sites


def configured() -> bool:
    """Whether any configured site has a weight-cache filesystem."""
    return bool(weight_cache_sites())


def plan(spec, payload):
    """``{"model", "revision"}`` to stage for this attempt, or None to run uncached."""
    from flash.core.catalog import MODELS

    if not (payload.get("env") or {}).get("FLASH_WEIGHT_CACHE_DIR"):
        return None
    if spec.model not in MODELS:
        return None
    return {"model": spec.model, "revision": spec.model_revision or ""}
