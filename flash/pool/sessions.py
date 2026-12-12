"""Session creation: spec validation and a tenant's initial (or restored) state."""

from __future__ import annotations

import asyncio
import re
import tempfile

from flash.custom.types import integer
from flash.pool.optim import OPTIMIZERS, build_optimizer

_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}")


def validate_spec(spec, engine):
    from flash.pool.scheduler import PoolError

    allowed = {"session_id", "org_id", "base_model", "lora_rank", "optimizer", "seed", "init_from"}
    if not isinstance(spec, dict) or set(spec) - allowed:
        raise PoolError(400, f"session spec accepts only {sorted(allowed)}")
    try:
        for key in ("session_id", "org_id"):
            if not isinstance(spec.get(key), str) or not _ID.fullmatch(spec[key]):
                raise ValueError(f"{key} must be 1-128 letters, digits, '_', '.', ':' or '-'")
        if spec.get("base_model") != engine.model_id:
            raise ValueError(f"this worker serves base_model {engine.model_id!r}")
        rank = integer(spec.get("lora_rank", 32), "lora_rank", 1, engine.max_lora_rank)
        optimizer = spec.get("optimizer", "adamw")
        if optimizer not in OPTIMIZERS:
            raise ValueError(f"optimizer must be one of {sorted(OPTIMIZERS)}")
        seed = integer(spec.get("seed", 0), "seed", 0, 2**63 - 1)
        init_from = spec.get("init_from")
        if init_from is not None and (not isinstance(init_from, str) or len(init_from) > 2048):
            raise ValueError("init_from must be a checkpoint URI")
    except ValueError as error:
        raise PoolError(400, str(error)) from None
    return {
        "session_id": spec["session_id"],
        "org_id": spec["org_id"],
        "base_model": engine.model_id,
        "lora_rank": rank,
        "optimizer": optimizer,
        "seed": seed,
        "init_from": init_from,
    }


async def build_tenant(scheduler, spec):
    """A new tenant on the GPU: fresh PEFT-style init from its seed, or a restored checkpoint."""
    from flash.pool import checkpoints
    from flash.pool.scheduler import PoolError

    engine = scheduler.engine
    workspace = None
    source = None
    try:
        if spec["init_from"]:
            workspace = tempfile.TemporaryDirectory(prefix="flash-pool-init-", dir=engine.workdir)
            try:
                source = await asyncio.to_thread(
                    checkpoints.fetch,
                    spec["init_from"],
                    workspace.name,
                    engine.workdir / "checkpoints",
                )
            except ValueError as error:
                raise PoolError(400, str(error)) from None

        def make():
            import torch

            from flash.pool.tenant import CPU, Tenant

            generator = torch.Generator().manual_seed(spec["seed"])
            rank = spec["lora_rank"]
            adapter = engine.registry.new_adapter(rank, 2 * rank, generator, device="cpu")
            tenant = Tenant(
                session_id=spec["session_id"],
                org_id=spec["org_id"],
                lora_rank=rank,
                lora_alpha=float(2 * rank),
                optimizer_name=spec["optimizer"],
                seed=spec["seed"],
                adapter=adapter,
                optimizer=build_optimizer(spec["optimizer"], adapter.parameters()),
                generator=generator,
                location=CPU,
            )
            if not scheduler.pager.fits(tenant):
                raise PoolError(507, "session adapter exceeds this worker's GPU adapter budget")
            if source is not None:
                try:
                    metadata = checkpoints.restore(engine, tenant, source)
                except ValueError as error:
                    raise PoolError(400, str(error)) from None
                step = metadata.get("step")
                tenant.step = step if isinstance(step, int) and step >= 0 else 0
            scheduler.pager.admit([tenant], [*scheduler.all_tenants(), tenant])
            return tenant

        return await scheduler.run_compute(make)
    finally:
        if workspace is not None:
            workspace.cleanup()
