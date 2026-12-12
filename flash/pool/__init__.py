"""Flash Pool: an always-warm, multi-tenant LoRA training worker and its session client.

The worker (``python -m flash.pool.worker``) holds one frozen base model on one GPU and trains
many sessions' LoRA adapters on it in lock-step clock cycles; see :mod:`flash.pool.scheduler`.
Clients drive a session with :class:`flash.pool.client.PoolClient` (or the asyncio
:class:`~flash.pool.client.AsyncPoolClient`).
"""

from flash.pool.client import AsyncPoolClient, PoolClient, PoolFuture, PoolRequestError

__all__ = ["AsyncPoolClient", "PoolClient", "PoolFuture", "PoolRequestError"]
