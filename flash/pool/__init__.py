"""Flash Pool: always-warm, multi-tenant LoRA training sessions.

``flash.pool.connect(base_model=..., lora_rank=...)`` opens a session through the control plane
and returns the worker's training client.
"""

from flash.pool.broker import PoolSession, connect, open_session

__all__ = ["PoolSession", "connect", "open_session"]
