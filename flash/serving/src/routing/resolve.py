"""Resolve ``router/<slug>`` through the backend for each routed request.

A slug can be reassigned to a different provider between requests. Serving must not reuse
an earlier lookup (even one still in flight) for a new prompt or per-call credential.
"""

import asyncio
import logging
import time
from typing import Any

import httpx
from fastapi import HTTPException, status

from flash.serving.src.routing.config import RouterConfig

logger = logging.getLogger(__name__)
_RESOLVE_TIMEOUT_SECONDS = 5.0
_MAX_ENTRIES = 4096


class RouterResolver:
    def __init__(
        self,
        backend_url: str,
        internal_key: str,
        *,
        client: httpx.AsyncClient | None = None,
        ttl_seconds: float = 0.0,
        clock: Any = time.monotonic,
    ) -> None:
        self._url = f"{backend_url.rstrip('/')}/api/routing/internal/resolve"
        self._client = client or httpx.AsyncClient(timeout=_RESOLVE_TIMEOUT_SECONDS)
        self._headers = {"Authorization": f"Bearer {internal_key}"}
        self._ttl = ttl_seconds
        self._clock = clock
        self._cache: dict[tuple[str, str], tuple[float, RouterConfig | None]] = {}
        self._inflight: dict[tuple[str, str], asyncio.Task[RouterConfig | None]] = {}

    async def resolve(self, org_id: str, slug: str) -> RouterConfig | None:
        if self._ttl <= 0:
            return await self._fetch(org_id, slug)

        # Caching and coalescing are opt-in only, never used by serving.
        key = (org_id, slug)
        cached = self._cache.get(key)
        if cached is not None and cached[0] > self._clock():
            return cached[1]
        task = self._inflight.get(key)
        if task is None:
            self._cache.pop(key, None)
            task = asyncio.ensure_future(self._fetch_and_cache(key))
            self._inflight[key] = task
            task.add_done_callback(lambda _: self._inflight.pop(key, None))
        return await asyncio.shield(task)

    async def _fetch_and_cache(self, key: tuple[str, str]) -> RouterConfig | None:
        config = await self._fetch(*key)
        self._cache[key] = (self._clock() + self._ttl, config)
        if len(self._cache) > _MAX_ENTRIES:
            oldest = sorted(self._cache, key=lambda k: self._cache[k][0])
            for expired in oldest[: len(self._cache) - _MAX_ENTRIES]:
                self._cache.pop(expired, None)
        return config

    async def _fetch(self, org_id: str, slug: str) -> RouterConfig | None:
        try:
            response = await self._client.post(
                self._url, json={"org_id": org_id, "slug": slug}, headers=self._headers
            )
            if response.status_code == 404:
                return None
            response.raise_for_status()
            config = RouterConfig.from_json(response.json(), org_id=org_id)
            if config.slug != slug:
                raise ValueError("resolve returned a different router")
        except Exception as exc:
            logger.warning("router_resolve_failed slug=%s kind=%s", slug, type(exc).__name__)
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                "router configuration is unavailable",
                headers={"Retry-After": "1"},
            ) from exc
        return config

    async def aclose(self) -> None:
        for task in list(self._inflight.values()):
            task.cancel()
        await self._client.aclose()
