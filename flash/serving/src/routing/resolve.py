"""Resolve ``router/<slug>`` through the backend for each routed request.

A slug can be reassigned to a different provider between requests. Serving must not reuse
an earlier lookup (even one still in flight) for a new prompt or per-call credential.
"""

import logging

import httpx
from fastapi import HTTPException, status

from flash.serving.src.routing.config import RouterConfig

logger = logging.getLogger(__name__)
_RESOLVE_TIMEOUT_SECONDS = 5.0


class RouterResolver:
    def __init__(
        self,
        backend_url: str,
        internal_key: str,
        *,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._url = f"{backend_url.rstrip('/')}/api/routing/internal/resolve"
        self._client = client or httpx.AsyncClient(timeout=_RESOLVE_TIMEOUT_SECONDS)
        self._headers = {"Authorization": f"Bearer {internal_key}"}

    async def resolve(self, org_id: str, slug: str) -> RouterConfig | None:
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
        await self._client.aclose()
