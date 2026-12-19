"""The backend clients a serving app needs to answer ``router/<slug>`` requests."""

import asyncio
import contextlib
from dataclasses import dataclass
from typing import Any

from flash.serving.src.routing.request_log import RouterRequestLog
from flash.serving.src.routing.resolve import RouterResolver
from flash.serving.src.routing.upstream import UpstreamClient


@dataclass
class RoutingServices:
    resolver: RouterResolver
    upstream: UpstreamClient
    request_log: RouterRequestLog

    async def aclose(self) -> None:
        for owner in (self.request_log, self.resolver, self.upstream):
            with contextlib.suppress(Exception):
                await asyncio.wait_for(owner.aclose(), timeout=10.0)


def build_routing_services(settings: Any) -> RoutingServices | None:
    """Wire routing against the platform backend, or None when the backend is not configured."""
    base = (getattr(settings, "backend_url", "") or "").rstrip("/")
    key = getattr(settings, "internal_key", None)
    if not base or not key:
        return None
    return RoutingServices(
        resolver=RouterResolver(base, key),
        upstream=UpstreamClient(base, key),
        request_log=RouterRequestLog(base, key),
    )
