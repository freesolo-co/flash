"""Forward a routed request to an external provider through the backend's internal upstream API.

The backend owns provider adapters and the org's provider secrets; serving only passes through the
caller's ``X-Freesolo-Provider-Key`` to the current provider, never a different candidate
provider. The provider key is never logged.
"""

from typing import Any

import httpx

PROVIDER_KEY_HEADER = "X-Freesolo-Provider-Key"
_UPSTREAM_TIMEOUT = httpx.Timeout(connect=10.0, read=600.0, write=60.0, pool=10.0)


class UpstreamClient:
    def __init__(
        self, backend_url: str, internal_key: str, *, client: httpx.AsyncClient | None = None
    ) -> None:
        self._url = f"{backend_url.rstrip('/')}/api/routing/internal/upstream"
        self._client = client or httpx.AsyncClient(timeout=_UPSTREAM_TIMEOUT)
        self._internal_key = internal_key

    async def send(
        self,
        *,
        org_id: str,
        provider: str,
        body: dict[str, Any],
        stream: bool,
        provider_key: str | None,
    ) -> httpx.Response:
        """POST to the backend; a streamed response must be closed by the caller."""
        headers = {"Authorization": f"Bearer {self._internal_key}"}
        if provider_key:
            headers[PROVIDER_KEY_HEADER] = provider_key
        request = self._client.build_request(
            "POST",
            self._url,
            json={"org_id": org_id, "provider": provider, "body": body, "stream": stream},
            headers=headers,
        )
        return await self._client.send(request, stream=stream)

    async def aclose(self) -> None:
        await self._client.aclose()
