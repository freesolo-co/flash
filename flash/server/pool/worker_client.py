"""The plane's admin client for one pool worker (the worker's ``/v1/pool`` API).

Admin calls carry the worker's admin token. A worker with a pinned certificate is trusted by that
certificate alone (no public CA, no hostname), exactly as clients pin it.
"""

from __future__ import annotations

from typing import Any

import httpx

from flash.server.pool.tokens import admin_token

DEFAULT_TIMEOUT_S = 10.0
# Deleting a session asks the worker to save a checkpoint first, which takes longer than a read.
SAVE_TIMEOUT_S = 180.0


class WorkerError(Exception):
    """A failed worker call. ``status`` is the HTTP status, or 0 when the worker was unreachable."""

    def __init__(self, status: int, detail: str) -> None:
        super().__init__(f"pool worker error {status}: {detail}")
        self.status = status
        self.detail = detail

    @property
    def unreachable(self) -> bool:
        return self.status == 0 or self.status >= 500


def _verify(tls_cert: str | None):
    if not tls_cert:
        return True
    from flash.custom.client import pinned_context

    return pinned_context(tls_cert)


class WorkerClient:
    def __init__(
        self,
        worker_id: str,
        url: str,
        *,
        tls_cert: str | None = None,
        timeout: float = DEFAULT_TIMEOUT_S,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.worker_id = worker_id
        self.url = url.rstrip("/")
        self.tls_cert = tls_cert
        self.timeout = timeout
        self._transport = transport

    @classmethod
    def for_row(cls, row: dict, **kwargs) -> WorkerClient:
        return cls(row["worker_id"], row["url"], tls_cert=row.get("tls_cert"), **kwargs)

    def _call(
        self,
        method: str,
        path: str,
        *,
        body: dict | None = None,
        params: dict | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        headers = {"Authorization": f"Bearer {admin_token(self.worker_id)}"}
        try:
            with httpx.Client(
                base_url=self.url,
                verify=_verify(self.tls_cert),
                timeout=timeout or self.timeout,
                transport=self._transport,
            ) as client:
                response = client.request(method, path, json=body, params=params, headers=headers)
        except httpx.HTTPError as exc:
            raise WorkerError(0, f"{type(exc).__name__}: {exc}") from None
        if response.status_code >= 400:
            raise WorkerError(response.status_code, response.text[:500])
        try:
            payload = response.json() if response.content else {}
        except ValueError:
            raise WorkerError(502, "worker returned a non-JSON body") from None
        if not isinstance(payload, dict):
            raise WorkerError(502, "worker returned a non-object body")
        return payload

    def create_session(
        self,
        *,
        session_id: str,
        org_id: str,
        base_model: str,
        lora_rank: int,
        optimizer: str,
        seed: int | None,
        init_from: str | None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "session_id": session_id,
            "org_id": org_id,
            "base_model": base_model,
            "lora_rank": lora_rank,
            "optimizer": optimizer,
            "seed": seed,
        }
        if init_from:
            body["init_from"] = init_from
        # Loading a checkpoint into a fresh LoRA slot can take a while on a migration.
        return self._call("POST", "/v1/pool/sessions", body=body, timeout=SAVE_TIMEOUT_S)

    def delete_session(self, session_id: str, *, save: bool) -> dict[str, Any]:
        return self._call(
            "DELETE",
            f"/v1/pool/sessions/{session_id}",
            body={"save": save},
            timeout=SAVE_TIMEOUT_S if save else None,
        )

    def health(self) -> dict[str, Any]:
        return self._call("GET", "/v1/pool/health")

    def usage(self, after: str | None) -> dict[str, Any]:
        params = {"after": after} if after else None
        return self._call("GET", "/v1/pool/usage", params=params)


def checkpoint_of(response: dict[str, Any]) -> str | None:
    """The saved checkpoint a worker's delete/save response names, if any."""
    for key in ("checkpoint", "checkpoint_path", "path", "saved"):
        value = response.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, dict):
            nested = value.get("path") or value.get("uri")
            if isinstance(nested, str) and nested.strip():
                return nested.strip()
    return None
