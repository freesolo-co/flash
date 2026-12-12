"""Open a Flash Pool session through the control plane and hand back a worker client.

``flash.pool.connect(base_model=..., lora_rank=...)`` asks the plane for a session on a warm
worker (waiting out a cold start: the plane answers 503 + ``retry_after`` while it scales a pool up
from zero), then returns the worker's training client built from ``{url, token, session_id}``. The
client classes live with the worker; they are imported lazily, and without them a ``PoolSession``
(enough to drive the documented ``/v1/pool/ops`` API directly) comes back instead.

Pure standard library, like the rest of the client.
"""

from __future__ import annotations

import importlib
import inspect
import json
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from flash._internal.http import _urlopen_no_redirect
from flash.client.http import ApiClient, ApiError, ClientError, client_from_config

DEFAULT_WAIT_SECONDS = 900.0
# Where the worker's client classes are looked up, in order; the first importable one wins.
WORKER_CLIENTS = (
    ("flash.pool.client", "TrainingClient"),
    ("flash.pool.client", "PoolClient"),
    ("flash.pool.training_client", "TrainingClient"),
)


class PoolOperationError(ClientError):
    """A pool operation the worker reported as failed."""


def _api(api: ApiClient | None) -> ApiClient:
    return api if api is not None else client_from_config()


def list_models(api: ApiClient | None = None) -> list[dict]:
    return _api(api)._request("GET", "/v1/pool/models", require={"models": list})["models"]


def list_sessions(api: ApiClient | None = None, *, include_closed: bool = False) -> list[dict]:
    path = "/v1/pool/sessions" + ("?all=true" if include_closed else "")
    return _api(api)._request("GET", path, require={"sessions": list})["sessions"]


def close_session(session_id: str, *, save: bool = True, api: ApiClient | None = None) -> dict:
    path = f"/v1/pool/sessions/{session_id}?save={'true' if save else 'false'}"
    return _api(api)._request("DELETE", path, timeout=300)


@dataclass
class PoolSession:
    """One pool session: its current worker address and token, plus a minimal ops client."""

    session_id: str
    url: str
    token: str
    base_model: str
    tls_cert: str | None = None
    expires_at: float | None = None
    api: ApiClient | None = field(default=None, repr=False)
    _seq: int = field(default=0, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @classmethod
    def from_response(cls, payload: dict, api: ApiClient | None) -> PoolSession:
        return cls(
            session_id=payload["session_id"],
            url=str(payload.get("url") or ""),
            token=str(payload.get("token") or ""),
            base_model=str(payload.get("base_model") or ""),
            tls_cert=payload.get("tls_cert"),
            expires_at=payload.get("expires_at"),
            api=api,
        )

    # --- control plane -------------------------------------------------------------------------

    def refresh(self) -> PoolSession:
        """Re-read the session's connection, e.g. after the plane migrated it to another worker."""
        info = _api(self.api)._request("GET", f"/v1/pool/sessions/{self.session_id}")
        self.url = str(info.get("url") or "")
        self.token = str(info.get("token") or self.token)
        self.tls_cert = info.get("tls_cert")
        self.expires_at = info.get("expires_at")
        return self

    def heartbeat(self) -> dict:
        """Keep an idle session open (the plane closes it after its idle window)."""
        info = _api(self.api)._request("POST", f"/v1/pool/sessions/{self.session_id}/heartbeat")
        self.expires_at = info.get("expires_at")
        return info

    def close(self, *, save: bool = True) -> dict:
        return close_session(self.session_id, save=save, api=self.api)

    # --- worker ops ----------------------------------------------------------------------------

    def _worker(self, method: str, path: str, body: dict | None = None, timeout: float = 60.0):
        if not self.url:
            raise ClientError(f"pool session {self.session_id} has no worker right now; refresh()")
        context = None
        if self.tls_cert:
            from flash.custom.client import pinned_context

            context = pinned_context(self.tls_cert)
        request = urllib.request.Request(
            f"{self.url}{path}",
            method=method,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"},
        )
        try:
            # never follow a redirect: it would carry the session token to another host
            with _urlopen_no_redirect(request, timeout=timeout, ssl_context=context) as response:
                return json.loads(response.read() or b"{}")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:500]
            raise ApiError(exc.code, f"pool worker returned {exc.code}: {detail}") from None
        except (OSError, ValueError) as exc:
            raise ClientError(f"pool worker unreachable: {exc}") from None

    def submit(self, operation: str, arguments: dict | None = None) -> str:
        with self._lock:
            seq_id = self._seq
            self._seq += 1
        body = {
            "session_id": self.session_id,
            "seq_id": seq_id,
            "operation": operation,
            "arguments": arguments or {},
        }
        return str(self._worker("POST", "/v1/pool/ops", body)["request_id"])

    def result(self, request_id: str, *, timeout: float | None = None) -> Any:
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            future = self._worker("GET", f"/v1/pool/futures/{request_id}?timeout=30", timeout=45)
            status = future.get("status")
            if status == "done":
                return future.get("result")
            if status == "error":
                raise PoolOperationError(str(future.get("error") or "pool operation failed"))
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError(f"pool operation {request_id} still {status}")

    def call(self, operation: str, arguments: dict | None = None, **kwargs) -> Any:
        return self.result(self.submit(operation, arguments), **kwargs)

    def worker_client(self):
        """The worker's own training client for this session, or None when it is not installed."""
        for module_name, attribute in WORKER_CLIENTS:
            try:
                cls = getattr(importlib.import_module(module_name), attribute)
            except (ImportError, AttributeError):
                continue
            offered = {
                "url": self.url,
                "token": self.token,
                "session_id": self.session_id,
                "tls_cert": self.tls_cert,
                "base_model": self.base_model,
            }
            try:
                accepted = inspect.signature(cls).parameters
            except (TypeError, ValueError):
                accepted = {}
            if not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in accepted.values()):
                offered = {k: v for k, v in offered.items() if k in accepted}
            return cls(**offered)
        return None


def open_session(
    base_model: str,
    *,
    lora_rank: int = 32,
    optimizer: str = "adamw",
    seed: int | None = None,
    init_from: str | None = None,
    wait_seconds: float = DEFAULT_WAIT_SECONDS,
    api: ApiClient | None = None,
    log=None,
) -> PoolSession:
    """Open a session, retrying while the pool warms up, for up to ``wait_seconds``."""
    api = _api(api)
    body: dict[str, Any] = {
        "base_model": base_model,
        "lora_rank": lora_rank,
        "optimizer": optimizer,
    }
    if seed is not None:
        body["seed"] = seed
    if init_from:
        body["init_from"] = init_from
    deadline = time.monotonic() + wait_seconds
    while True:
        remaining = deadline - time.monotonic()
        body["wait_seconds"] = max(0, min(60, int(remaining)))
        try:
            payload = api._request("POST", "/v1/pool/sessions", body, timeout=120)
            return PoolSession.from_response(payload, api)
        except ApiError as exc:
            detail = exc.detail if isinstance(exc.detail, dict) else {}
            if exc.status != 503 or deadline - time.monotonic() <= 0:
                raise
            delay = float(detail.get("retry_after") or 15)
            if log is not None:
                position = detail.get("queue_position")
                print(
                    f"flash pool: {detail.get('message', 'warming')} (queue {position})", file=log
                )
            time.sleep(max(1.0, min(delay, deadline - time.monotonic())))


def connect(
    base_model: str,
    lora_rank: int = 32,
    *,
    optimizer: str = "adamw",
    seed: int | None = None,
    init_from: str | None = None,
    wait_seconds: float = DEFAULT_WAIT_SECONDS,
    api: ApiClient | None = None,
):
    """Open a pool session and return the worker's training client (or the ``PoolSession``)."""
    session = open_session(
        base_model,
        lora_rank=lora_rank,
        optimizer=optimizer,
        seed=seed,
        init_from=init_from,
        wait_seconds=wait_seconds,
        api=api,
    )
    client = session.worker_client()
    return client if client is not None else session
