"""Client for one pool session: flash.custom's operations as futures over the pool API.

The control plane hands out ``{url, token, session_id}``. Every call is submitted with the next
client-assigned ``seq_id`` and returns a :class:`PoolFuture`; the worker executes a session's
requests strictly in seq order, so futures can be submitted back to back without waiting
(``fb = client.forward_backward_async(...); step = client.optim_step_async(...)``). The plain
methods (``client.forward_backward(...)``) submit and wait.

Retries: submission and polling retry 408, 429, 5xx and connection failures with jittered
exponential backoff. Resubmitting the same ``(session_id, seq_id, payload)`` returns the same
request id, so a submission whose response was lost is retried safely and runs once.
"""

from __future__ import annotations

import json
import random
import threading
import time
from urllib.parse import quote, urlsplit

from flash.client.http import ApiClient, ApiError, ClientError
from flash.custom.client import _autograd_weights, _manual_weights, _require_torch, pinned_context
from flash.custom.types import MAX_BODY_BYTES, MAX_BODY_MIB, Datum

RETRY_STATUSES = frozenset({408, 429, 500, 502, 503, 504})


class PoolRequestError(RuntimeError):
    """The worker ran (or rejected) the request and reported an error for it alone."""

    def __init__(self, request_id, message):
        super().__init__(message)
        self.request_id = request_id


def _retriable(error):
    if isinstance(error, ApiError):
        return error.status in RETRY_STATUSES
    # timeouts and unreachable hosts are ClientError subclasses without a status.
    return isinstance(error, ClientError)


class _Transport:
    def __init__(self, url, token, *, timeout, tls_cert, max_attempts, backoff):
        parsed = urlsplit(url)
        if parsed.scheme != "https" and not (
            parsed.scheme == "http"
            and (parsed.hostname in {"localhost", "127.0.0.1", "::1"} or _allow_http())
        ):
            raise ValueError("pool sessions require HTTPS, except on localhost")
        if not token:
            raise ValueError("a pool session token is required")
        self.http = ApiClient(
            url.rstrip("/"),
            token,
            timeout=timeout,
            ssl_context=pinned_context(tls_cert) if tls_cert else None,
        )
        self.max_attempts = max_attempts
        self.backoff = backoff

    def request(self, method, path, body=None, *, timeout=None):
        for attempt in range(self.max_attempts):
            try:
                return self.http._request(
                    method, path, body, timeout=timeout, max_bytes=MAX_BODY_BYTES * 4
                )
            except ClientError as error:
                if attempt + 1 >= self.max_attempts or not _retriable(error):
                    raise
            time.sleep(min(30.0, self.backoff * 2**attempt) * (0.5 + random.random() / 2))
        raise AssertionError("unreachable")


def _allow_http():
    import os

    # private-network deployments terminate TLS elsewhere; opt in explicitly.
    return os.environ.get("FLASH_POOL_ALLOW_HTTP") == "1"


class PoolFuture:
    def __init__(self, client, request_id, seq_id, transform=None):
        self.client = client
        self.request_id = request_id
        self.seq_id = seq_id
        self._transform = transform
        self._record = None

    def poll(self, timeout=0):
        """The current record ``{status, queue_state, result?, error?, usage?}``."""
        if self._record is None:
            record = self.client._transport.request(
                "GET",
                f"/v1/pool/futures/{quote(self.request_id)}?timeout={float(timeout)}",
                timeout=timeout + 30,
            )
            if record.get("status") != "pending":
                self._record = record
            return record
        return self._record

    def done(self):
        return self.poll(0).get("status") != "pending"

    @property
    def usage(self):
        return (self._record or {}).get("usage")

    def result(self, timeout=None):
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            wait = 30.0 if deadline is None else max(0.0, min(30.0, deadline - time.monotonic()))
            record = self.poll(wait)
            if record["status"] == "done":
                value = record["result"]
                return self._transform(value) if self._transform else value
            if record["status"] == "error":
                raise PoolRequestError(self.request_id, record.get("error") or "request failed")
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError(f"pool request {self.request_id} is still pending")


class PoolClient:
    """Synchronous pool session client; every operation also has an ``*_async`` future form.

    Operation results match flash.custom's TrainingClient (``sample`` returns
    ``{"sequences": [{tokens, text, logprobs, sampling_logprobs, finish_reason}]}``; ``forward``
    and ``forward_backward`` return ``{"outputs": [...], ...}``), plus ``session_id``, ``step``,
    ``model_version`` and ``pending_backward``.
    """

    def __init__(
        self,
        url,
        token,
        session_id,
        *,
        next_seq_id=1,
        timeout=60,
        tls_cert=None,
        max_attempts=8,
        backoff=0.5,
    ):
        self._transport = _Transport(
            url,
            token,
            timeout=timeout,
            tls_cert=tls_cert,
            max_attempts=max_attempts,
            backoff=backoff,
        )
        self.session_id = session_id
        self._next_seq = int(next_seq_id)
        self._lock = threading.Lock()
        # a submission whose outcome is unknown; resent (idempotently) before any later one.
        self._unresolved = None

    # ---- submission ------------------------------------------------------------------------

    def submit(self, operation, transform=None, **arguments):
        payload = json.loads(json.dumps(arguments, allow_nan=False))  # detach + fail fast on NaN
        if len(json.dumps(payload).encode()) > MAX_BODY_BYTES:
            raise ValueError(f"pool operation exceeds {MAX_BODY_MIB} MiB; split the batch")
        with self._lock:
            if self._unresolved is not None:
                self._transport.request("POST", "/v1/pool/ops", self._unresolved)
                self._unresolved = None
            seq_id = self._next_seq
            body = {
                "session_id": self.session_id,
                "seq_id": seq_id,
                "operation": operation,
                "arguments": payload,
            }
            self._next_seq += 1
            # submitted under the lock so seq ids reach the worker in order (fewer held gaps).
            try:
                response = self._transport.request("POST", "/v1/pool/ops", body)
            except ApiError as error:
                if error.status in RETRY_STATUSES:
                    self._unresolved = body
                else:  # a definite rejection: the seq id was not used
                    self._next_seq = seq_id
                raise
            except ClientError:
                self._unresolved = body
                raise
        return PoolFuture(self, response["request_id"], seq_id, transform)

    def encode_async(self, text):
        return self.submit("encode", lambda r: r["tokens"], text=text)

    def decode_async(self, tokens):
        return self.submit("decode", lambda r: r["text"], tokens=list(tokens))

    def sample_async(self, prompt, *, max_tokens=64, temperature=1.0, num_samples=1):
        if isinstance(prompt, str):
            raise TypeError("sample takes prompt token ids; encode the rendered prompt first")
        return self.submit(
            "sample",
            prompt=list(prompt),
            max_tokens=max_tokens,
            temperature=temperature,
            num_samples=num_samples,
        )

    def forward_async(self, data, *, top_k=0):
        return self.submit("forward", data=[_row(row) for row in data], top_k=top_k)

    def forward_backward_async(self, data, *, metrics=None):
        return self.submit(
            "forward_backward", data=[_row(row) for row in data], metrics=metrics or {}
        )

    def optim_step_async(self, *, learning_rate, max_grad_norm=1.0, algorithm_state=None):
        extra = {"algorithm_state": algorithm_state} if algorithm_state is not None else {}
        return self.submit(
            "optim_step", learning_rate=learning_rate, max_grad_norm=max_grad_norm, **extra
        )

    def zero_grad_async(self):
        return self.submit("zero_grad")

    def save_checkpoint_async(self, name, *, algorithm_state=None):
        extra = {"algorithm_state": algorithm_state} if algorithm_state is not None else {}
        return self.submit("save_checkpoint", name=name, **extra)

    def load_checkpoint_async(self, name):
        return self.submit("load_checkpoint", name=name)

    # ---- blocking forms --------------------------------------------------------------------

    def encode(self, text):
        return self.encode_async(text).result()

    def decode(self, tokens):
        return self.decode_async(tokens).result()

    def sample(self, prompt, **kwargs):
        return self.sample_async(prompt, **kwargs).result()

    def forward(self, data, **kwargs):
        return self.forward_async(data, **kwargs).result()

    def forward_backward(self, data, **kwargs):
        return self.forward_backward_async(data, **kwargs).result()

    def optim_step(self, **kwargs):
        return self.optim_step_async(**kwargs).result()

    def zero_grad(self):
        return self.zero_grad_async().result()

    def save_checkpoint(self, name, **kwargs):
        return self.save_checkpoint_async(name, **kwargs).result()

    def load_checkpoint(self, name):
        return self.load_checkpoint_async(name).result()

    def forward_backward_custom(self, data, loss_fn, *, gradients=False):
        """flash.custom's two-pass custom loss: forward, local loss, then weighted backward."""
        torch = None if gradients else _require_torch()
        snapshot = [Datum(**{k: v for k, v in _row(row).items() if k != "weights"}) for row in data]
        scored = [row["logprobs"] for row in self.forward(snapshot)["outputs"]]
        if gradients:
            loss, metrics, weights = _manual_weights(loss_fn, data, scored)
        else:
            loss, metrics, weights = _autograd_weights(torch, loss_fn, data, scored)
        weighted = [
            Datum(row.tokens, weight, row.target_tokens, None, row.target_positions)
            for row, weight in zip(snapshot, weights, strict=True)
        ]
        return self.forward_backward(weighted, metrics={**metrics, "custom_loss": loss})

    def close(self, *, save=False):
        """Delete the session on the worker; returns its final checkpoint when ``save``."""
        return self._transport.request(
            "DELETE",
            f"/v1/pool/sessions/{quote(self.session_id)}",
            {"save": bool(save)},
            timeout=900,
        )


def _row(row):
    return row.to_dict() if isinstance(row, Datum) else dict(row)


class AsyncPoolFuture:
    """Awaitable future: ``result = await future``."""

    def __init__(self, future):
        self.future = future
        self.request_id = future.request_id

    async def result(self, wait_seconds=None):
        import asyncio

        return await asyncio.to_thread(self.future.result, wait_seconds)

    def __await__(self):
        return self.result().__await__()


class AsyncPoolClient:
    """asyncio form of :class:`PoolClient`.

    ``await client.forward_backward(data)`` submits and waits; ``fut = await
    client.forward_backward_async(data)`` only submits (seq order is fixed at that point) and
    ``await fut`` waits. Submit in program order: concurrent submissions get seq ids in the
    order their threads reach the client.
    """

    _OPERATIONS = (
        "encode",
        "decode",
        "sample",
        "forward",
        "forward_backward",
        "optim_step",
        "zero_grad",
        "save_checkpoint",
        "load_checkpoint",
    )

    def __init__(self, *args, **kwargs):
        self.sync = (
            args[0] if args and isinstance(args[0], PoolClient) else PoolClient(*args, **kwargs)
        )
        self.session_id = self.sync.session_id

    def __getattr__(self, name):
        import asyncio

        base = name[: -len("_async")] if name.endswith("_async") else name
        if base not in self._OPERATIONS:
            raise AttributeError(name)
        submit = getattr(self.sync, f"{base}_async")

        async def submitted(*args, **kwargs):
            return AsyncPoolFuture(await asyncio.to_thread(submit, *args, **kwargs))

        async def waited(*args, **kwargs):
            return await (await submitted(*args, **kwargs))

        return submitted if name.endswith("_async") else waited

    async def forward_backward_custom(self, data, loss_fn, **kwargs):
        import asyncio

        return await asyncio.to_thread(self.sync.forward_backward_custom, data, loss_fn, **kwargs)

    async def close(self, **kwargs):
        import asyncio

        return await asyncio.to_thread(self.sync.close, **kwargs)
