"""Authenticated, certificate-pinned worker RPC with bounded streaming cleanup."""

import asyncio
import contextlib
import json
import logging
import re
import ssl

import httpx

from flash.serving.app.timeouts import REQUEST_TIMEOUT_SECONDS
from flash.serving.src.stream_channel.protocol import HEARTBEAT_INTERVAL_SECONDS, LEASE_SECONDS

from . import http_pool
from .config import PORT, SERVER_NAME, WORKER_KEEPALIVE_SECONDS

logger = logging.getLogger(__name__)

# A generation's lease is renewed this often while it runs (the worker's lease is LEASE_SECONDS).
LEASE_RENEW_INTERVAL_SECONDS = 1.5 * HEARTBEAT_INTERVAL_SECONDS
# The next renewal starts one interval after the last successful one; splitting the rest of the
# lease in two leaves a full retry before it lapses when that first attempt stalls.
LEASE_RENEW_TIMEOUT_SECONDS = (LEASE_SECONDS - LEASE_RENEW_INTERVAL_SECONDS) / 2
# After a failed renewal the next starts at least this long after the failed one began. A stalled
# attempt already outlasts it, so the retry above still fits in the lease; a worker failing fast
# (503s while it recovers) gets a few renewals a second per generation instead of a tight loop.
LEASE_RENEW_RETRY_SECONDS = 0.25 * HEARTBEAT_INTERVAL_SECONDS
assert LEASE_RENEW_RETRY_SECONDS <= LEASE_RENEW_TIMEOUT_SECONDS
# The worker's uvicorn closes an idle keep-alive connection after WORKER_KEEPALIVE_SECONDS.
# Retiring ours well before means a pooled connection is never reused just as the worker closes
# it, while connections stay warm between requests (no TLS handshake per /lease or /generate).
KEEPALIVE_EXPIRY_SECONDS = 60.0
assert KEEPALIVE_EXPIRY_SECONDS < WORKER_KEEPALIVE_SECONDS
# One proxy admits at most 64 inputs (modal_app MAX_INPUTS), each holding at most one generation
# connection plus a renewal on the lease pool; the rest is headroom for health and abort.
MAX_CONNECTIONS = 128
MAX_KEEPALIVE_CONNECTIONS = 32


class WorkerError(RuntimeError):
    """A worker call failed.

    ``connect_failed``: no connection to the worker could be opened (refused, reset or a TLS
    failure during the handshake, or the connect timed out), so the request was never sent.
    ``retryable``: the request may run again on another worker (``reserved_retry``): it was never
    sent, or the worker failed it (HTTP 5xx other than 504, its engine failed, or the connection
    broke) before producing any output. Never set for timeouts, 4xx or after a streamed event.
    ``migrated``: a draining (preempted) worker handed the generation back: a stream ended with a
    ``migrate`` event after everything it produced, or a buffered call was refused with 503
    ``migrate``/``draining``. The router resumes or reruns it on another replica.
    """

    def __init__(
        self, message, status_code=502, connect_failed=False, retryable=False, migrated=False
    ):
        self.status_code = status_code
        self.connect_failed = connect_failed
        self.retryable = retryable or connect_failed
        self.migrated = migrated
        super().__init__(message)

    def __reduce__(self):
        # Explicit, so the kind and status survive pickling across the Modal call to the router.
        args = (str(self), self.status_code, self.connect_failed, self.retryable, self.migrated)
        return type(self), args


# httpx raises these only while opening a new connection (TCP connect plus TLS handshake), before
# any byte of the request is written; a pooled connection that dies mid-request raises
# ReadError/WriteError/RemoteProtocolError instead. PoolTimeout (a local wait) is not one.
CONNECT_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout)


_SAFE_KIND = re.compile(r"[a-z][a-z0-9_]{0,63}")


def _failure_kind(response):
    """The worker's fixed error kind (e.g. ``timeout``), never free-form body text."""
    try:
        body = response.json()
    except ValueError:
        return None
    if not isinstance(body, dict):
        return None
    kind = body.get("kind", body.get("error"))
    return kind if isinstance(kind, str) and _SAFE_KIND.fullmatch(kind) else None


def check_response(response):
    if response.status_code == 400:
        body = response.json()
        if body.get("kind") == "value_error":
            raise ValueError(body["message"])
    if response.status_code != 200:
        kind = _failure_kind(response)
        detail = f"HTTP {response.status_code}" + (f", kind={kind}" if kind else "")
        raise WorkerError(
            f"Lambda worker request failed ({detail})",
            504 if response.status_code == 504 else 502,
            # The worker failed the request (e.g. its engine died); a 504 is its own timeout.
            retryable=response.status_code >= 500 and response.status_code != 504,
            migrated=response.status_code == 503 and kind in {"migrate", "draining"},
        )


class WorkerTransport:
    def __init__(self, ip, tls, *, transport=None):
        import ipaddress

        address = ipaddress.ip_address(ip)
        if not address.is_global:
            raise ValueError("Lambda worker must have a public IP")
        context = ssl.create_default_context(cadata=tls["cert"])

        def client(timeout):
            limits = httpx.Limits(
                max_connections=MAX_CONNECTIONS,
                max_keepalive_connections=MAX_KEEPALIVE_CONNECTIONS,
                keepalive_expiry=KEEPALIVE_EXPIRY_SECONDS,
            )
            return httpx.AsyncClient(
                base_url=f"https://{address}:{PORT}",
                headers={"Authorization": f"Bearer {tls['token']}"},
                follow_redirects=False,
                timeout=timeout,
                # One retry, for connection failures only: nothing was sent, so it is safe for
                # every route (httpx never retries once a request reached the worker).
                transport=transport
                or httpx.AsyncHTTPTransport(verify=context, limits=limits, retries=1),
            )

        self.client = client(httpx.Timeout(REQUEST_TIMEOUT_SECONDS, connect=10))
        # Lease renewals get their own connection pool: a proxy saturated with long-lived
        # generations must never make a renewal wait for a connection until its lease lapses,
        # which makes the worker abort a healthy generation.
        self.lease_client = client(httpx.Timeout(LEASE_RENEW_TIMEOUT_SECONDS))
        self.reaped = 0  # orphaned connections closed so far (see http_pool)

    def request(self, method, path, body=None):
        return self._client_for(path).build_request(
            method,
            path,
            json=body,
            extensions={"sni_hostname": SERVER_NAME},
        )

    async def call(self, path, body=None):
        lease_task = None
        if path == "/generate":
            await self.call("/lease", {"generation_id": body["generation_id"]})
            lease_task = asyncio.create_task(self._renew_lease(body["generation_id"]))
        try:
            await self._reap(self._client_for(path))
            # send() reads the body and releases the connection before it returns.
            response = await http_pool.run(
                self._client_for(path).send,
                self.request("GET" if body is None else "POST", path, body),
            )
            check_response(response)
            result = response.json()
            if path == "/generate" and result.get("request_id") != body["generation_id"]:
                raise WorkerError("Lambda returned a mismatched generation id")
            return result
        except CONNECT_ERRORS as exc:
            raise WorkerError("Lambda worker connection failed", connect_failed=True) from exc
        except httpx.TimeoutException as exc:
            if isinstance(exc, httpx.PoolTimeout):
                logger.warning("Lambda worker pool exhausted: %s", self.pool_stats())
            raise WorkerError("Lambda worker request timed out", 504) from exc
        except httpx.HTTPError as exc:  # the connection broke before a full response arrived
            raise WorkerError("Lambda worker connection failed", retryable=True) from exc
        finally:
            if lease_task is not None:
                lease_task.cancel()
                await asyncio.gather(lease_task, return_exceptions=True)

    def _client_for(self, path):
        return self.lease_client if path == "/lease" else self.client

    async def _renew_lease(self, generation_id):
        loop = asyncio.get_running_loop()
        started = loop.time()
        renewed = True
        while True:
            # Attempts start an interval apart after a success, a retry delay apart after a failure,
            # and at once when the previous attempt overran either.
            delay = LEASE_RENEW_INTERVAL_SECONDS if renewed else LEASE_RENEW_RETRY_SECONDS
            await asyncio.sleep(max(0.0, started + delay - loop.time()))
            started = loop.time()
            renewed = False
            with contextlib.suppress(WorkerError, TimeoutError):
                async with asyncio.timeout(LEASE_RENEW_TIMEOUT_SECONDS):
                    await self.call("/lease", {"generation_id": generation_id})
                renewed = True

    async def stream(self, body):
        response = lines = None
        terminal = yielded = False
        await self.call("/lease", {"generation_id": body["generation_id"]})
        lease_task = asyncio.create_task(self._renew_lease(body["generation_id"]))
        try:
            await self._reap(self.client)
            response = await http_pool.run(self._send_stream, body, discard=_close_stream)
            lines = response.aiter_lines()
            # Each line is read without exposing httpx to the consumer's cancellation.
            while (line := await http_pool.run(anext, lines, None)) is not None:
                if not line:
                    continue
                event = _event(line)
                if terminal:
                    raise WorkerError("Lambda returned data after completion")
                if event.get("type") == "migrate":
                    raise WorkerError(
                        "Lambda worker is draining; generation handed back",
                        503,
                        retryable=not yielded,
                        migrated=True,
                    )
                terminal = event.get("type") == "final"
                yielded = True
                yield event
            if not terminal:
                raise WorkerError("Lambda stream ended without completion", retryable=True)
        except CONNECT_ERRORS as exc:  # raised only by the send, before any event
            raise WorkerError("Lambda stream connection failed", connect_failed=True) from exc
        except httpx.HTTPError as exc:
            if isinstance(exc, httpx.PoolTimeout):
                logger.warning("Lambda worker pool exhausted: %s", self.pool_stats())
            timeout = isinstance(exc, httpx.TimeoutException)
            raise WorkerError(
                "Lambda stream connection failed", retryable=not (timeout or yielded)
            ) from exc
        except WorkerError as exc:
            if exc.retryable and yielded:  # output already left the worker: never run it again
                raise WorkerError(str(exc), exc.status_code, migrated=exc.migrated) from exc
            raise
        finally:
            # Release the connection first, and even when a second cancellation interrupts the
            # lease cleanup below: an unclosed streamed response holds its pool slot forever.
            try:
                if response is not None:
                    await http_pool.run(_close_stream, response, lines, cancellable=False)
            finally:
                lease_task.cancel()
                await asyncio.gather(lease_task, return_exceptions=True)

    async def _send_stream(self, body):
        response = await self.client.send(self.request("POST", "/stream", body), stream=True)
        try:
            if response.status_code != 200:
                await response.aread()  # check_response parses the error body
            check_response(response)
        except BaseException:
            await response.aclose()
            raise
        return response

    async def _reap(self, client):
        reaped = await http_pool.reap(client)
        if reaped:
            self.reaped += reaped
            logger.warning("Closed %d orphaned Lambda worker connection(s)", reaped)

    def pool_stats(self):
        """Connections per pool, so a leak shows before it exhausts one (see ``http_pool``)."""
        return {
            "client": http_pool.stats(self.client),
            "lease_client": http_pool.stats(self.lease_client),
            "releasing": http_pool.releasing(),
            "reaped": self.reaped,
        }

    async def abort(self, generation_id):
        await self.call("/abort", {"generation_id": generation_id})

    async def aclose(self):
        await self.client.aclose()
        await self.lease_client.aclose()


async def _close_stream(response, lines=None):
    try:
        if lines is not None:
            await lines.aclose()
    finally:
        await response.aclose()


def _event(line):
    event = json.loads(line)
    if event.get("lambda_error") == "value_error":
        raise ValueError(event["message"])
    if event.get("lambda_error"):
        timeout = event["lambda_error"] == "timeout"
        # An engine error retries elsewhere only before any event (``stream`` clears it after).
        raise WorkerError(
            "Lambda generation failed", 504 if timeout else 502, retryable=not timeout
        )
    return event
