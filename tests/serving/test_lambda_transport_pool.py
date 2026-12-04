"""The reserved proxy's worker transport must never strand a pooled connection.

Production (2026-11-30): a reserved proxy held 83 CLOSE_WAIT sockets to its worker and every
request failed with ``httpx.PoolTimeout``. A native asyncio cancellation (``asyncio.timeout``, a
cancelled caller, ``lease_task.cancel()``) that lands while httpcore releases a connection leaves
that connection ACTIVE forever. These tests drive the real worker app over real TLS (uvicorn, as
on the Lambda VM) and assert both pools return to zero connections in use.
"""

import asyncio
import contextlib
import itertools
import random
import socket

import httpx
import pytest
import uvicorn

from flash.serving.lambda_cloud.bootstrap import identity
from flash.serving.lambda_cloud.config import WORKER_KEEPALIVE_SECONDS
from flash.serving.lambda_cloud.transport import WorkerError, WorkerTransport
from flash.serving.lambda_cloud.worker import create_app
from tests.serving.test_lambda_worker import fake_engine

TOKEN = "private"


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(scope="module")
def tls():
    return {**identity(), "token": TOKEN}


def _engine(events=20, delay=0.005, generate_delay=0.02):
    engine = fake_engine()

    async def stream(*args, pre_generate_check=None, **kwargs):
        if pre_generate_check is not None:
            await pre_generate_check()
        for index in range(events):
            await asyncio.sleep(delay)
            yield {"type": "final" if index == events - 1 else "delta", "text": "x"}

    async def generate(payload, record, checkpoint, generation_id):
        await asyncio.sleep(generate_delay)
        return {"request_id": generation_id, "text": "ok"}

    engine._stream_generate = stream
    engine._generate = generate
    return engine


@contextlib.asynccontextmanager
async def worker(tls, tmp_path, engine):
    """The real worker app behind uvicorn TLS, and a transport pointed at it."""
    cert, key = tmp_path / "cert.pem", tmp_path / "key.pem"
    cert.write_text(tls["cert"])
    key.write_text(tls["key"])
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    config = uvicorn.Config(
        create_app(engine, TOKEN),
        ssl_certfile=str(cert),
        ssl_keyfile=str(key),
        log_level="critical",
        lifespan="off",
        timeout_keep_alive=WORKER_KEEPALIVE_SECONDS,
        timeout_graceful_shutdown=1,  # cancelled handlers may linger server-side
    )
    server = uvicorn.Server(config)
    serving = asyncio.create_task(server.serve(sockets=[sock]))
    while not server.started:  # noqa: ASYNC110 - uvicorn exposes no startup event
        await asyncio.sleep(0.01)
    transport = WorkerTransport("8.8.8.8", tls)
    url = f"https://127.0.0.1:{sock.getsockname()[1]}"
    transport.client.base_url = transport.lease_client.base_url = url
    try:
        yield transport
    finally:
        await transport.aclose()
        server.should_exit = True
        await serving


async def settled(transport):
    """Connections in use once abandoned operations finished and a request ran on each pool.

    Those next requests are when the transport closes orphaned connections.
    """
    for _ in range(100):
        if transport.pool_stats()["releasing"] == 0:
            break
        await asyncio.sleep(0.05)
    await transport.call("/health")
    await transport.call("/lease", {"generation_id": "g-0"})
    stats = transport.pool_stats()
    return stats["client"]["in_use"], stats["lease_client"]["in_use"], stats["releasing"]


async def _cancel_at_random(rng, operation):
    task = asyncio.ensure_future(operation)
    await asyncio.sleep(rng.random() * 0.03)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


async def _consume(stream):
    return [event async for event in stream]


@pytest.mark.anyio
async def test_cancellation_storm_returns_every_connection(tls, tmp_path):
    """Calls, renewals and streams cancelled at random points never leak a pool slot.

    Fails before the fix: cancellations landing inside httpcore's connection release left
    connections ACTIVE (the production CLOSE_WAIT leak).
    """
    rng = random.Random(1130)
    async with worker(tls, tmp_path, _engine()) as transport:
        for _ in range(12):
            jobs = []
            for index in range(30):
                generation = {"generation_id": f"g-{index}", "payload": {}}
                kind = index % 3
                if kind == 0:
                    # a renewal under its own deadline, like _renew_lease
                    async def renewal(generation=generation):
                        with contextlib.suppress(TimeoutError, WorkerError):
                            async with asyncio.timeout(rng.random() * 0.03):
                                await transport.call("/lease", generation)

                    jobs.append(_cancel_at_random(rng, renewal()))
                elif kind == 1:
                    jobs.append(_cancel_at_random(rng, transport.call("/generate", generation)))
                else:
                    jobs.append(_cancel_at_random(rng, _consume(transport.stream(generation))))
            await asyncio.gather(*jobs)
        assert await settled(transport) == (0, 0, 0)


@pytest.mark.anyio
async def test_stream_cancelled_mid_read_releases_connection(tls, tmp_path):
    """The stream channel cancels ``anext(stream)`` in its own task (``guarded``)."""
    async with worker(tls, tmp_path, _engine(events=200, delay=0.02)) as transport:
        stream = transport.stream({"generation_id": "g-cancel", "payload": {}})
        assert (await anext(stream))["type"] == "delta"
        pending = asyncio.ensure_future(anext(stream))
        await asyncio.sleep(0.005)
        pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)
        await stream.aclose()
        assert await settled(transport) == (0, 0, 0)


@pytest.mark.anyio
async def test_consumer_error_and_early_close_release_connection(tls, tmp_path):
    async with worker(tls, tmp_path, _engine(events=50)) as transport:

        async def failing_consumer():
            async for _ in transport.stream({"generation_id": "g-raise", "payload": {}}):
                raise RuntimeError("consumer failed")

        with pytest.raises(RuntimeError, match="consumer"):
            await failing_consumer()
        stream = transport.stream({"generation_id": "g-break", "payload": {}})
        await anext(stream)
        await stream.aclose()  # the stream channel closes after the final event, or on error
        assert await settled(transport) == (0, 0, 0)


@pytest.mark.anyio
async def test_server_close_and_timeout_release_connection(tls, tmp_path, monkeypatch):
    engine = _engine()

    async def dies_mid_stream(*args, **kwargs):
        yield {"type": "delta", "text": "x"}
        raise asyncio.CancelledError  # the worker drops the response mid-body

    async def slow_generate(payload, record, checkpoint, generation_id):
        await asyncio.sleep(5)
        return {"request_id": generation_id}

    engine._stream_generate = dies_mid_stream
    engine._generate = slow_generate
    async with worker(tls, tmp_path, engine) as transport:
        with pytest.raises(WorkerError):
            await _consume(transport.stream({"generation_id": "g-close", "payload": {}}))
        transport.client.timeout = httpx.Timeout(0.5)
        with pytest.raises(WorkerError, match="timed out") as excinfo:
            await transport.call("/generate", {"generation_id": "g-slow", "payload": {}})
        assert excinfo.value.status_code == 504
        assert await settled(transport) == (0, 0, 0)


@pytest.mark.anyio
async def test_pool_stats_report_connections_and_idle_expiry(tls, tmp_path):
    from flash.serving.lambda_cloud import transport as transport_module

    async with worker(tls, tmp_path, _engine()) as transport:
        await transport.call("/health")
        stats = transport.pool_stats()
        assert stats["client"] == {"connections": 1, "idle": 1, "in_use": 0}
        assert stats["lease_client"] == {"connections": 0, "idle": 0, "in_use": 0}
        assert (stats["releasing"], stats["reaped"]) == (0, 0)
        pool = transport.client._transport._pool
        # Expire idle connections before the worker's uvicorn keep-alive closes them under us.
        assert pool._keepalive_expiry == transport_module.KEEPALIVE_EXPIRY_SECONDS
        assert transport_module.KEEPALIVE_EXPIRY_SECONDS < WORKER_KEEPALIVE_SECONDS
        assert pool._max_connections == transport_module.MAX_CONNECTIONS


@pytest.mark.anyio
async def test_orphaned_connection_is_closed_before_the_next_request(tls, tmp_path):
    """A connection no request holds, neither idle nor closed, is never reused or expired by
    httpcore; the transport closes it so it cannot pin a slot (and a socket) forever."""
    async with worker(tls, tmp_path, _engine()) as transport:
        await transport.call("/health")
        pool = transport.client._transport._pool
        orphan = pool.create_connection(pool.connections[0]._origin)
        pool._connections.append(orphan)  # as a cancellation between connect and send leaves it
        assert transport.pool_stats()["client"]["in_use"] == 1
        await transport.call("/health")
        assert orphan not in pool.connections
        stats = transport.pool_stats()
        assert stats["client"]["in_use"] == 0
        assert stats["reaped"] == 1


@pytest.mark.anyio
async def test_proxy_reports_and_logs_its_pool(tls, tmp_path, monkeypatch, capsys):
    from flash.serving.lambda_cloud import reserved

    async with worker(tls, tmp_path, _engine()) as transport:
        proxy = reserved.ReservedLambdaEngineProxy()
        proxy.reserved_slot, proxy._transport = 3, transport
        health = await proxy._health()
        assert health["ok"] is True
        assert health["proxy_pool"]["client"] == {"connections": 1, "idle": 1, "in_use": 0}
        monkeypatch.setattr(reserved, "POOL_LOG_SECONDS", 0.01)
        proxy._pool_log_task = asyncio.create_task(proxy._log_pool())
        await asyncio.sleep(0.05)
        await proxy._shutdown()
    assert 'reserved slot 3 worker pool: {"client": {"connections": 1' in capsys.readouterr().out


def test_cancelled_reap_still_closes_every_orphan():
    """A caller cancelled while reaping several orphans must not strand the rest: they are
    already out of the pool, so nothing else would ever close them (Codex review P2)."""
    import asyncio
    import contextlib
    from types import SimpleNamespace

    from flash.serving.lambda_cloud import http_pool

    class Orphan:
        def __init__(self):
            self.closed = False

        def is_idle(self):
            return False

        def is_closed(self):
            return self.closed

        async def aclose(self):
            await asyncio.sleep(0.05)
            self.closed = True

    orphans = [Orphan() for _ in range(4)]
    pool = SimpleNamespace(
        _connections=list(orphans), _requests=[], _optional_thread_lock=contextlib.nullcontext()
    )
    client = SimpleNamespace(_transport=SimpleNamespace(_pool=pool))

    async def scenario():
        reaping = asyncio.ensure_future(http_pool.reap(client))
        await asyncio.sleep(0.01)  # inside the first orphan's close
        reaping.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await reaping
        for _ in range(100):  # the protected close keeps going after the caller is gone
            if all(o.closed for o in orphans):
                break
            await asyncio.sleep(0.02)

    asyncio.run(scenario())
    assert pool._connections == []
    assert all(o.closed for o in orphans)


@pytest.mark.anyio
async def test_failed_lease_renewals_retry_at_a_bounded_rate(monkeypatch):
    """A worker failing /lease fast is retried a retry delay apart, not in a tight loop.

    Fails before the fix: after a fast WorkerError the loop skipped its sleep, so every running
    generation hammered the recovering worker with renewals back to back.
    """
    from flash.serving.lambda_cloud import transport as transport_module

    monkeypatch.setattr(transport_module, "LEASE_RENEW_INTERVAL_SECONDS", 0.05)
    monkeypatch.setattr(transport_module, "LEASE_RENEW_RETRY_SECONDS", 0.05)
    attempts = []

    class FailingTransport(WorkerTransport):
        def __init__(self):
            pass

        async def call(self, path, body=None):
            attempts.append(asyncio.get_running_loop().time())
            raise WorkerError("Lambda worker returned 503", 503)

    renewal = asyncio.ensure_future(FailingTransport()._renew_lease("g-fail"))
    await asyncio.sleep(0.5)
    renewal.cancel()
    await asyncio.gather(renewal, return_exceptions=True)
    assert 3 <= len(attempts) <= 11
    gaps = [later - earlier for earlier, later in itertools.pairwise(attempts)]
    assert min(gaps) >= 0.04


@pytest.mark.anyio
async def test_successful_lease_renewals_keep_their_interval(monkeypatch):
    from flash.serving.lambda_cloud import transport as transport_module

    monkeypatch.setattr(transport_module, "LEASE_RENEW_INTERVAL_SECONDS", 0.1)
    monkeypatch.setattr(transport_module, "LEASE_RENEW_RETRY_SECONDS", 0.01)
    attempts = []

    class RenewingTransport(WorkerTransport):
        def __init__(self):
            pass

        async def call(self, path, body=None):
            attempts.append(asyncio.get_running_loop().time())

    renewal = asyncio.ensure_future(RenewingTransport()._renew_lease("g-ok"))
    await asyncio.sleep(0.55)
    renewal.cancel()
    await asyncio.gather(renewal, return_exceptions=True)
    gaps = [later - earlier for earlier, later in itertools.pairwise(attempts)]
    assert 4 <= len(attempts) <= 6
    assert min(gaps) >= 0.09
