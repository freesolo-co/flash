"""Retry a reserved H100 request once on another GPU when its worker fails it before any output."""

import asyncio
import importlib
import pickle
import socket
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from flash.serving.lambda_cloud import reserved
from flash.serving.lambda_cloud import reserved_retry as rt
from flash.serving.lambda_cloud import reserved_watchdog as wd
from flash.serving.lambda_cloud.bootstrap import identity
from flash.serving.lambda_cloud.transport import WorkerError, WorkerTransport
from flash.serving.src.accounting.usage import AuthorizedTraffic, principal_for_external_org
from flash.serving.src.http.rate_limit import allow_offline_inference
from flash.serving.src.http.router import AdapterRouter, build_serving_app
from tests.serving.test_reserved_routing import _runtime_names
from tests.serving.test_usage_outbox import _Pool, _revision, _Store

BASE, LARGE = reserved.MODEL, reserved.LARGE_MODEL
FLEET = reserved.slots_for(BASE)
REFUSED = WorkerError("Lambda worker connection failed", connect_failed=True)
ENGINE_DIED = WorkerError("Lambda worker request failed (HTTP 500)", retryable=True)


class MemoryStore(dict):
    async def get(self, key):
        return super().get(key)

    async def put(self, key, value):
        self[key] = value


def ckpt(name):
    return SimpleNamespace(org_id="org", model_id=name, serve_base_model=False)


def view(states=None, configured=FLEET):
    store = MemoryStore({wd.CONFIGURED_KEY: list(configured), **(states or {})})
    return wd.HealthView(store, reserved.SLOT_MODELS)


def order_of(name):
    return wd.affinity_order(f"org/{name}", FLEET)


def route(v, model, record=None):
    return asyncio.run(v.route(model, record))


class Fleet:
    """Engines keyed by slot ("pool": the on-demand pool); ``down`` slots fail with ``error``."""

    def __init__(self, v, down=(), error=REFUSED):
        self.v, self.down, self.error, self.tried = v, set(down), error, []

    async def routed(self, model, record=None, avoid=None):
        slot = await self.v.route(model, record, avoid)
        return (slot or "pool"), slot

    async def run(self, engine):
        self.tried.append(engine)
        if engine != "pool":
            assert self.v.loads[engine] >= 1  # counted in flight on its own slot
        if engine in self.down:
            raise self.error
        return {"served_by": engine}

    def open_stream(self, engine, *, fail_after=None):
        async def events():
            self.tried.append(engine)
            if engine in self.down and fail_after is None:
                raise self.error
            yield {"type": "delta", "text": f"from {engine}"}
            if engine in self.down:
                raise self.error
            yield {"type": "final"}

        return events()

    def call(self, model, record):
        return asyncio.run(rt.call(self.v, self.routed, model, record, self.run))

    def stream(self, model, record, received=None, **kwargs):
        received = [] if received is None else received

        async def collect():
            opened = rt.stream(
                self.v, self.routed, model, record, lambda e: self.open_stream(e, **kwargs)
            )
            async for event in opened:
                received.append(event)  # keeps what arrived before a failure
            return received

        return asyncio.run(collect())


# --- what the transport marks retryable -------------------------------------------------------


def test_the_failure_kind_survives_pickling_across_modal():
    for error in (REFUSED, ENGINE_DIED, WorkerError("Lambda worker request timed out", 504)):
        copy = pickle.loads(pickle.dumps(error))
        assert type(copy) is WorkerError
        assert (str(copy), copy.status_code, copy.connect_failed, copy.retryable) == (
            str(error),
            error.status_code,
            error.connect_failed,
            error.retryable,
        )
    assert REFUSED.retryable  # a connection failure is always retryable
    assert rt.retryable(pickle.loads(pickle.dumps(ENGINE_DIED)))
    assert not rt.retryable(RuntimeError("other"))


def _closed_port():
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


@pytest.fixture(scope="module")
def tls():
    return {**identity(), "token": "private"}


def test_a_refused_worker_connection_is_a_connection_failure(tls):
    async def go():
        transport = WorkerTransport("8.8.8.8", tls)
        transport.client.base_url = transport.lease_client.base_url = (
            f"https://127.0.0.1:{_closed_port()}"
        )
        try:
            with pytest.raises(WorkerError) as health:
                await transport.call("/health")
            with pytest.raises(WorkerError) as generate:  # its lease call is refused first
                await transport.call("/generate", {"generation_id": "g1"})
            with pytest.raises(WorkerError) as stream:
                await anext(transport.stream({"generation_id": "g2"}))
        finally:
            await transport.aclose()
        return health.value, generate.value, stream.value

    for error in asyncio.run(go()):
        assert error.connect_failed is True
        assert error.retryable is True


def test_a_tls_handshake_failure_is_a_connection_failure(tls):
    async def go():
        async def hang_up(reader, writer):  # accepts TCP, then drops it mid-handshake
            writer.close()

        server = await asyncio.start_server(hang_up, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        transport = WorkerTransport("8.8.8.8", tls)
        transport.client.base_url = f"https://127.0.0.1:{port}"
        try:
            with pytest.raises(WorkerError) as failure:
                await transport.call("/health")
        finally:
            await transport.aclose()
            server.close()
        return failure.value

    assert asyncio.run(go()).connect_failed is True


def _mock(tls, handler):
    return WorkerTransport("8.8.8.8", tls, transport=httpx.MockTransport(handler))


@pytest.mark.parametrize(
    ("raised", "status", "connect_failed", "retryable"),
    [
        (httpx.ConnectError("refused"), None, True, True),
        (httpx.ConnectTimeout("syn dropped"), None, True, True),
        (httpx.RemoteProtocolError("server disconnected without a response"), None, False, True),
        (httpx.ReadError("connection reset after send"), None, False, True),
        (httpx.WriteError("reset while sending"), None, False, True),
        (httpx.ReadTimeout("accepted, then slow"), None, False, False),
        (httpx.PoolTimeout("local pool"), None, False, False),
        (None, 500, False, True),  # e.g. EngineDeadError in the handler
        (None, 502, False, True),
        (None, 503, False, True),
        (None, 504, False, False),  # the worker's own timeout
        (None, 401, False, False),
        (None, 404, False, False),
        (None, 409, False, False),
    ],
)
def test_only_failures_before_any_output_are_retryable(
    tls, raised, status, connect_failed, retryable
):
    def handler(request):
        if raised is not None:
            raise raised
        return httpx.Response(status, json={"kind": "engine_dead"})

    async def go():
        transport = _mock(tls, handler)
        try:
            with pytest.raises(WorkerError) as failure:
                await transport.call("/health")
        finally:
            await transport.aclose()
        return failure.value

    error = asyncio.run(go())
    assert (error.connect_failed, error.retryable) == (connect_failed, retryable)


def _stream_error(tls, lines=None, raised=None):
    def handler(request):
        if request.url.path == "/lease":
            return httpx.Response(200, json={})
        if raised is not None:
            raise raised
        return httpx.Response(200, content="".join(line + "\n" for line in lines).encode())

    async def go():
        transport = _mock(tls, handler)
        events = []

        async def consume():
            async for event in transport.stream({"generation_id": "g"}):
                events.append(event)  # noqa: PERF401 - keeps what arrived before the failure

        try:
            with pytest.raises(WorkerError) as failure:
                await consume()
        finally:
            await transport.aclose()
        return failure.value, events

    return asyncio.run(go())


DELTA = '{"type": "delta", "text": "x"}'


@pytest.mark.parametrize(
    ("lines", "raised", "retryable", "connect_failed"),
    [
        (None, httpx.ConnectError("refused"), True, True),
        (None, httpx.ReadError("reset before the headers"), True, False),
        (['{"lambda_error": "engine_error"}'], None, True, False),
        ([], None, True, False),  # ended before any event
        (['{"lambda_error": "timeout"}'], None, False, False),
        ([DELTA, '{"lambda_error": "engine_error"}'], None, False, False),
        ([DELTA], None, False, False),  # ended without completion after an event
    ],
)
def test_a_stream_is_retryable_only_before_its_first_event(
    tls, lines, raised, retryable, connect_failed
):
    error, events = _stream_error(tls, lines, raised)
    assert (error.retryable, error.connect_failed) == (retryable, connect_failed)
    assert len(events) == (1 if lines and lines[0] == DELTA else 0)


# --- where the retry goes -------------------------------------------------------------------


@pytest.mark.parametrize("error", [REFUSED, ENGINE_DIED])
def test_a_checkpoint_retries_once_on_the_next_slot_in_its_order(capsys, error):
    v = view()
    record, order = ckpt("flash-1/step-3"), order_of("flash-1/step-3")
    fleet = Fleet(v, down={order[0]}, error=error)
    assert fleet.call(BASE, record) == {"served_by": order[1]}  # the client gets the success
    assert fleet.tried == [order[0], order[1]]
    assert v.loads.snapshot() == {}
    out = capsys.readouterr().out
    assert f"reserved H100 retry: slot {order[0]} -> slot {order[1]} after WorkerError" in out
    summary = v.log_summary(60)
    assert summary["retries"] == {order[0]: 1}
    assert summary["retry_ok"] == {order[0]: 1}
    assert v.log_summary(60)["retries"] == {}  # counted per window
    # No exclusion state: the next request goes back to the checkpoint's first slot.
    assert route(v, BASE, record) == order[0]


def test_a_base_model_request_retries_on_the_least_loaded_other_slot():
    import contextlib

    v = view()
    failed, lightest = FLEET[0], FLEET[2]
    fleet = Fleet(v, down={failed})
    with contextlib.ExitStack() as stack:
        for slot in FLEET[1:]:  # the failed slot is idle, so it is the least loaded of all
            for _ in range(1 if slot == lightest else 2):
                stack.enter_context(v.track(slot))
        assert route(v, BASE) == failed
        result = fleet.call(BASE, None)
    assert result == {"served_by": lightest}
    assert fleet.tried == [failed, lightest]


def test_at_most_one_retry():
    v = view()
    order = order_of("a/step-1")
    fleet = Fleet(v, down={order[0], order[1]})
    with pytest.raises(WorkerError):
        fleet.call(BASE, ckpt("a/step-1"))
    assert fleet.tried == [order[0], order[1]]
    summary = v.log_summary(60)
    assert summary["retries"] == {order[0]: 1}
    assert summary["retry_ok"] == {}


@pytest.mark.parametrize(
    "error",
    [
        WorkerError("Lambda worker request timed out", 504),  # timeout after acceptance
        WorkerError("Lambda worker request failed (HTTP 504, kind=timeout)", 504),
        WorkerError("Lambda worker request failed (HTTP 404)"),  # 4xx
        WorkerError("Lambda returned a mismatched generation id"),
        ValueError("Unknown adapter id"),  # 400 validation
        RuntimeError("router-side defect"),
    ],
)
def test_failures_after_acceptance_are_not_retried(error):
    v = view()
    fleet = Fleet(v, down=set(FLEET), error=error)
    with pytest.raises(type(error)):
        fleet.call(BASE, ckpt("b/step-1"))
    assert len(fleet.tried) == 1
    assert v.log_summary(60)["retries"] == {}


def test_a_client_cancellation_is_not_retried():
    v = view()
    tried = []

    async def run(engine):
        tried.append(engine)
        raise asyncio.CancelledError

    async def routed(model, record=None, avoid=None):
        slot = await v.route(model, record, avoid)
        return slot, slot

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(rt.call(v, routed, BASE, None, run))
    assert len(tried) == 1


def test_no_other_slot_returns_the_original_error():
    only = FLEET[0]
    v = view(configured=[only])
    fleet = Fleet(v, down={only})
    with pytest.raises(WorkerError) as failure:
        fleet.call(BASE, None)
    assert failure.value is REFUSED
    assert fleet.tried == [only]


def test_a_retry_avoids_a_quarantined_slot():
    record, order = ckpt("c/step-1"), order_of("c/step-1")
    v = view({order[1]: wd.SlotState(healthy=False, failures=2).dump()})
    fleet = Fleet(v, down={order[0]})
    assert fleet.call(BASE, record) == {"served_by": order[2]}


def test_a_preferred_model_without_another_slot_retries_on_its_pool(reserved_27b_slot):
    slot = reserved_27b_slot
    v = view({slot: wd.SlotState(checked_at=1.0).dump()}, configured=[*FLEET, slot])
    record = ckpt("flash-27b/step-1")
    fleet = Fleet(v, down={slot}, error=ENGINE_DIED)
    assert fleet.call(LARGE, record) == {"served_by": "pool"}
    assert fleet.tried == [slot, "pool"]
    assert v.log_summary(60)["retry_ok"] == {slot: 1}


def test_the_knob_turns_retries_off(monkeypatch):
    monkeypatch.setattr(rt, "RETRY_ON_FAILURE", False)
    v = view()
    order = order_of("d/step-1")
    fleet = Fleet(v, down={order[0]})
    with pytest.raises(WorkerError):
        fleet.call(BASE, ckpt("d/step-1"))
    assert fleet.tried == [order[0]]


def test_a_retry_only_window_still_logs():
    v = view()
    v._logged_at = 0.0
    v.note_retry(3, 4, ENGINE_DIED)
    summary = v.flush()
    assert summary["retries"] == {3: 1}
    assert summary["picks"] == {}


# --- streams --------------------------------------------------------------------------------


def test_a_stream_that_failed_before_its_first_event_is_retried_elsewhere():
    v = view()
    record, order = ckpt("e/step-1"), order_of("e/step-1")
    fleet = Fleet(v, down={order[0]}, error=ENGINE_DIED)
    events = fleet.stream(BASE, record)
    assert events == [{"type": "delta", "text": f"from {order[1]}"}, {"type": "final"}]
    assert fleet.tried == [order[0], order[1]]
    assert v.loads.snapshot() == {}
    summary = v.log_summary(60)
    assert (summary["retries"], summary["retry_ok"]) == ({order[0]: 1}, {order[0]: 1})


def test_a_stream_that_already_emitted_an_event_is_never_retried():
    v = view()
    record, order = ckpt("f/step-1"), order_of("f/step-1")
    fleet = Fleet(v, down={order[0]}, error=ENGINE_DIED)  # retryable, but output already left
    received = []
    with pytest.raises(WorkerError):
        fleet.stream(BASE, record, received, fail_after=1)
    assert received == [{"type": "delta", "text": f"from {order[0]}"}]
    assert fleet.tried == [order[0]]
    assert v.log_summary(60)["retries"] == {}
    assert v.loads.snapshot() == {}


def test_a_stream_closes_each_attempt():
    v = view()
    closed = []

    class Events:
        def __init__(self, engine):
            self.engine = engine

        def __aiter__(self):
            return self

        async def __anext__(self):
            if self.engine == FLEET[0]:
                raise REFUSED
            raise StopAsyncIteration

        async def aclose(self):
            closed.append(self.engine)

    async def routed(model, record=None, avoid=None):
        slot = FLEET[1] if avoid else FLEET[0]
        return slot, slot

    async def consume():
        return [e async for e in rt.stream(v, routed, BASE, None, Events)]

    assert asyncio.run(consume()) == []
    assert closed == [FLEET[0], FLEET[1]]


# --- billing: a retried request is billed once ----------------------------------------------


class _RetryingPool(_Pool):
    """The real retry helper in front of the accounting tests' pool: the first slot's worker
    fails the request before any output, the next one serves it."""

    def __init__(self, error):
        super().__init__()
        self.view, self.error, self.attempts = view(), error, []

    async def _routed(self, model, record=None, avoid=None):
        slot = await self.view.route(BASE, None, avoid)
        return slot, slot

    async def generate(self, base_model, payload, record, *, expected_checkpoint=None):
        async def run(slot):
            self.attempts.append(slot)
            if len(self.attempts) == 1:
                raise self.error
            return await _Pool.generate(
                self, base_model, payload, record, expected_checkpoint=expected_checkpoint
            )

        return await rt.call(self.view, self._routed, BASE, None, run)

    async def stream_generate(self, base_model, payload, record, *, expected_checkpoint=None):
        def open_stream(slot):
            self.attempts.append(slot)
            if len(self.attempts) == 1:

                async def failed():
                    raise self.error
                    yield  # pragma: no cover - makes this an async generator

                return failed()
            return _Pool.stream_generate(
                self, base_model, payload, record, expected_checkpoint=expected_checkpoint
            )

        async for event in rt.stream(self.view, self._routed, BASE, None, open_stream):
            yield event


def _billing_app(pool, store, record):
    async def authorize(_token, _adapter_id, _scope=None):
        return AuthorizedTraffic(principal_for_external_org("org-1"), "generation-a", None)

    app = build_serving_app(
        pool,
        AdapterRouter([record]),
        usage_store=store,
        rate_limiter=allow_offline_inference,
        chat_authorizer=authorize,
        deployment_id="deployment-1",
        deployment_sha="release-1",
    )
    return TestClient(app, headers={"Authorization": "Bearer user-key"})


@pytest.mark.parametrize("error", [REFUSED, ENGINE_DIED])
def test_a_failed_then_retried_request_is_billed_once(error):
    record, store, pool = _revision(), _Store(), _RetryingPool(error)
    with _billing_app(pool, store, record) as client:
        response = client.post("/generate", json={"model_id": record.model_id, "prompt": "hi"})
    assert response.status_code == 200
    assert len(pool.attempts) == 2
    assert pool.attempts[0] != pool.attempts[1]
    assert store.captured == []
    assert len(store.finalized) == 1
    assert store.finalized[0].identity.request_id == pool.generation_id
    assert store.finalized[0].facts.completion_tokens == 1


def test_a_failed_then_retried_stream_is_billed_once():
    record, store, pool = _revision(), _Store(), _RetryingPool(ENGINE_DIED)
    with (
        _billing_app(pool, store, record) as client,
        client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": record.model_id,
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        ) as response,
    ):
        assert response.status_code == 200
        response.read()
    assert len(pool.attempts) == 2
    assert len(store.captured) == 1  # in progress, from the served attempt's first event
    assert len(store.finalized) == 1
    assert store.captured[0].identity.request_id == store.finalized[0].identity.request_id


# --- the knob -------------------------------------------------------------------------------


def test_the_retry_knob():
    assert rt.retry_on_failure({}) is True
    assert rt.retry_on_failure({rt.RETRY_ENV: ""}) is True  # empty repo variable
    assert rt.retry_on_failure({rt.RETRY_ENV: "1"}) is True
    assert rt.retry_on_failure({rt.RETRY_ENV: " 0 "}) is False
    assert rt.RETRY_ENV in _runtime_names()  # forwarded into the router by the deploy job


@pytest.mark.parametrize("value", ["2", "yes", "true", "off"])
def test_an_invalid_retry_knob_fails_router_boot(monkeypatch, value):
    with pytest.raises(ValueError, match=rt.RETRY_ENV):
        rt.retry_on_failure({rt.RETRY_ENV: value})
    monkeypatch.setenv(rt.RETRY_ENV, value)
    try:
        with pytest.raises(ValueError, match=rt.RETRY_ENV):
            importlib.reload(rt)  # what the router (and the deploy) does at boot
    finally:
        monkeypatch.delenv(rt.RETRY_ENV)
        importlib.reload(rt)


# --- review fixes -----------------------------------------------------------------------------


def test_a_retry_never_goes_back_to_the_failed_slot(monkeypatch):
    """The last alternative leaves the routable set between ``can_retry`` and the reroute (the
    watchdog stops publishing it): the original error stands, never a retry on the failed slot."""
    record = ckpt("g/step-1")
    first, other = order_of("g/step-1")[:2]
    v = view(configured=[first, other])
    fleet = Fleet(v, down={first})
    can_retry = v.can_retry

    async def racing_can_retry(model, slot):
        allowed = await can_retry(model, slot)
        v._store[wd.CONFIGURED_KEY] = [first]  # ``other`` is no longer configured
        v._expires = 0.0  # the reroute reads the new view
        return allowed

    monkeypatch.setattr(v, "can_retry", racing_can_retry)
    with pytest.raises(WorkerError) as failure:
        fleet.call(BASE, record)
    assert failure.value is REFUSED
    assert fleet.tried == [first]
    assert v.log_summary(60)["retries"] == {}


def test_a_stream_retry_never_goes_back_to_the_failed_slot(monkeypatch):
    record = ckpt("h/step-1")
    first, other = order_of("h/step-1")[:2]
    v = view(configured=[first, other])
    fleet = Fleet(v, down={first}, error=ENGINE_DIED)
    can_retry = v.can_retry

    async def racing_can_retry(model, slot):
        allowed = await can_retry(model, slot)
        v._store[other] = wd.SlotState(healthy=False, failures=2).dump()  # quarantined meanwhile
        v._store[first] = wd.SlotState(healthy=False, failures=2).dump()
        v._store[wd.CONFIGURED_KEY] = [first]
        v._expires = 0.0
        return allowed

    monkeypatch.setattr(v, "can_retry", racing_can_retry)
    with pytest.raises(WorkerError) as failure:
        fleet.stream(BASE, record)
    assert failure.value is ENGINE_DIED
    assert fleet.tried == [first]


def test_a_window_with_only_successful_retries_still_logs():
    v = view()
    v._logged_at = 0.0
    v.retry_ok[3] += 1  # a stream retried in the previous window produced its first event now
    summary = v.flush()
    assert summary is not None
    assert summary["retry_ok"] == {3: 1}
