"""Router-local fast failover off a reserved worker that refuses connections."""

import asyncio
import importlib
import pickle
import socket
from types import SimpleNamespace

import httpx
import pytest

from flash.serving.lambda_cloud import reserved
from flash.serving.lambda_cloud import reserved_failover as fo
from flash.serving.lambda_cloud import reserved_watchdog as wd
from flash.serving.lambda_cloud.bootstrap import identity
from flash.serving.lambda_cloud.transport import WorkerError, WorkerTransport
from tests.serving.test_reserved_routing import _runtime_names

BASE, LARGE = reserved.MODEL, reserved.LARGE_MODEL
FLEET = reserved.slots_for(BASE)
REFUSED = WorkerError("Lambda worker connection failed", connect_failed=True)


class MemoryStore(dict):
    async def get(self, key):
        return super().get(key)

    async def put(self, key, value):
        self[key] = value


class Clocks:
    def __init__(self):
        self.mono, self.wall = 1000.0, 1_800_000_000.0

    def advance(self, seconds):
        self.mono += seconds
        self.wall += seconds


def ckpt(name):
    return SimpleNamespace(org_id="org", model_id=name, serve_base_model=False)


def view(states=None, configured=FLEET, failover=30):
    clocks = Clocks()
    store = MemoryStore({wd.CONFIGURED_KEY: list(configured), **(states or {})})
    v = wd.HealthView(
        store,
        reserved.SLOT_MODELS,
        clock=lambda: clocks.mono,
        wall=lambda: clocks.wall,
        failover=failover,
    )
    return v, store, clocks


class Fleet:
    """Engines keyed by slot ("pool" for the on-demand pool); ``down`` slots refuse."""

    def __init__(self, v, down=(), error=REFUSED):
        self.v, self.down, self.error, self.tried = v, set(down), error, []

    async def routed(self, model, record=None, avoid=None):
        slot = await self.v.route(model, record, avoid)
        return (slot or "pool"), slot

    async def run(self, engine):
        self.tried.append(engine)
        assert self.v.loads[engine] == (1 if engine != "pool" else 0)  # counted in flight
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
        return asyncio.run(fo.call(self.v, self.routed, model, record, self.run))

    def stream(self, model, record, **kwargs):
        async def collect():
            opened = fo.stream(
                self.v, self.routed, model, record, lambda e: self.open_stream(e, **kwargs)
            )
            return [event async for event in opened]

        return asyncio.run(collect())


def route(v, model, record=None):
    return asyncio.run(v.route(model, record))


# --- what counts as a connection failure ------------------------------------------------------


def test_the_connection_failure_kind_survives_pickling_across_modal():
    for error in (REFUSED, WorkerError("Lambda worker request timed out", 504)):
        copy = pickle.loads(pickle.dumps(error))
        assert type(copy) is WorkerError
        assert (str(copy), copy.status_code, copy.connect_failed) == (
            str(error),
            error.status_code,
            error.connect_failed,
        )
    assert fo.connection_failed(pickle.loads(pickle.dumps(REFUSED)))
    assert not fo.connection_failed(WorkerError("Lambda worker request failed (HTTP 500)"))
    assert not fo.connection_failed(RuntimeError("other"))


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
        assert str(error) == "Lambda worker connection failed"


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
    ("raised", "status", "message"),
    [
        (httpx.ConnectError("refused"), 502, "connection failed"),
        (httpx.ConnectTimeout("syn dropped"), 502, "connection failed"),
        (httpx.ReadTimeout("accepted, then slow"), 504, "timed out"),
        (httpx.PoolTimeout("local pool"), 504, "timed out"),
        (httpx.RemoteProtocolError("dropped after send"), 502, "connection failed"),
        (httpx.ReadError("reset after send"), 502, "connection failed"),
        (None, 502, "HTTP 500"),
        (None, 504, "HTTP 504"),
    ],
)
def test_only_a_failure_to_connect_is_marked(tls, raised, status, message):
    def handler(request):
        if raised is not None:
            raise raised
        return httpx.Response(int(message[-3:]), json={"kind": "engine_dead"})

    async def go():
        transport = _mock(tls, handler)
        try:
            with pytest.raises(WorkerError) as failure:
                await transport.call("/health")
        finally:
            await transport.aclose()
        return failure.value

    error = asyncio.run(go())
    assert error.status_code == status
    assert message in str(error)
    assert error.connect_failed is isinstance(raised, httpx.ConnectError | httpx.ConnectTimeout)


def test_a_refused_stream_send_is_a_connection_failure(tls):
    def handler(request):
        if request.url.path == "/lease":
            return httpx.Response(200, json={})
        raise httpx.ConnectError("refused")

    async def go():
        transport = _mock(tls, handler)
        try:
            with pytest.raises(WorkerError) as failure:
                await anext(transport.stream({"generation_id": "g"}))
        finally:
            await transport.aclose()
        return failure.value

    error = asyncio.run(go())
    assert error.connect_failed is True
    assert str(error) == "Lambda stream connection failed"


# --- exclusion and retry --------------------------------------------------------------------


def test_a_connection_failure_excludes_the_slot_and_retries_once_elsewhere(capsys):
    v, _, _ = view()
    record = ckpt("flash-1/step-3")
    order = wd.affinity_order("org/flash-1/step-3", FLEET)
    fleet = Fleet(v, down={order[0]})
    assert fleet.call(BASE, record) == {"served_by": order[1]}  # the client gets the success
    assert fleet.tried == [order[0], order[1]]  # the next slot in the checkpoint's order
    assert v.loads.snapshot() == {}
    out = capsys.readouterr().out
    assert f"reserved H100 slot {order[0]} excluded by this router for 30s" in out
    # Later requests avoid the slot: checkpoint and base-model traffic alike.
    assert {route(v, BASE, record) for _ in range(20)} == {order[1]}
    assert order[0] not in {route(v, BASE) for _ in range(40)}
    summary = v.log_summary(60)
    assert summary["excluded"] == [order[0]]
    assert summary["failovers"] == {order[0]: 1}
    assert v.log_summary(60)["failovers"] == {}  # per window; the exclusion still stands


def test_the_retry_happens_only_once():
    v, _, _ = view()
    order = wd.affinity_order("org/a/step-1", FLEET)
    fleet = Fleet(v, down={order[0], order[1]})
    with pytest.raises(WorkerError):
        fleet.call(BASE, ckpt("a/step-1"))
    assert fleet.tried == [order[0], order[1]]
    # The retry's own failure excludes its slot too, but is not retried again.
    assert v.exclusions.active({}) == {order[0], order[1]}
    assert v.exclusions.failovers == {order[0]: 1}


@pytest.mark.parametrize(
    "error",
    [
        WorkerError("Lambda worker request timed out", 504),
        WorkerError("Lambda worker request failed (HTTP 500, kind=engine_dead)"),
        WorkerError("Lambda worker connection failed"),  # dropped after send: not a connect
        ValueError("Unknown adapter id"),
    ],
)
def test_a_failure_after_the_worker_accepted_is_neither_excluded_nor_retried(error):
    v, _, _ = view()
    slot = route(v, BASE)
    fleet = Fleet(v, down=set(FLEET), error=error)
    with pytest.raises(type(error)):
        fleet.call(BASE, None)
    assert len(fleet.tried) == 1
    assert v.exclusions.active({}) == set()
    assert v.log_summary(60)["failovers"] == {}
    assert slot in {route(v, BASE) for _ in range(40)}


def test_the_exclusion_lifts_after_the_window(capsys):
    v, _, clocks = view()
    record = ckpt("flash-2/step-1")
    order = wd.affinity_order("org/flash-2/step-1", FLEET)
    Fleet(v, down={order[0]}).call(BASE, record)
    clocks.advance(29)
    assert route(v, BASE, record) == order[1]
    clocks.advance(1)
    assert route(v, BASE, record) == order[0]
    assert f"reserved H100 slot {order[0]} re-admitted by this router after 30s" in (
        capsys.readouterr().out
    )


def test_the_exclusion_lifts_early_on_a_newer_passing_probe(capsys):
    v, store, clocks = view(failover=300)  # a long window: only the probe can lift it here
    record = ckpt("flash-3/step-1")
    slot = wd.affinity_order("org/flash-3/step-1", FLEET)[0]
    excluded_at = clocks.wall
    Fleet(v, down={slot}).call(BASE, record)
    # A passing probe taken before the failure does not lift it, nor do a failed or busy probe
    # taken after it.
    for state in (
        wd.SlotState(checked_at=excluded_at - 5),
        wd.SlotState(failures=1, checked_at=excluded_at + 20),
        wd.SlotState(busy_since=excluded_at, checked_at=excluded_at + 40),
    ):
        store[slot] = state.dump()
        clocks.advance(wd.ROUTER_CACHE_SECONDS + 1)  # the router re-reads the watchdog's view
        assert route(v, BASE, record) != slot
    # A passing probe completed after the failure does, long before the window ends.
    store[slot] = wd.SlotState(checked_at=clocks.wall).dump()
    clocks.advance(wd.ROUTER_CACHE_SECONDS + 1)
    assert route(v, BASE, record) == slot
    out = capsys.readouterr().out
    assert f"slot {slot} re-admitted by this router on a newer passing watchdog probe" in out


def test_the_watchdog_quarantine_stays_authoritative():
    record = ckpt("flash-4/step-1")
    order = wd.affinity_order("org/flash-4/step-1", FLEET)
    # Slot order[0] is quarantined by the watchdog, order[1] excluded by this router.
    v, _, _ = view({order[0]: wd.SlotState(healthy=False, failures=2).dump()})
    v.exclusions.exclude(order[1])
    assert route(v, BASE, record) == order[2]
    # After the window the excluded slot is back; the quarantined one is not.
    v.exclusions._until[order[1]] = 0
    assert route(v, BASE, record) == order[1]


def test_9b_fails_open_within_its_slots_when_every_slot_is_excluded():
    v, _, _ = view()
    for slot in FLEET:
        v.exclusions.exclude(slot)
    record = ckpt("flash-5/step-1")
    order = wd.affinity_order("org/flash-5/step-1", FLEET)
    assert route(v, BASE, record) == order[0]  # never nothing: its own order, fail open
    assert route(v, BASE) in FLEET
    # A refused request still gets its one retry, on another (excluded) slot, never the same.
    fleet = Fleet(v, down={order[0]})
    assert fleet.call(BASE, record) == {"served_by": order[1]}


def test_a_single_routable_slot_is_excluded_but_not_retried():
    only = FLEET[0]
    v, _, _ = view(configured=[only])
    fleet = Fleet(v, down={only})
    with pytest.raises(WorkerError):
        fleet.call(BASE, None)
    assert fleet.tried == [only]
    assert route(v, BASE) == only  # fails open: the model has nowhere else to go


def test_a_preferred_model_with_its_slot_excluded_uses_its_pool(reserved_27b_slot):
    slot = reserved_27b_slot
    v, _, _ = view({slot: wd.SlotState(checked_at=1.0).dump()}, configured=[*FLEET, slot])
    record = ckpt("flash-27b/step-1")
    assert route(v, LARGE, record) == slot
    fleet = Fleet(v, down={slot})
    assert fleet.call(LARGE, record) == {"served_by": "pool"}  # retried on the on-demand pool
    assert fleet.tried == [slot, "pool"]
    assert route(v, LARGE, record) is None  # excluded: the pool, never fail open
    assert v.log_summary(60)["failovers"] == {slot: 1}


def test_zero_turns_failover_off():
    v, _, _ = view(failover=0)
    record = ckpt("flash-6/step-1")
    order = wd.affinity_order("org/flash-6/step-1", FLEET)
    fleet = Fleet(v, down={order[0]})
    with pytest.raises(WorkerError):
        fleet.call(BASE, record)
    assert fleet.tried == [order[0]]
    assert route(v, BASE, record) == order[0]
    assert v.exclusions.active({}) == set()


def test_a_routing_window_with_only_an_exclusion_still_logs():
    v, _, clocks = view()
    v._logged_at = clocks.mono
    v.exclusions.exclude(3)
    clocks.advance(20)
    summary = v.flush()
    assert summary["excluded"] == [3]
    assert summary["picks"] == {}


# --- streams --------------------------------------------------------------------------------


def test_a_stream_refused_before_its_first_event_is_retried_elsewhere():
    v, _, _ = view()
    record = ckpt("flash-7/step-1")
    order = wd.affinity_order("org/flash-7/step-1", FLEET)
    fleet = Fleet(v, down={order[0]})
    events = fleet.stream(BASE, record)
    assert events == [{"type": "delta", "text": f"from {order[1]}"}, {"type": "final"}]
    assert fleet.tried == [order[0], order[1]]
    assert v.exclusions.active({}) == {order[0]}
    assert v.loads.snapshot() == {}


def test_a_stream_that_already_produced_an_event_is_never_retried():
    v, _, _ = view()
    record = ckpt("flash-8/step-1")
    order = wd.affinity_order("org/flash-8/step-1", FLEET)
    fleet = Fleet(v, down={order[0]})
    received = []

    async def consume():
        opened = fo.stream(
            v, fleet.routed, BASE, record, lambda e: fleet.open_stream(e, fail_after=1)
        )
        async for event in opened:
            received.append(event)  # noqa: PERF401 - keeps what arrived before the failure

    with pytest.raises(WorkerError):
        asyncio.run(consume())
    assert received == [{"type": "delta", "text": f"from {order[0]}"}]
    assert fleet.tried == [order[0]]
    assert v.exclusions.active({}) == set()
    assert v.loads.snapshot() == {}


def test_a_stream_closes_each_attempt():
    v, _, _ = view()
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
        return [e async for e in fo.stream(v, routed, BASE, None, Events)]

    assert asyncio.run(consume()) == []
    assert closed == [FLEET[0], FLEET[1]]


# --- settings -------------------------------------------------------------------------------


def test_the_failover_window_setting():
    assert fo.failover_seconds({}) == 30
    assert fo.failover_seconds({fo.FAILOVER_ENV: ""}) == 30  # empty repo variable
    assert fo.failover_seconds({fo.FAILOVER_ENV: "0"}) == 0
    assert fo.failover_seconds({fo.FAILOVER_ENV: " 300 "}) == 300
    assert fo.FAILOVER_ENV in _runtime_names()  # forwarded into the router by the deploy job
    assert wd.HealthView(MemoryStore(), reserved.SLOT_MODELS).exclusions.seconds == (
        fo.FAILOVER_SECONDS
    )


@pytest.mark.parametrize("value", ["-1", "301", "1.5", "x"])
def test_an_invalid_failover_window_fails_router_boot(monkeypatch, value):
    with pytest.raises(ValueError, match=fo.FAILOVER_ENV):
        fo.failover_seconds({fo.FAILOVER_ENV: value})
    monkeypatch.setenv(fo.FAILOVER_ENV, value)
    try:
        with pytest.raises(ValueError, match=fo.FAILOVER_ENV):
            importlib.reload(fo)  # what the router (and the deploy) does at boot
    finally:
        monkeypatch.delenv(fo.FAILOVER_ENV)
        importlib.reload(fo)
