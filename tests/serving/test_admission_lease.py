"""Router-local admission leases: exact RPM, block exhaustion, rollover, contention, failures."""

import asyncio
import json
import math

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from flash.serving.src.accounting.usage import AuthorizedTraffic, principal_for_external_org
from flash.serving.src.http.admission_lease import (
    DENIAL_CACHE_SECONDS,
    MAX_BLOCK,
    TPM_LEASE_SECONDS,
    AdmissionLeases,
)
from flash.serving.src.http.rate_limit import SupabaseRateLimiter
from flash.serving.src.http.router import AdapterRouter, build_offline_serving_app
from flash.serving.src.store.settings import Settings
from tests.serving.checkpoint_fixtures import checkpoint_record
from tests.serving.test_rate_limit import BASE, ORG, REQUESTS
from tests.serving.test_router import FakePool

KEY = "20000000-0000-4000-8000-000000000001"
URL = "https://rate-limit.test/rest/v1/rpc/reserve_serving_admission"


class Clock:
    def __init__(self, now: float = 30.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


class FakeDatabase:
    """The reserve_serving_admission SQL contract, on the shared test clock."""

    def __init__(self, clock: Clock, rpm: int, *, tpm: int | None = None, delay: float = 0.0):
        self.clock = clock
        self.rpm = rpm
        self.tpm = tpm
        self.used_tokens = 0
        self.delay = delay
        self.window = None
        self.admitted = 0
        self.calls: list[dict] = []
        self.lock = asyncio.Lock()

    async def handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.calls.append(body)
        async with self.lock:  # the counter row lock
            await asyncio.sleep(self.delay)
            now = self.clock.now
            window = math.floor(now / 60)
            if window != self.window:
                self.window, self.admitted, self.used_tokens = window, 0, 0
            granted = min(body["p_requested"], max(0, self.rpm - self.admitted))
            if self.tpm is not None and self.used_tokens >= self.tpm:
                granted = 0
            self.admitted += granted
            end = (window + 1) * 60
            row = {
                "granted": granted,
                "rpm_limit": self.rpm,
                "remaining": max(0, self.rpm - self.admitted),
                "retry_after": max(1, math.ceil(end - now)),
                "window_remaining_ms": max(0, math.floor((end - now) * 1000)),
                "tpm_limit": self.tpm,
                "tokens_remaining": None
                if self.tpm is None
                else max(0, self.tpm - self.used_tokens),
            }
        return httpx.Response(200, json=[row])


def _leases(handler, clock):
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return AdmissionLeases(client, URL, monotonic=clock), client


def run(coro):
    return asyncio.run(coro)


def test_rpc_contract_and_first_admission_reserves_one():
    clock = Clock()
    db = FakeDatabase(clock, rpm=600)

    async def go():
        leases, client = _leases(db.handle, clock)
        async with client:
            await leases.admit(ORG, KEY)
            await leases.admit(ORG, None)

    run(go())
    assert db.calls == [
        {"p_org_id": ORG, "p_api_key_id": KEY, "p_requested": 1},
        {"p_org_id": ORG, "p_api_key_id": None, "p_requested": 1},
    ]


def test_block_is_spent_locally_then_refilled_once_exhausted():
    clock = Clock()
    db = FakeDatabase(clock, rpm=100_000)

    async def go():
        leases, client = _leases(db.handle, clock)
        async with client:
            await asyncio.gather(*(leases.admit(ORG, None) for _ in range(40)))
            assert len(db.calls) == 2  # one for the first caller, one block for the 39 queued
            assert db.calls[1]["p_requested"] == 39
            state = leases._scopes[(ORG, None)]
            assert state.remaining == 0
            # Recent demand sizes the next block, so steady traffic refills in blocks.
            clock.now += 0.1
            await asyncio.gather(*(leases.admit(ORG, None) for _ in range(5)))
            assert db.calls[2]["p_requested"] == 40
            assert state.remaining == 35
            for _ in range(35):
                await leases.admit(ORG, None)
            assert len(db.calls) == 3

    run(go())
    assert db.admitted == 80


def test_block_is_capped_by_one_percent_of_limit_and_max_block():
    clock = Clock()
    for rpm, cap in ((600, 6), (100, 1), (99, 1), (1_000_000, MAX_BLOCK)):
        db = FakeDatabase(clock, rpm=rpm)

        async def go(db=db, rpm=rpm):
            leases, client = _leases(db.handle, clock)
            async with client:
                await leases.admit(ORG, None)
                await asyncio.gather(*(leases.admit(ORG, None) for _ in range(min(rpm, 90) - 1)))

        run(go())
        assert max(call["p_requested"] for call in db.calls) == cap


def test_rpm_is_exact_and_denial_reports_window():
    clock = Clock(now=50.0)
    db = FakeDatabase(clock, rpm=5)

    async def go():
        leases, client = _leases(db.handle, clock)
        async with client:
            for _ in range(5):
                await leases.admit(ORG, None)
            with pytest.raises(HTTPException) as caught:
                await leases.admit(ORG, None)
            return caught.value

    error = run(go())
    assert db.admitted == 5
    assert error.status_code == 429
    assert error.detail == {
        "code": "rate_limit_exceeded",
        "message": "Organization serving rate limit exceeded",
    }
    assert error.headers == {
        "Retry-After": "10",
        "X-RateLimit-Limit": "5",
        "X-RateLimit-Remaining": "0",
    }


def test_denial_is_reused_for_at_most_a_second_then_rechecked():
    clock = Clock(now=10.0)
    db = FakeDatabase(clock, rpm=1)

    async def go():
        leases, client = _leases(db.handle, clock)
        async with client:
            await leases.admit(ORG, KEY)
            for _ in range(3):
                with pytest.raises(HTTPException) as caught:
                    await leases.admit(ORG, KEY)
                assert caught.value.status_code == 429
                assert caught.value.detail["message"] == "Serving rate limit exceeded"
            assert len(db.calls) == 2
            clock.now += DENIAL_CACHE_SECONDS
            db.rpm = 10  # an operator raised the limit
            await leases.admit(ORG, KEY)
            assert len(db.calls) == 3

    run(go())


def test_window_rollover_expires_unused_units_and_refills_in_new_window():
    clock = Clock(now=59.0)
    db = FakeDatabase(clock, rpm=100_000)

    async def go():
        leases, client = _leases(db.handle, clock)
        async with client:
            await leases.admit(ORG, None)
            await asyncio.gather(*(leases.admit(ORG, None) for _ in range(10)))
            state = leases._scopes[(ORG, None)]
            assert state.remaining == 0
            clock.now = 59.5
            await asyncio.gather(*(leases.admit(ORG, None) for _ in range(2)))
            assert state.remaining > 0
            # The lease ends with the database minute, never later.
            assert state.expires_at <= 60.0
            stale = state.remaining
            clock.now = 60.0
            await leases.admit(ORG, None)
            # Leftover units of the ended minute are discarded, not carried over.
            assert db.window == 1
            assert db.admitted == state.remaining + 1
            return stale

    assert run(go()) > 0


def test_lease_expiry_is_measured_from_send_so_slow_rpc_cannot_overrun_window():
    clock = Clock(now=59.0)

    async def slow(request):
        response = await FakeDatabase(clock, rpm=1000).handle(request)
        clock.now += 0.6  # the response arrives 0.6 s after the database counted it
        return response

    async def go():
        leases, client = _leases(slow, clock)
        async with client:
            await leases.admit(ORG, None)
            state = leases._scopes[(ORG, None)]
            assert state.expires_at == pytest.approx(60.0)

    run(go())


def test_tpm_limited_lease_lives_at_most_one_second():
    clock = Clock(now=5.0)
    db = FakeDatabase(clock, rpm=100_000, tpm=1_000)

    async def go():
        leases, client = _leases(db.handle, clock)
        async with client:
            await leases.admit(ORG, KEY)
            await asyncio.gather(*(leases.admit(ORG, KEY) for _ in range(20)))
            state = leases._scopes[(ORG, KEY)]
            assert state.expires_at == pytest.approx(5.0 + TPM_LEASE_SECONDS)
            calls = len(db.calls)
            db.used_tokens = 1_000  # recorded usage crossed TPM
            clock.now += TPM_LEASE_SECONDS
            with pytest.raises(HTTPException) as caught:
                await leases.admit(ORG, KEY)
            assert len(db.calls) == calls + 1
            return caught.value

    error = run(go())
    assert error.status_code == 429
    assert error.headers["X-RateLimit-Limit-Tokens"] == "1000"
    assert error.headers["X-RateLimit-Remaining-Tokens"] == "0"


def test_contending_routers_never_over_admit_and_use_few_rpcs():
    clock = Clock(now=1.0)
    db = FakeDatabase(clock, rpm=2_000, delay=0.002)

    async def go():
        routers = [_leases(db.handle, clock) for _ in range(4)]
        admitted = denied = 0
        statuses = []

        async def one(leases):
            nonlocal admitted, denied
            try:
                await leases.admit(ORG, None)
                admitted += 1
            except HTTPException as exc:
                statuses.append(exc.status_code)
                denied += 1

        for _ in range(30):
            await asyncio.gather(*(one(r) for r, _ in routers for _ in range(100)))
            clock.now += 0.05
        for _, client in routers:
            await client.aclose()
        assert set(statuses) == {429}
        return admitted, denied

    admitted, denied = run(go())
    assert admitted + denied == 12_000
    # Every local admission was counted in the database first, so the minute is never exceeded.
    assert admitted <= db.admitted <= 2_000
    # Stranded units are bounded by routers x (block - 1), block <= 1% of the limit.
    assert admitted >= 2_000 - 4 * (2_000 // 100 - 1)
    assert len(db.calls) < 200  # vs. 12,000 per-request RPCs


@pytest.mark.parametrize("failure", ["timeout", "http", "json", "shape", "uncounted"])
def test_failed_reservation_fails_every_waiter_closed_without_retry(failure):
    clock = Clock()
    calls = []

    async def handle(request):
        calls.append(request)
        await asyncio.sleep(0.01)
        if failure == "timeout":
            raise httpx.ReadTimeout("lost", request=request)
        if failure == "http":
            return httpx.Response(500)
        if failure == "json":
            return httpx.Response(200, content=b"nope")
        row = {
            "granted": 1,
            "rpm_limit": 10,
            "remaining": 9,
            "retry_after": 5,
            "window_remaining_ms": 4000,
            "tpm_limit": None,
            "tokens_remaining": None,
        }
        if failure == "shape":
            row["granted"] = 2  # more than requested
        else:
            row["remaining"] = 10  # granted a unit it did not count
        return httpx.Response(200, json=[row])

    async def go():
        leases, client = _leases(handle, clock)
        async with client:
            results = await asyncio.gather(
                *(leases.admit(ORG, None) for _ in range(5)), return_exceptions=True
            )
            assert len(calls) == 1
            for result in results:
                assert isinstance(result, HTTPException)
                assert result.status_code == 503
                assert result.detail == "serving rate limit unavailable"
                assert result.headers == {"Retry-After": "5"}
            # The failure is not cached: the next request asks the database again.
            with pytest.raises(HTTPException):
                await leases.admit(ORG, None)
            assert len(calls) == 2

    run(go())


def test_disconnecting_caller_does_not_cancel_a_counted_reservation():
    clock = Clock()
    db = FakeDatabase(clock, rpm=600, delay=0.05)

    async def go():
        leases, client = _leases(db.handle, clock)
        async with client:
            first = asyncio.create_task(leases.admit(ORG, None))
            await asyncio.sleep(0.01)
            second = asyncio.create_task(leases.admit(ORG, None))
            await asyncio.sleep(0.01)
            first.cancel()
            await asyncio.gather(first, second, return_exceptions=True)
            assert second.done()
            assert second.exception() is None

    run(go())


def _limiter(monkeypatch, handler):
    client_class = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: client_class(transport=httpx.MockTransport(handler), **kwargs),
    )
    return SupabaseRateLimiter(
        Settings(supabase_url="https://rate-limit.test", supabase_service_role_key="sb_secret_test")
    )


def test_database_without_lease_rpc_falls_back_to_per_request_admission(monkeypatch, capsys):
    paths = []

    def handle(request):
        paths.append(request.url.path.rsplit("/", 1)[-1])
        if paths[-1] == "reserve_serving_admission":
            return httpx.Response(404, json={"code": "PGRST202"})
        return httpx.Response(
            200, json=[{"allowed": True, "rpm_limit": 600, "remaining": 599, "retry_after": 17}]
        )

    async def go():
        limiter = _limiter(monkeypatch, handle)
        try:
            await asyncio.gather(limiter(ORG), limiter(ORG))
            await limiter(ORG)
        finally:
            await limiter.aclose()

    run(go())
    assert paths == ["reserve_serving_admission"] + ["check_serving_rate_limit"] * 3
    assert capsys.readouterr().out.count("admission leases unsupported") == 1


def test_hosted_limiter_uses_leases_and_closes_cleanly(monkeypatch):
    clock = Clock()
    db = FakeDatabase(clock, rpm=600)

    async def go():
        limiter = _limiter(monkeypatch, db.handle)
        try:
            await limiter(ORG, api_key_id=KEY)
        finally:
            await limiter.aclose()
        assert limiter._client.is_closed

    run(go())
    assert db.calls == [{"p_org_id": ORG, "p_api_key_id": KEY, "p_requested": 1}]


@pytest.mark.parametrize(("path", "payload"), REQUESTS)
def test_every_endpoint_rejects_from_lease_before_gpu_dispatch(path, payload, monkeypatch):
    db = FakeDatabase(Clock(), rpm=1)
    db.admitted, db.window = 1, 0

    async def authorize(*args):
        return AuthorizedTraffic(principal_for_external_org(ORG), "generation-a", KEY)

    pool = FakePool()
    app = build_offline_serving_app(
        pool,
        AdapterRouter([checkpoint_record("qa", BASE, org_id=ORG, thinking=False)]),
        chat_authorizer=authorize,
        rate_limiter=_limiter(monkeypatch, db.handle),
    )
    with TestClient(app) as client:
        response = client.post(path, json=payload, headers={"Authorization": "Bearer valid"})
    assert response.status_code == 429
    assert response.headers["x-ratelimit-limit"] == "1"
    assert "text/event-stream" not in response.headers["content-type"]
    assert pool.generated == []
