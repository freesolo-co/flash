"""Router stale-if-error for positive authorizations (authorization_stale.StaleIfError).

A recent approval may answer a request only while the backend gives NO decision (5xx, timeout,
connection error), only for a window fixed when it was approved, and never after a denial.
"""

from __future__ import annotations

import asyncio
import inspect
import time
from unittest.mock import MagicMock

import httpx
import pytest
from fastapi import HTTPException

from flash.serving.app import router_wiring
from flash.serving.src.http import authorization_stale, authorization_transport
from tests.serving.conftest import RecordingUsageStore
from tests.serving.test_chat_authorizer import (
    _QWEN,
    _base_model_client,
    _chat,
    _counting_client,
    _CountingPool,
    _FakeResp,
    _new_authorizer,
    _passthrough_decorator,
)

_CHECKPOINT = "run-1/final"


@pytest.fixture(scope="module")
def modal_app_module(load_modal_app_under_stub):
    # The same import-time modal stub as test_chat_authorizer.py.
    modal_stub = MagicMock(name="modal")
    for decorator in ("concurrent", "method", "enter", "asgi_app"):
        getattr(modal_stub, decorator).side_effect = _passthrough_decorator
    modal_stub.parameter.return_value = None
    app_mock = MagicMock(name="app")
    for decorator in ("cls", "function", "local_entrypoint"):
        getattr(app_mock, decorator).side_effect = _passthrough_decorator
    modal_stub.App.return_value = app_mock
    modal_stub.Period.return_value = MagicMock()
    return load_modal_app_under_stub(modal_stub)


@pytest.fixture(autouse=True)
def immediate_retries(monkeypatch):
    monkeypatch.setattr(authorization_transport.random, "uniform", lambda *_: 0)


def _internals(authorize):
    closure = inspect.getclosurevars(authorize).nonlocals
    return closure["_cache"], closure["stale"], inspect.getclosurevars(closure["refresh"])


def _expire_fresh(cache) -> None:
    for key, (_expiry, authorization) in list(cache.items()):
        cache[key] = (float("-inf"), authorization)


def _approve_then(responder_after_first):
    return lambda n: (
        _FakeResp(200, {"orgId": "org-1", "apiKeyId": None, "deploymentGeneration": "gen-1"})
        if n == 1
        else responder_after_first(n)
    )


@pytest.mark.parametrize(
    "failure",
    [
        lambda _n: _FakeResp(503, {}),
        lambda _n: _FakeResp(500, {}),
        lambda _n: httpx.ReadTimeout("backend timed out"),
        lambda _n: httpx.ConnectError("backend unreachable"),
    ],
    ids=["503", "500", "timeout", "connect"],
)
def test_expired_base_approval_is_served_on_transient_failure(
    modal_app_module, monkeypatch, failure
):
    calls = _counting_client(monkeypatch, _approve_then(failure))
    authorize = _new_authorizer(modal_app_module)
    cache, stale, _ = _internals(authorize)

    async def run():
        approved = await authorize("key", _QWEN)
        _expire_fresh(cache)
        (key,) = stale.entries
        stale_until = stale.entries[key][0]
        started = time.monotonic()
        served = await authorize("key", _QWEN)
        # Served on the first transient failure, not after the 20 s retry budget.
        assert time.monotonic() - started < 1.0
        assert served == approved
        # Serving stale never extends the window.
        assert stale.entries[key][0] == stale_until
        await authorize.aclose()

    asyncio.run(run())
    assert calls["n"] >= 2


def test_expired_checkpoint_approval_is_served_on_transient_failure(modal_app_module, monkeypatch):
    _counting_client(monkeypatch, _approve_then(lambda _n: _FakeResp(503, {})))
    authorize = _new_authorizer(modal_app_module)
    cache, _stale, _ = _internals(authorize)

    async def run():
        approved = await authorize("key", _CHECKPOINT)
        assert not cache  # checkpoints are never cached as fresh
        served = await authorize("key", _CHECKPOINT)
        # The stale approval keeps its generation; dispatch rejects it if the deployment moved.
        assert served == approved
        assert served.deployment_generation == "gen-1"
        await authorize.aclose()

    asyncio.run(run())


def test_checkpoint_still_rechecks_while_the_backend_answers(modal_app_module, monkeypatch):
    calls = _counting_client(
        monkeypatch,
        lambda n: _FakeResp(200, {"orgId": "org-1", "deploymentGeneration": f"gen-{n}"}),
    )
    authorize = _new_authorizer(modal_app_module)

    async def run():
        assert (await authorize("key", _CHECKPOINT)).deployment_generation == "gen-1"
        assert (await authorize("key", _CHECKPOINT)).deployment_generation == "gen-2"
        await authorize.aclose()

    asyncio.run(run())
    assert calls["n"] == 2


@pytest.mark.parametrize("status", [401, 402, 403, 404])
@pytest.mark.parametrize("model_id", [_QWEN, _CHECKPOINT])
def test_denial_is_never_answered_from_a_stale_approval(
    modal_app_module, monkeypatch, status, model_id
):
    payload = {"detail": {"code": "invalid_api_key"}} if status == 401 else {}
    _counting_client(
        monkeypatch,
        _approve_then(lambda n: _FakeResp(status, payload) if n == 2 else _FakeResp(503, {})),
    )
    authorize = _new_authorizer(modal_app_module)
    cache, stale, _ = _internals(authorize)

    async def run():
        await authorize("key", model_id)
        _expire_fresh(cache)
        with pytest.raises(HTTPException) as denied:
            await authorize("key", model_id)
        assert denied.value.status_code in (401, 402, 403)
        assert not stale.entries
        # The backend now fails transiently: the denial left nothing stale to serve.
        with pytest.raises(HTTPException) as unavailable:
            await authorize("key", model_id)
        assert unavailable.value.status_code == 503
        await authorize.aclose()

    asyncio.run(run())


def test_denial_from_the_background_refresh_evicts_the_stale_approval(
    modal_app_module, monkeypatch
):
    # Space the retries (~50 ms) so the stale answer is served before the retry lands.
    monkeypatch.setattr(authorization_transport.random, "uniform", lambda *_: 0.2)
    # Approve, then one transient failure (served stale), then the retry is denied.
    _counting_client(
        monkeypatch,
        _approve_then(lambda n: _FakeResp(503, {}) if n == 2 else _FakeResp(403, {})),
    )
    authorize = _new_authorizer(modal_app_module)
    cache, stale, refresh_vars = _internals(authorize)

    async def run():
        approved = await authorize("key", _QWEN)
        _expire_fresh(cache)
        assert await authorize("key", _QWEN) == approved
        (task,) = refresh_vars.nonlocals["_inflight"].values()
        with pytest.raises(HTTPException):
            await asyncio.shield(task)
        assert not stale.entries
        with pytest.raises(HTTPException) as denied:
            await authorize("key", _QWEN)
        assert denied.value.status_code == 403
        await authorize.aclose()

    asyncio.run(run())


def test_background_refresh_replaces_the_stale_entry(modal_app_module, monkeypatch):
    # Space the retries (~50 ms) so the stale answer is served before the retry lands.
    monkeypatch.setattr(authorization_transport.random, "uniform", lambda *_: 0.2)
    _counting_client(
        monkeypatch,
        _approve_then(
            lambda n: _FakeResp(503, {}) if n == 2 else _FakeResp(200, {"orgId": "org-2"})
        ),
    )
    authorize = _new_authorizer(modal_app_module)
    cache, stale, refresh_vars = _internals(authorize)

    async def run():
        first = await authorize("key", _QWEN)
        (key,) = stale.entries
        old_until = stale.entries[key][0]
        _expire_fresh(cache)
        assert await authorize("key", _QWEN) == first
        (task,) = refresh_vars.nonlocals["_inflight"].values()
        refreshed = await asyncio.shield(task)
        assert refreshed.principal.orgId == "org-2"
        assert stale.entries[key][1] == refreshed
        assert stale.entries[key][0] > old_until
        assert cache[key][1] == refreshed
        assert (await authorize("key", _QWEN)).principal.orgId == "org-2"
        await authorize.aclose()

    asyncio.run(run())


def test_window_is_respected(modal_app_module, monkeypatch):
    monkeypatch.setattr(router_wiring, "_AUTH_CACHE_TTL_SECONDS", 0.0)
    monkeypatch.setattr(router_wiring, "_AUTH_STALE_IF_ERROR_SECONDS", 0.2)
    _counting_client(monkeypatch, _approve_then(lambda _n: _FakeResp(503, {})))
    authorize = _new_authorizer(modal_app_module)

    async def run():
        approved = await authorize("key", _QWEN)
        assert await authorize("key", _QWEN) == approved  # inside the window
        await asyncio.sleep(0.25)
        with pytest.raises(HTTPException) as unavailable:
            await authorize("key", _QWEN)  # past it: no decision -> retryable 503
        assert unavailable.value.status_code == 503
        await authorize.aclose()

    asyncio.run(run())


def test_zero_window_disables_stale_if_error(modal_app_module, monkeypatch):
    monkeypatch.setattr(router_wiring, "_AUTH_STALE_IF_ERROR_SECONDS", 0.0)
    _counting_client(monkeypatch, _approve_then(lambda _n: _FakeResp(503, {})))
    authorize = _new_authorizer(modal_app_module)
    cache, stale, _ = _internals(authorize)

    async def run():
        await authorize("key", _QWEN)
        assert not stale.entries
        _expire_fresh(cache)
        with pytest.raises(HTTPException) as unavailable:
            await authorize("key", _QWEN)
        assert unavailable.value.status_code == 503
        await authorize.aclose()

    asyncio.run(run())


def test_slow_backend_serves_stale_after_the_bounded_wait(modal_app_module, monkeypatch):
    monkeypatch.setattr(authorization_stale, "DEFAULT_STALE_WAIT_SECONDS", 0.05)
    gate = asyncio.Event()
    calls = {"n": 0}

    class _SlowClient:
        def __init__(self, *_a, **_k) -> None:
            pass

        async def post(self, _url, json, headers=None):
            calls["n"] += 1
            n = calls["n"]
            if n > 1:
                await gate.wait()  # the second lookup hangs until released
            return _FakeResp(200, {"orgId": f"org-{n}"})

        async def aclose(self) -> None:
            return None

    monkeypatch.setattr(httpx, "AsyncClient", _SlowClient)
    authorize = _new_authorizer(modal_app_module)
    cache, _stale, refresh_vars = _internals(authorize)

    async def run():
        approved = await authorize("key", _QWEN)
        _expire_fresh(cache)
        started = time.monotonic()
        assert await authorize("key", _QWEN) == approved
        assert time.monotonic() - started < 1.0
        gate.set()
        (task,) = refresh_vars.nonlocals["_inflight"].values()
        assert (await asyncio.shield(task)).principal.orgId == "org-2"
        assert (await authorize("key", _QWEN)).principal.orgId == "org-2"
        await authorize.aclose()

    asyncio.run(run())


def test_outage_keeps_single_flight(modal_app_module, monkeypatch):
    calls = _counting_client(monkeypatch, _approve_then(lambda _n: _FakeResp(503, {})), delay=0.01)
    authorize = _new_authorizer(modal_app_module)
    cache, _stale, refresh_vars = _internals(authorize)

    async def run():
        approved = await authorize("key", _QWEN)
        _expire_fresh(cache)
        results = await asyncio.gather(*(authorize("key", _QWEN) for _ in range(50)))
        assert all(result == approved for result in results)
        # 50 callers share one retrying lookup, which is still running in the background.
        assert len(refresh_vars.nonlocals["_inflight"]) == 1
        assert calls["n"] <= 3
        await authorize.aclose()

    asyncio.run(run())


def test_chat_succeeds_through_a_backend_outage_after_a_recent_approval(
    modal_app_module, monkeypatch
):
    _counting_client(monkeypatch, _approve_then(lambda _n: _FakeResp(503, {})))
    authorize = _new_authorizer(modal_app_module)
    cache, _stale, _ = _internals(authorize)
    pool = _CountingPool()
    store = RecordingUsageStore()
    with _base_model_client(authorize, pool, usage_store=store) as client:
        assert _chat(client, Authorization="Bearer fs-user-key").status_code == 200
        _expire_fresh(cache)
        response = _chat(client, Authorization="Bearer fs-user-key")
    assert response.status_code == 200, response.text
    assert pool.generate_calls == 2
    assert [row.principal.orgId for row in store.finalized] == ["org-1", "org-1"]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(None, 120.0), ("", 120.0), ("  ", 120.0), ("0", 0.0), ("45.5", 45.5), ("300", 300.0)],
)
def test_window_setting(raw, expected):
    environ = {} if raw is None else {authorization_stale.STALE_IF_ERROR_ENV: raw}
    assert authorization_stale.stale_if_error_seconds(environ) == expected


@pytest.mark.parametrize("raw", ["-1", "300.5", "nan", "inf", "five"])
def test_invalid_window_setting_fails_boot(raw):
    with pytest.raises(ValueError, match=authorization_stale.STALE_IF_ERROR_ENV):
        authorization_stale.stale_if_error_seconds({authorization_stale.STALE_IF_ERROR_ENV: raw})


def test_window_is_forwarded_to_the_router_secret(modal_app_module):
    assert "FLASH_SERVING_AUTH_STALE_IF_ERROR_SECONDS" in modal_app_module._RUNTIME_SECRET_NAMES


def test_deploy_time_window_parser_does_not_import_fastapi() -> None:
    """modal_app parses the window on the deploy runner, which installs only Modal, python-dotenv
    and httpx (deploy-modal.yml "Install Modal client"): the parser must not pull in FastAPI."""
    import subprocess
    import sys
    from pathlib import Path

    code = """
import builtins
import sys

real_import = builtins.__import__


def blocked_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name == "fastapi" or name.startswith("fastapi."):
        raise ModuleNotFoundError("fastapi is unavailable on the deploy runner")
    return real_import(name, globals, locals, fromlist, level)


builtins.__import__ = blocked_import
from flash.serving.src.http.authorization_stale_config import stale_if_error_seconds

assert stale_if_error_seconds({}) == 120.0
assert "fastapi" not in sys.modules
assert "flash.serving.src.http.authorization_transport" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_ended_lookups_leave_no_stale_logging_state() -> None:
    """Every distinct key served stale during an outage is forgotten once its lookup ends, so
    ``logged`` stays bounded like ``entries`` (Codex review: 100 keys, max_entries=1)."""
    import asyncio
    import time

    from flash.serving.src.http.authorization_stale import StaleIfError
    from flash.serving.src.http.authorization_transport import TransientAuthorizationError

    async def run() -> StaleIfError:
        stale = StaleIfError(60.0, max_entries=1, wait_seconds=0.01)
        for n in range(100):
            key = ("api-key", f"model-{n}", "scope")
            stale.approve(key, time.monotonic(), {"ok": n})  # expired as fresh, inside the window
            stale.begin(key)
            on_transient = stale.on_transient(key)

            async def failing() -> None:
                raise TransientAuthorizationError("backend down")

            task = asyncio.ensure_future(failing())
            assert await stale.await_lookup(key, task) == {"ok": n}  # served stale, logged
            stale.end(key, on_transient)
        return stale

    stale = asyncio.run(run())
    assert len(stale.entries) <= 1
    assert stale.logged == set()
    assert stale.degraded == {}
