"""Flash Pool control plane against fake workers over real HTTP: routing, scale-up from zero,
503 + Retry-After, idle close, migration on worker loss, scale-down and auth."""

from __future__ import annotations

import time

import pytest
from fastapi import FastAPI, Header, HTTPException
from fastapi.testclient import TestClient

from flash.server.platform.deps import require_key
from flash.server.pool import manager as pool_manager
from flash.server.pool import store
from flash.server.pool.config import settings
from flash.server.pool.manager import PoolManager
from flash.server.pool.tokens import session_token
from flash.server.routes import pool as pool_routes
from tests._helpers.pool_worker import FakeProvisioner, FakeWorker

MODEL = "Qwen/Qwen3.5-9B-Base"
INTERNAL_KEY = "test-internal-key"


@pytest.fixture
def pool_env(tmp_path, monkeypatch):
    monkeypatch.setenv("FLASH_POOL_DB", str(tmp_path / "pool.db"))
    monkeypatch.setenv("FREESOLO_INTERNAL_KEY", INTERNAL_KEY)
    monkeypatch.setenv("FLASH_POOL_MODELS", f"{MODEL}:max=2:sessions=2")
    monkeypatch.setenv("FLASH_POOL_WORKER_SCHEME", "http")
    monkeypatch.setenv("FLASH_POOL_SETTLE_INTERVAL_SECONDS", "0")
    monkeypatch.delenv("FLASH_STANDALONE", raising=False)
    monkeypatch.delenv("FLASH_POOL_STATIC_WORKERS", raising=False)
    monkeypatch.setattr(
        "flash.server.billing.charges.precheck_training_run", lambda **_: {"ok": True}
    )
    store.reset_for_tests()
    yield
    pool_manager.set_manager(None)
    store.reset_for_tests()


@pytest.fixture
def provisioner(pool_env):
    fake = FakeProvisioner()
    charges: list[dict] = []
    mgr = PoolManager(
        provisioners=[fake],
        launch_in_thread=False,
        post_charge=lambda body: charges.append(body) or {"amountCents": body["costCents"]},
    )
    mgr.charges = charges
    pool_manager.set_manager(mgr)
    yield fake
    fake.stop_all()


@pytest.fixture
def api(pool_env):
    app = FastAPI()
    app.include_router(pool_routes.router)

    def fake_key(authorization: str | None = Header(default=None)) -> dict:
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(401, "invalid or missing API key")
        token = authorization.removeprefix("Bearer ")
        if token == INTERNAL_KEY:
            return {"id": 99, "auth_kind": "internal"}
        return {"id": 1, "auth_kind": "freesolo_api_key", "org_id": token.removeprefix("user-")}

    app.dependency_overrides[require_key] = fake_key
    return TestClient(app)


def _as(org: str) -> dict:
    return {"Authorization": f"Bearer user-{org}"}


def _static_worker(monkeypatch, *workers: FakeWorker) -> None:
    import json

    monkeypatch.setenv(
        "FLASH_POOL_STATIC_WORKERS",
        json.dumps(
            [{"worker_id": w.worker_id, "base_model": MODEL, "url": w.url} for w in workers]
        ),
    )


def test_min_zero_returns_503_then_scales_up_and_opens(api, provisioner):
    first = api.post("/v1/pool/sessions", json={"base_model": MODEL}, headers=_as("org-a"))
    assert first.status_code == 503
    assert first.headers["Retry-After"] == "30"
    assert first.json()["detail"]["code"] == "pool_warming"
    assert first.json()["detail"]["queue_position"] == 1
    second = api.post("/v1/pool/sessions", json={"base_model": MODEL}, headers=_as("org-b"))
    assert second.json()["detail"]["queue_position"] == 2
    assert not provisioner.launched  # nothing warm by default: min=0 rents nothing up front

    mgr = pool_manager.manager()
    mgr.tick()  # demand -> launch (booting); address + health in the same tick
    assert len(provisioner.launched) == 1
    mgr.tick()
    (worker,) = store.workers(base_model=MODEL)
    assert worker["state"] == "ready"

    opened = api.post("/v1/pool/sessions", json={"base_model": MODEL}, headers=_as("org-a"))
    assert opened.status_code == 200, opened.text
    body = opened.json()
    assert body["url"] == worker["url"]
    assert body["token"] == session_token(body["session_id"], "org-a")
    assert body["expires_at"] > time.time()
    fake = next(iter(provisioner.workers.values()))
    assert fake.created[0]["org_id"] == "org-a"
    assert fake.created[0]["lora_rank"] == 32


def test_no_scale_up_while_a_worker_is_booting_and_never_past_max(api, provisioner, monkeypatch):
    monkeypatch.setenv("FLASH_POOL_MODELS", f"{MODEL}:max=1")
    api.post("/v1/pool/sessions", json={"base_model": MODEL}, headers=_as("org-a"))
    mgr = pool_manager.manager()
    mgr.scale(settings())
    mgr.scale(settings())
    assert len(provisioner.launched) == 1


def test_min_floor_keeps_warm_workers_without_demand(pool_env, provisioner, monkeypatch):
    monkeypatch.setenv("FLASH_POOL_MODELS", f"{MODEL}:min=1:max=2")
    pool_manager.manager().tick()
    assert len(provisioner.launched) == 1


def test_routing_prefers_org_affinity_then_least_loaded(api, provisioner, monkeypatch):
    a = FakeWorker("pw-aaaa").start()
    b = FakeWorker("pw-bbbb").start()
    try:
        _static_worker(monkeypatch, a, b)
        monkeypatch.setenv("FLASH_POOL_MODELS", f"{MODEL}:max=2:sessions=3")
        pool_manager.manager().tick()
        first = api.post("/v1/pool/sessions", json={"base_model": MODEL}, headers=_as("org-a"))
        second = api.post("/v1/pool/sessions", json={"base_model": MODEL}, headers=_as("org-b"))
        third = api.post("/v1/pool/sessions", json={"base_model": MODEL}, headers=_as("org-a"))
        urls = [r.json()["url"] for r in (first, second, third)]
        assert urls[0] != urls[1]  # least loaded: the second org lands on the empty worker
        assert urls[2] == urls[0]  # affinity: the org's next session joins its worker
    finally:
        a.stop()
        b.stop()


def test_full_workers_answer_pool_full(api, provisioner, monkeypatch):
    a = FakeWorker("pw-aaaa").start()
    try:
        _static_worker(monkeypatch, a)
        monkeypatch.setenv("FLASH_POOL_MODELS", f"{MODEL}:max=1:sessions=1")
        pool_manager.manager().tick()
        ok = api.post("/v1/pool/sessions", json={"base_model": MODEL}, headers=_as("org-a"))
        assert ok.status_code == 200
        full = api.post("/v1/pool/sessions", json={"base_model": MODEL}, headers=_as("org-b"))
        assert full.status_code == 503
        assert full.json()["detail"]["code"] == "pool_full"
        assert "Retry-After" in full.headers
    finally:
        a.stop()


def test_hold_waits_for_a_worker(api, provisioner, monkeypatch):
    monkeypatch.setattr(pool_routes, "POLL_WHILE_HOLDING_S", 0.05)
    calls = {"n": 0}
    real_sleep = time.sleep

    def sleep_and_warm(seconds):
        calls["n"] += 1
        if calls["n"] == 1:
            pool_manager.manager().tick()
            pool_manager.manager().tick()
        real_sleep(seconds)

    monkeypatch.setattr(pool_routes.time, "sleep", sleep_and_warm)
    held = api.post(
        "/v1/pool/sessions", json={"base_model": MODEL, "wait_seconds": 5}, headers=_as("org-a")
    )
    assert held.status_code == 200, held.text


def test_idle_session_is_saved_and_closed(api, provisioner, monkeypatch):
    a = FakeWorker("pw-aaaa").start()
    try:
        _static_worker(monkeypatch, a)
        mgr = pool_manager.manager()
        mgr.tick()
        opened = api.post("/v1/pool/sessions", json={"base_model": MODEL}, headers=_as("org-a"))
        session_id = opened.json()["session_id"]
        hb = api.post(f"/v1/pool/sessions/{session_id}/heartbeat", headers=_as("org-a"))
        assert hb.status_code == 200
        store.update_session(session_id, last_activity_at=time.time() - 3600)
        mgr.tick()
        assert a.deleted == [(session_id, True)]
        row = store.session(session_id)
        assert row["state"] == "closed"
        assert row["close_reason"] == "idle"
        assert row["checkpoint"] == f"pool://pw-aaaa/{session_id}/final"
        gone = api.post(f"/v1/pool/sessions/{session_id}/heartbeat", headers=_as("org-a"))
        assert gone.status_code == 409
    finally:
        a.stop()


def test_usage_counts_as_activity(api, provisioner, monkeypatch):
    a = FakeWorker("pw-aaaa").start()
    try:
        _static_worker(monkeypatch, a)
        mgr = pool_manager.manager()
        mgr.tick()
        session_id = api.post(
            "/v1/pool/sessions", json={"base_model": MODEL}, headers=_as("org-a")
        ).json()["session_id"]
        store.update_session(session_id, last_activity_at=0)
        a.add_usage(session_id, "train", 100)
        mgr.run_billing(settings())
        assert store.session(session_id)["last_activity_at"] > 0
    finally:
        a.stop()


def test_preempted_worker_migrates_sessions_from_last_checkpoint(api, provisioner):
    api.post("/v1/pool/sessions", json={"base_model": MODEL}, headers=_as("org-a"))
    mgr = pool_manager.manager()
    mgr.tick()
    mgr.tick()
    opened = api.post("/v1/pool/sessions", json={"base_model": MODEL}, headers=_as("org-a"))
    session_id = opened.json()["session_id"]
    (first_vm,) = provisioner.workers
    provisioner.workers[first_vm].checkpoints[session_id] = "pool://ckpt/step-7"
    mgr.tick()  # health reports the session's last durable checkpoint
    assert store.session(session_id)["checkpoint"] == "pool://ckpt/step-7"

    provisioner.dead.add(first_vm)  # Spot preemption
    mgr.tick()  # lost -> sessions migrating, demand -> launch a replacement
    assert store.session(session_id)["state"] == "migrating"
    assert first_vm in provisioner.terminated
    mgr.tick()  # the replacement turns ready and the session is re-created on it
    mgr.tick()
    row = store.session(session_id)
    assert row["state"] == "active"
    assert row["migrations"] == 1
    second = provisioner.workers[f"vm-{row['worker_id']}"]
    assert second.created[-1]["init_from"] == "pool://ckpt/step-7"
    again = api.get(f"/v1/pool/sessions/{session_id}", headers=_as("org-a")).json()
    assert again["url"] == second.url
    assert again["token"] == opened.json()["token"]  # the token binds the session, not the VM


def test_lost_worker_without_checkpoint_restarts_from_init_and_says_so(
    api, provisioner, monkeypatch
):
    a = FakeWorker("pw-aaaa").start()
    b = FakeWorker("pw-bbbb").start()
    try:
        _static_worker(monkeypatch, a, b)
        monkeypatch.setenv("FLASH_POOL_MODELS", f"{MODEL}:max=2:sessions=1")
        mgr = pool_manager.manager()
        mgr.tick()
        opened = api.post(
            "/v1/pool/sessions",
            json={"base_model": MODEL, "init_from": "pool://seed"},
            headers=_as("org-a"),
        ).json()
        host = a if a.created else b
        other = b if host is a else a
        store.update_worker(host.worker_id, state="unhealthy", empty_since=time.time() - 600)
        host.healthy = False
        mgr.tick()
        row = store.session(opened["session_id"])
        assert row["state"] == "active"
        assert row["worker_id"] == other.worker_id
        assert other.created[-1]["init_from"] == "pool://seed"
        assert "starting weights" in row["notice"]
    finally:
        a.stop()
        b.stop()


def test_operator_drain_saves_then_migrates(api, provisioner, monkeypatch):
    a = FakeWorker("pw-aaaa").start()
    b = FakeWorker("pw-bbbb").start()
    try:
        _static_worker(monkeypatch, a, b)
        monkeypatch.setenv("FLASH_POOL_MODELS", f"{MODEL}:max=2:sessions=1")
        mgr = pool_manager.manager()
        mgr.tick()
        sid = api.post(
            "/v1/pool/sessions", json={"base_model": MODEL}, headers=_as("org-a")
        ).json()["session_id"]
        host = a if a.created else b
        other = b if host is a else a
        assert mgr.drain(host.worker_id) == 1
        assert host.deleted == [(sid, True)]
        assert other.created[-1]["init_from"] == f"pool://{host.worker_id}/{sid}/final"
    finally:
        a.stop()
        b.stop()


def test_idle_worker_scales_down_to_the_floor(api, provisioner, monkeypatch):
    monkeypatch.setenv("FLASH_POOL_WORKER_IDLE_SECONDS", "60")
    api.post("/v1/pool/sessions", json={"base_model": MODEL}, headers=_as("org-a"))
    mgr = pool_manager.manager()
    mgr.tick()
    mgr.tick()
    store.clear_waiter("org-a", MODEL)
    (worker,) = store.workers(base_model=MODEL)
    assert worker["state"] == "ready"
    mgr.tick()
    assert store.worker(worker["worker_id"])["state"] == "ready"  # inside the idle window
    store.update_worker(worker["worker_id"], empty_since=time.time() - 120)
    mgr.tick()
    assert store.worker(worker["worker_id"])["state"] == "terminated"
    assert provisioner.terminated == [worker["instance_id"]]


def test_worker_with_sessions_is_not_scaled_down(api, provisioner, monkeypatch):
    monkeypatch.setenv("FLASH_POOL_WORKER_IDLE_SECONDS", "0")
    api.post("/v1/pool/sessions", json={"base_model": MODEL}, headers=_as("org-a"))
    mgr = pool_manager.manager()
    mgr.tick()
    mgr.tick()
    assert api.post(
        "/v1/pool/sessions", json={"base_model": MODEL}, headers=_as("org-a")
    ).is_success
    store.clear_waiter("org-a", MODEL)
    mgr.tick()
    assert store.workers(base_model=MODEL)[0]["state"] == "ready"


def test_failed_launch_backs_off(api, pool_env):
    fake = FakeProvisioner(refuse=True)
    mgr = PoolManager(provisioners=[fake], launch_in_thread=False)
    pool_manager.set_manager(mgr)
    api.post("/v1/pool/sessions", json={"base_model": MODEL}, headers=_as("org-a"))
    mgr.tick()
    mgr.tick()
    rows = store.workers(base_model=MODEL, states=("failed",))
    assert len(rows) == 1
    assert "no slot" in rows[0]["detail"]


def test_orphan_pool_vms_are_swept(pool_env):
    fake = FakeProvisioner()
    mgr = PoolManager(provisioners=[fake], launch_in_thread=False)
    from flash.server.pool.provisioners import WorkerLaunch

    fake.launch(WorkerLaunch("pw-orphan", MODEL, "H100", "img", "cmd", 8443, 4))
    try:
        assert mgr.sweep_orphans(settings()) == 1
        assert fake.terminated == ["vm-pw-orphan"]
    finally:
        fake.stop_all()


def test_auth_and_org_isolation(api, provisioner, monkeypatch):
    a = FakeWorker("pw-aaaa").start()
    try:
        _static_worker(monkeypatch, a)
        pool_manager.manager().tick()
        assert api.post("/v1/pool/sessions", json={"base_model": MODEL}).status_code == 401
        internal = {"Authorization": f"Bearer {INTERNAL_KEY}"}
        no_org = api.post("/v1/pool/sessions", json={"base_model": MODEL}, headers=internal)
        assert no_org.status_code == 400
        sid = api.post(
            "/v1/pool/sessions", json={"base_model": MODEL}, headers=_as("org-a")
        ).json()["session_id"]
        assert api.get(f"/v1/pool/sessions/{sid}", headers=_as("org-b")).status_code == 404
        assert api.delete(f"/v1/pool/sessions/{sid}", headers=_as("org-b")).status_code == 404
        proxied = api.get(
            f"/v1/pool/sessions/{sid}", headers={**internal, "X-Freesolo-Org-Id": "org-a"}
        )
        assert proxied.status_code == 200
        assert [
            s["session_id"]
            for s in api.get("/v1/pool/sessions", headers=_as("org-b")).json()["sessions"]
        ] == []
        listed = api.get("/v1/pool/sessions", headers=_as("org-a")).json()["sessions"]
        assert [s["session_id"] for s in listed] == [sid]
        assert "token" not in listed[0]
        closed = api.delete(f"/v1/pool/sessions/{sid}?save=false", headers=_as("org-a"))
        assert closed.json()["state"] == "closed"
        assert a.deleted == [(sid, False)]
    finally:
        a.stop()


def test_session_token_drives_the_worker_and_admin_token_cannot_be_forged(
    api, provisioner, monkeypatch
):
    from flash.pool.broker import PoolSession

    a = FakeWorker("pw-aaaa").start()
    try:
        _static_worker(monkeypatch, a)
        pool_manager.manager().tick()
        body = api.post(
            "/v1/pool/sessions", json={"base_model": MODEL}, headers=_as("org-a")
        ).json()
        session = PoolSession.from_response(body, api=None)
        assert session.call("forward_backward", {"x": 1}, timeout=5)["echo"]["seq_id"] == 0
        forged = PoolSession.from_response(
            {**body, "token": session_token(body["session_id"], "org-b")}, None
        )
        from flash.client.http import ApiError

        with pytest.raises(ApiError):
            forged.submit("forward_backward", {})
    finally:
        a.stop()


def test_validation_and_disabled_models(api, provisioner):
    assert (
        api.post(
            "/v1/pool/sessions", json={"base_model": "Qwen/Nope"}, headers=_as("o")
        ).status_code
        == 400
    )
    assert (
        api.post(
            "/v1/pool/sessions", json={"base_model": MODEL, "lora_rank": 0}, headers=_as("o")
        ).status_code
        == 400
    )
    assert (
        api.post(
            "/v1/pool/sessions", json={"base_model": MODEL, "optimizer": "lion"}, headers=_as("o")
        ).status_code
        == 400
    )
    assert (
        api.post(
            "/v1/pool/sessions", json={"base_model": MODEL, "lora_rank": "8"}, headers=_as("o")
        ).status_code
        == 400
    )


def test_pool_disabled_is_404(api, monkeypatch):
    monkeypatch.setenv("FLASH_POOL_MODELS", "")
    assert api.get("/v1/pool/models", headers=_as("o")).status_code == 404


def test_insufficient_balance_is_refused(api, provisioner, monkeypatch):
    from flash.server.billing.charges import PrecheckError, PrecheckFailureSource

    def broke(**_):
        raise PrecheckError(
            source=PrecheckFailureSource.HTTP, status_code=402, public_detail="no money"
        )

    monkeypatch.setattr("flash.server.billing.charges.precheck_training_run", broke)
    refused = api.post("/v1/pool/sessions", json={"base_model": MODEL}, headers=_as("org-a"))
    assert refused.status_code == 402
    assert refused.json()["detail"]["code"] == "insufficient_balance"
    assert not store.waiting(MODEL)


def test_models_lists_prices_and_capacity(api, provisioner):
    models = api.get("/v1/pool/models", headers=_as("o")).json()["models"]
    (model,) = models
    assert model["base_model"] == MODEL
    assert model["min_workers"] == 0
    assert model["warm_workers"] == 0
    assert set(model["prices_usd_per_1m_tokens"]) == {
        "prefill",
        "cached_prefill",
        "sample",
        "train",
    }


def test_failed_close_stays_closing_and_is_retried(api, provisioner, monkeypatch):
    a = FakeWorker("pw-aaaa").start()
    try:
        _static_worker(monkeypatch, a)
        mgr = pool_manager.manager()
        mgr.tick()
        sid = api.post(
            "/v1/pool/sessions", json={"base_model": MODEL}, headers=_as("org-a")
        ).json()["session_id"]
        real_route = a._route

        def flaky(method, path, query, body, auth):
            if method == "DELETE":
                return 503, {"detail": "busy"}
            return real_route(method, path, query, body, auth)

        a._route = flaky
        pending = api.delete(f"/v1/pool/sessions/{sid}", headers=_as("org-a")).json()
        assert pending["state"] == "closing"
        a._route = real_route
        mgr.tick()
        row = store.session(sid)
        assert row["state"] == "closed"
        assert row["close_reason"] == "closed by user"
        assert a.deleted == [(sid, True)]
    finally:
        a.stop()


def test_a_reservation_blocks_scale_down_and_a_draining_worker_takes_none(pool_env, monkeypatch):
    store.insert_worker(
        worker_id="pw-r", base_model=MODEL, provider="nebius", url="http://x", state="ready"
    )
    store.insert_session(
        session_id="ps-r",
        org_id="o",
        base_model=MODEL,
        lora_rank=8,
        optimizer="adamw",
        state="opening",
    )
    assert store.reserve_on("ps-r", "pw-r")
    assert not store.drain_if_empty("pw-r", "idle")  # the opening reservation pins the worker
    store.execute("UPDATE pool_sessions SET worker_id = NULL WHERE session_id = 'ps-r'")
    assert store.drain_if_empty("pw-r", "idle")
    assert not store.reserve_on("ps-r", "pw-r")  # a draining worker accepts no reservation


def test_usage_is_collected_before_a_worker_is_scaled_down(api, provisioner, monkeypatch):
    monkeypatch.setenv("FLASH_POOL_WORKER_IDLE_SECONDS", "60")
    api.post("/v1/pool/sessions", json={"base_model": MODEL}, headers=_as("org-a"))
    mgr = pool_manager.manager()
    mgr.tick()
    mgr.tick()
    store.clear_waiter("org-a", MODEL)
    (worker,) = store.workers(base_model=MODEL)
    fake = provisioner.workers[worker["instance_id"]]
    fake.add_usage("ps-gone", "train", 1000, org_id="org-a")
    store.update_worker(worker["worker_id"], empty_since=time.time() - 120)
    mgr.scale(settings())
    assert store.worker(worker["worker_id"])["state"] == "terminated"
    assert store.row("SELECT COUNT(*) AS n FROM pool_usage_events")["n"] == 1


def test_close_during_migration_wins(pool_env):
    from flash.server.pool import sessions as pool_sessions

    store.insert_worker(
        worker_id="pw-d",
        base_model=MODEL,
        provider="static",
        url="http://dest",
        state="ready",
        last_health_at=time.time(),
    )
    store.insert_session(
        session_id="ps-m",
        org_id="o",
        base_model=MODEL,
        lora_rank=8,
        optimizer="adamw",
        state="migrating",
    )
    deleted = []

    class Racing:
        def create_session(self, **_):
            store.update_session("ps-m", state="closed", closed_at=time.time())

        def delete_session(self, session_id, *, save):
            deleted.append((session_id, save))
            return {}

    placed = pool_sessions.place_migrating(settings(), client_factory=lambda row: Racing())
    assert placed == 0
    assert store.session("ps-m")["state"] == "closed"
    assert deleted == [("ps-m", False)]


def test_removed_static_worker_evacuates_its_sessions(api, provisioner, monkeypatch):
    a = FakeWorker("pw-aaaa").start()
    b = FakeWorker("pw-bbbb").start()
    try:
        _static_worker(monkeypatch, a)
        mgr = pool_manager.manager()
        mgr.tick()
        sid = api.post(
            "/v1/pool/sessions", json={"base_model": MODEL}, headers=_as("org-a")
        ).json()["session_id"]
        _static_worker(monkeypatch, b)
        mgr.tick()
        mgr.tick()
        row = store.session(sid)
        assert a.deleted == [(sid, True)]
        assert row["state"] == "active"
        assert row["worker_id"] == "pw-bbbb"
        assert b.created[-1]["init_from"] == f"pool://pw-aaaa/{sid}/final"
    finally:
        a.stop()
        b.stop()


def test_orphan_sweep_matches_provider_and_instance(pool_env):
    fake = FakeProvisioner()
    mgr = PoolManager(provisioners=[fake], launch_in_thread=False)
    from flash.server.pool.provisioners import WorkerLaunch

    fake.launch(WorkerLaunch("pw-live", MODEL, "H100", "img", "cmd", 8443, 4))
    fake.launch(WorkerLaunch("pw-wait", MODEL, "H100", "img", "cmd", 8443, 4))
    # pw-live is tracked under another provider (a Lambda fallback after a late Nebius create)
    store.insert_worker(
        worker_id="pw-live",
        base_model=MODEL,
        provider="lambda",
        instance_id="lambda-1",
        state="ready",
    )
    store.insert_worker(worker_id="pw-wait", base_model=MODEL, provider="nebius", state="launching")
    try:
        assert mgr.sweep_orphans(settings()) == 1
        assert fake.terminated == ["vm-pw-live"]
    finally:
        fake.stop_all()


def test_pool_loop_cancel_waits_for_the_running_tick(pool_env, monkeypatch):
    import asyncio
    import threading

    started, finished = threading.Event(), threading.Event()

    class SlowManager:
        def tick(self):
            started.set()
            time.sleep(0.3)
            finished.set()

        def join_launches(self, timeout):
            return None

    pool_manager.set_manager(SlowManager())

    async def run():
        task = asyncio.create_task(pool_manager.pool_loop())
        await asyncio.to_thread(started.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return finished.is_set()

    assert asyncio.run(run())


def test_ambiguous_create_removes_the_stray_copy(api, provisioner, monkeypatch):
    a = FakeWorker("pw-aaaa").start()
    try:
        _static_worker(monkeypatch, a)
        monkeypatch.setenv("FLASH_POOL_MODELS", f"{MODEL}:max=1")
        pool_manager.manager().tick()
        real_route = a._route
        state = {"lost": True}

        def created_then_lost(method, path, query, body, auth):
            if method == "DELETE" and state["lost"]:
                return 503, {"detail": "still busy"}  # the first cleanup fails too
            status, payload = real_route(method, path, query, body, auth)
            if method == "POST" and path == "/v1/pool/sessions" and state["lost"]:
                return 502, {"detail": "response lost"}  # created, but the plane never knew
            return status, payload

        a._route = created_then_lost
        refused = api.post("/v1/pool/sessions", json={"base_model": MODEL}, headers=_as("org-a"))
        assert refused.status_code == 503
        (sid,) = list(a.sessions)  # the untracked copy the lost response left behind
        assert [s["session_id"] for s in store.strays()] == [sid]
        state["lost"] = False
        store.update_worker("pw-aaaa", health_failures=0)
        pool_manager.manager().tick()  # clean_strays retries the delete
        assert sid not in a.sessions
        assert (sid, False) in a.deleted
        assert not store.strays()
    finally:
        a.stop()


def test_unpaid_org_closes_every_session(pool_env):
    for n in range(205):
        store.insert_session(
            session_id=f"ps-{n}",
            org_id="org-a",
            base_model=MODEL,
            lora_rank=8,
            optimizer="adamw",
            state="active",
        )
    mgr = PoolManager(provisioners=[], launch_in_thread=False)
    assert mgr.close_org_sessions("org-a", reason="insufficient_balance") == 205


def test_close_during_evacuation_is_not_migrated(pool_env):
    from flash.server.pool import sessions as pool_sessions

    store.insert_worker(
        worker_id="pw-src", base_model=MODEL, provider="static", url="http://src", state="ready"
    )
    store.insert_session(
        session_id="ps-e",
        org_id="o",
        base_model=MODEL,
        lora_rank=8,
        optimizer="adamw",
        worker_id="pw-src",
        state="active",
    )

    class ClosesMeanwhile:
        def delete_session(self, session_id, *, save):
            store.update_session(session_id, state="closed", closed_at=time.time())
            return {"checkpoint": "pool://x"}

    moved = pool_sessions.evacuate(
        store.worker("pw-src"), reachable=True, client_factory=lambda row: ClosesMeanwhile()
    )
    assert moved == 0
    assert store.session("ps-e")["state"] == "closed"


def test_workers_of_a_removed_model_are_retired_once_empty(api, provisioner, monkeypatch):
    api.post("/v1/pool/sessions", json={"base_model": MODEL}, headers=_as("org-a"))
    mgr = pool_manager.manager()
    mgr.tick()
    mgr.tick()
    (worker,) = store.workers(base_model=MODEL)
    monkeypatch.setenv("FLASH_POOL_MODELS", "Qwen/Qwen3.5-0.8B-Base:max=1")
    mgr.tick()
    assert store.worker(worker["worker_id"])["state"] == "terminated"
    assert provisioner.terminated == [worker["instance_id"]]


def test_abandoned_opening_reservation_is_released_and_cleaned(api, provisioner, monkeypatch):
    a = FakeWorker("pw-aaaa").start()
    try:
        _static_worker(monkeypatch, a)
        monkeypatch.setenv("FLASH_POOL_MODELS", f"{MODEL}:max=1:sessions=1")
        mgr = pool_manager.manager()
        mgr.tick()
        store.insert_session(
            session_id="ps-dead",
            org_id="o",
            base_model=MODEL,
            lora_rank=8,
            optimizer="adamw",
            worker_id="pw-aaaa",
            state="opening",
            created_at=time.time() - 3600,
        )
        a.sessions["ps-dead"] = {"org_id": "o"}  # the worker did create it before the crash
        full = api.post("/v1/pool/sessions", json={"base_model": MODEL}, headers=_as("org-a"))
        assert full.status_code == 503  # the dead reservation holds the only slot
        mgr.tick()
        assert store.session("ps-dead") is None
        assert "ps-dead" not in a.sessions
        mgr.tick()  # the next health report shows the freed slot
        ok = api.post("/v1/pool/sessions", json={"base_model": MODEL}, headers=_as("org-a"))
        assert ok.status_code == 200
    finally:
        a.stop()


def test_drain_waits_for_an_in_flight_create_then_evacuates_it(api, provisioner, monkeypatch):
    monkeypatch.setenv("FLASH_POOL_MODELS", f"{MODEL}:min=2:max=2:sessions=1")
    mgr = pool_manager.manager()
    for _ in range(3):
        mgr.tick()
    first, second = store.workers(base_model=MODEL)
    assert {first["state"], second["state"]} == {"ready"}
    store.insert_session(
        session_id="ps-race",
        org_id="o",
        base_model=MODEL,
        lora_rank=8,
        optimizer="adamw",
        worker_id=first["worker_id"],
        state="opening",
    )
    mgr.drain(first["worker_id"])
    assert store.worker(first["worker_id"])["state"] == "draining"
    assert provisioner.terminated == []  # the create is still in flight
    # the create lands on the draining worker
    provisioner.workers[first["instance_id"]].sessions["ps-race"] = {"org_id": "o"}
    store.update_session("ps-race", state="active")
    mgr.tick()
    mgr.tick()
    assert store.session("ps-race")["worker_id"] == second["worker_id"]
    assert store.session("ps-race")["state"] == "active"
    assert provisioner.terminated == [first["instance_id"]]


def test_workers_stay_managed_after_their_provider_leaves_the_preferences(pool_env, monkeypatch):
    fake = FakeProvisioner()
    credentials = {"nebius": True}
    monkeypatch.setattr(
        pool_manager,
        "configured_provisioners",
        lambda names: [fake] if "nebius" in names and credentials["nebius"] else [],
    )
    monkeypatch.setenv("FLASH_POOL_PROVIDERS", "lambda")
    mgr = PoolManager(launch_in_thread=False, post_charge=lambda body: None)
    config = mgr.settings_fn()
    assert mgr.provisioners(config) == []
    for worker_id in ("pw-keep1", "pw-keep2"):
        store.insert_worker(
            worker_id=worker_id,
            base_model=MODEL,
            provider="nebius",
            instance_id=f"vm-{worker_id}",
            state="ready",
        )
    mgr._retire(config, store.worker("pw-keep1"), reason="test", reachable=False)
    assert fake.terminated == ["vm-pw-keep1"]
    assert store.worker("pw-keep1")["state"] == "terminated"
    credentials["nebius"] = False  # no way to terminate: stays draining for a retry
    mgr._retire(config, store.worker("pw-keep2"), reason="test", reachable=False)
    assert store.worker("pw-keep2")["state"] == "draining"
