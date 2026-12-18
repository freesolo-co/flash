"""Zero-downtime serving-host deploys: the fleet control lease, drain and worker handover."""

import asyncio
import re
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from flash.serving.vm import control_lease
from flash.serving.vm import host as host_module
from flash.serving.vm import lambda_pool as lambda_pool_module
from flash.serving.vm.control_lease import ControlLease
from flash.serving.vm.lambda_pool import LambdaPool, Replica
from flash.serving.vm.ledger import open_database

MODEL = "Qwen/Qwen3.5-9B"
REV = "a" * 40
DEPLOY = Path(__file__).resolve().parents[2] / "deploy" / "vm-serving"


def run(coro):
    return asyncio.run(coro)


# ---- control lease --------------------------------------------------------------------------------
def test_one_holder_at_a_time_across_processes_and_release_hands_over(tmp_path):
    path = str(tmp_path / "main.db")
    now = [1000.0]
    old = ControlLease(open_database(path), holder="old", clock=lambda: now[0])
    new = ControlLease(open_database(path), holder="new", clock=lambda: now[0])
    assert old.acquire() is True
    assert new.acquire() is False
    now[0] += control_lease.TTL_SECONDS - 1
    assert old.acquire() is True  # renewal
    now[0] += control_lease.TTL_SECONDS - 1
    assert new.acquire() is False  # renewed, still live
    old.release()
    assert new.acquire() is True
    assert old.acquire() is False
    old.release()  # not the holder: a no-op
    assert new.acquire() is True


def test_a_crashed_holder_expires(tmp_path):
    path = str(tmp_path / "main.db")
    now = [1000.0]
    crashed = ControlLease(open_database(path), holder="crashed", clock=lambda: now[0])
    new = ControlLease(open_database(path), holder="new", clock=lambda: now[0])
    assert crashed.acquire() is True
    now[0] += control_lease.TTL_SECONDS + 1
    assert new.acquire() is True
    assert crashed.acquire() is False


# ---- engine pool handover ---------------------------------------------------------------------------
def make_host(tmp_path, monkeypatch, **kwargs):
    host = host_module.VmEnginePool(
        environment="main",
        revision=kwargs.pop("revision", REV),
        credentials={},
        database_path=str(tmp_path / "main.db"),
        lambda_control=True,
        deepseek_scaler=False,
        lambda_api=SimpleNamespace(),
        modal_engine=lambda model: None,
        deepinfer=SimpleNamespace(aclose=lambda: asyncio.sleep(0)),
    )
    controls = []

    async def fake_control():
        controls.append(host)
        host.active = True
        host._settled.set()
        await asyncio.Event().wait()

    host._control = fake_control
    return host, controls


def fast_lease(monkeypatch):
    monkeypatch.setattr(control_lease, "POLL_SECONDS", 0.01)
    monkeypatch.setattr(control_lease, "RENEW_SECONDS", 0.01)


def test_the_new_process_waits_then_takes_control_when_the_old_one_drains(tmp_path, monkeypatch):
    fast_lease(monkeypatch)

    async def go():
        old, old_controls = make_host(tmp_path, monkeypatch)
        new, new_controls = make_host(tmp_path, monkeypatch, revision="b" * 40)
        await old.start()
        await asyncio.sleep(0.05)
        assert old.leading
        assert old_controls == [old]
        await new.start()
        await asyncio.sleep(0.05)
        assert new.standby
        assert not new.leading
        assert new_controls == []

        old.begin_drain()
        assert old.draining
        assert not old.leading
        await asyncio.sleep(0.05)
        assert all(task.done() for task in old._tasks + old._control_tasks)
        assert new.leading
        assert not new.standby
        assert new_controls == [new]
        await old.aclose()
        await new.aclose()
        assert new.lease.acquire() is not None  # released at close: anyone may take it

    run(go())


def test_a_draining_process_routes_without_shared_capacity_writes(tmp_path, monkeypatch):
    async def go():
        host, _ = make_host(tmp_path, monkeypatch)
        host.active = host.leading = True

        async def must_not_run(model):
            raise AssertionError("shared capacity touched while draining")

        host.capacity.choose = must_not_run
        host.begin_drain()
        assert await host._choose(MODEL) == "modal"  # no worker of its own
        replica = Replica("w", MODEL, REV, None)
        replica.ready = True
        host.pools[MODEL].replicas["w"] = replica
        assert await host._choose(MODEL) == "lambda"  # in-flight retries stay on its workers

    run(go())


def test_standby_requests_wait_for_the_handover(tmp_path, monkeypatch):
    async def go():
        host, _ = make_host(tmp_path, monkeypatch)
        host.standby = True

        async def lambda_choice(model):
            return "lambda"

        host.capacity.choose = lambda_choice
        host.pools[MODEL].maximum = 2
        choice = asyncio.create_task(host._choose(MODEL))
        await asyncio.sleep(0.02)
        assert not choice.done()
        host.standby, host.leading, host.active = False, True, True
        host._settled.set()
        assert await choice == "lambda"

        monkeypatch.setattr(host_module, "HANDOVER_WAIT_SECONDS", 0.01)
        other, _ = make_host(tmp_path, monkeypatch)
        other.standby = True
        assert await other._choose(MODEL) == "modal"  # no handover in time: Modal, as before

    run(go())


def test_sweep_adopts_only_unknown_live_leases(tmp_path, monkeypatch):
    async def go():
        host, _ = make_host(tmp_path, monkeypatch)
        now = time.time()
        for owner in ("1" * 32, "2" * 32, "3" * 32):
            await host.fleet.ledger.put(owner, {"model": MODEL, "revision": REV, "heartbeat": now})
            await host.tls_store.put(owner, {"cert": "c", "token": "t"})
        await host.tls_store.put("4" * 32, {"cert": "c", "token": "t"})  # launching: no lease yet
        host.pools[MODEL].replicas["1" * 32] = Replica("1" * 32, MODEL, REV, None)
        host.releasing.add("2" * 32)
        started = []
        host.pools[MODEL].start = lambda replica, adopted=False: started.append(replica)
        await host._adopt()
        assert [r.owner for r in started] == ["3" * 32]
        assert started[0].shared_until > time.monotonic() + control_lease.DRAIN_SECONDS - 5
        assert await host.tls_store.get("4" * 32) is not None  # may still get its lease
        monkeypatch.setattr(host_module, "PIN_GRACE_SECONDS", -1)
        await host._adopt()
        await host._adopt()
        assert await host.tls_store.get("4" * 32) is None  # lease-less past the grace: dropped

    run(go())


# ---- lambda pool: lease writes and shared workers ------------------------------------------------------
def bare_pool(host):
    pool = LambdaPool.__new__(LambdaPool)
    pool.model, pool.host, pool.replicas = MODEL, host, {}
    pool.target, pool.maximum, pool.waiters, pool.capacity = 0, 2, 0, 64
    pool.rebalance_after = 0.0
    pool._notify = lambda: asyncio.sleep(0)
    return pool


def test_a_draining_process_neither_heartbeats_nor_releases_leases():
    writes = []

    async def heartbeat(owner, health):
        writes.append(("heartbeat", owner))

    async def fleet_call(*args):
        writes.append(args)

    host = SimpleNamespace(
        revision=REV,
        shutting_down=False,
        leading=False,
        fleet=SimpleNamespace(heartbeat=heartbeat),
        fleet_call=fleet_call,
        tls_store=SimpleNamespace(delete=lambda owner: writes.append(("tls", owner))),
    )
    pool = bare_pool(host)
    replica = Replica("w", MODEL, REV, None)
    replica.ready = True

    class Transport:
        async def call(self, path):
            return {"ok": True, "in_flight": 3}

        async def aclose(self):
            pass

    replica.transport = Transport()
    pool.replicas["w"] = replica
    run(pool._heartbeat(replica))
    assert writes == []
    assert replica.ready

    async def stop():
        task = asyncio.create_task(LambdaPool._run(pool, replica, True))
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    host.fleet.inspect = lambda owner: asyncio.sleep(3600)
    run(stop())
    assert writes == []  # lease and pin kept for the controlling process
    assert "w" not in pool.replicas

    host.leading = True
    run(pool._heartbeat(replica))
    assert writes == [("heartbeat", "w")]


def test_an_adopted_worker_busy_for_the_draining_host_is_not_retired(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(lambda_pool_module.time, "monotonic", lambda: now[0])
    host = SimpleNamespace(revision=REV, shutting_down=False, leading=True)
    pool = bare_pool(host)
    pool.start = lambda replica, adopted=False: None
    retired = []
    pool.retire = lambda replica: retired.append(replica.owner)
    old = Replica("old", MODEL, "b" * 40, None)  # previous release: retired once a new one is up
    old.ready = old.was_ready = True
    old.health = {"ok": True, "in_flight": 2}  # the draining host's requests
    old.shared_until = now[0] + control_lease.DRAIN_SECONDS
    new = Replica("new", MODEL, REV, None)
    new.ready = new.was_ready = True
    pool.replicas = {"old": old, "new": new}

    run(pool.tick())
    assert retired == []
    old.health = {"ok": True, "in_flight": 0}  # a sampled zero: the old host may still dispatch
    run(pool.tick())
    assert retired == []

    now[0] += control_lease.DRAIN_SECONDS + 1  # the draining host is gone
    run(pool.tick())
    assert retired == ["old"]


def test_release_keeps_the_owner_out_of_adoption_until_done():
    seen = []
    host = SimpleNamespace(revision=REV, releasing=set())

    async def fleet_call(name, owner):
        seen.append(set(host.releasing))

    async def delete(owner):
        pass

    host.fleet_call = fleet_call
    host.tls_store = SimpleNamespace(delete=delete)
    pool = bare_pool(host)
    pool.affinity = SimpleNamespace(picks={}, spills={})
    replica = Replica("w", MODEL, REV, None)
    pool.replicas["w"] = replica
    run(pool._release(replica))
    assert seen == [{"w"}]
    assert host.releasing == set()


# ---- server -------------------------------------------------------------------------------------------
def test_shutdown_hands_control_over_before_the_graceful_wait(monkeypatch):
    import uvicorn

    from flash.serving.vm.server import _draining_server

    order = []

    async def shutdown(self, sockets=None):
        order.append("uvicorn shutdown")

    monkeypatch.setattr(uvicorn.Server, "shutdown", shutdown)
    pool = SimpleNamespace(begin_drain=lambda: order.append("drain"))
    config = uvicorn.Config(lambda *a: None, timeout_graceful_shutdown=control_lease.DRAIN_SECONDS)
    server = _draining_server(config, pool)
    run(server.shutdown())
    assert order == ["drain", "uvicorn shutdown"]


# ---- deploy files agree ----------------------------------------------------------------------------
def test_deploy_files_cover_the_drain_and_both_slots():
    script = (DEPLOY / "deploy.sh").read_text()
    assert f"DRAIN_SECONDS={control_lease.DRAIN_SECONDS}" in script
    compose = yaml.safe_load((DEPLOY / "docker-compose.yml").read_text())
    services = compose["services"]
    ports = {name: int(service["environment"]["PORT"]) for name, service in services.items()}
    assert ports == {
        "serving-main": 8100,
        "serving-main-green": 8110,
        "serving-dev": 8101,
        "serving-dev-green": 8111,
    }
    for service in services.values():
        grace = int(service["stop_grace_period"].rstrip("s"))
        assert grace > control_lease.DRAIN_SECONDS
    caddy = (DEPLOY / "serving.caddy").read_text()
    upstreams = re.findall(r"reverse_proxy (127\.0\.0\.1:\d+) (127\.0\.0\.1:\d+)", caddy)
    assert upstreams == [("127.0.0.1:8100", "127.0.0.1:8110"), ("127.0.0.1:8101", "127.0.0.1:8111")]
    assert caddy.count("\t\tlb_policy first\n") == 2


def test_drain_cancels_pending_capacity_refreshes_and_they_never_write(tmp_path, monkeypatch):
    async def go():
        host, _ = make_host(tmp_path, monkeypatch)
        host.active = host.leading = True
        writes = []

        async def reconcile_model(model, **_):
            writes.append(model)

        host.capacity.reconcile_model = reconcile_model
        await host._lock.acquire()  # a fleet operation holds the lock
        refresh = host.capacity.refresh
        waiting = asyncio.create_task(refresh(MODEL))
        await asyncio.sleep(0.01)
        pending = list(refresh.tasks.values())
        assert pending
        host.begin_drain()
        host._lock.release()
        await asyncio.gather(*pending, waiting, return_exceptions=True)
        assert writes == []
        assert refresh.tasks == {}

        # A recheck that reaches the lock after control moved on does not write either.
        host2, _ = make_host(tmp_path, monkeypatch)
        host2.active = host2.leading = True
        host2.capacity.reconcile_model = reconcile_model
        await host2._lock.acquire()
        late = asyncio.create_task(host2._refresh_capacity(MODEL))
        await asyncio.sleep(0.01)
        host2.leading = False
        host2._lock.release()
        with pytest.raises(RuntimeError, match="superseded"):
            await late
        assert writes == []

    run(go())


def test_fleet_mutations_are_fenced_once_control_moves_on(tmp_path, monkeypatch):
    async def go():
        host, _ = make_host(tmp_path, monkeypatch)
        calls = []

        async def release(owner):
            calls.append(owner)

        host.fleet.release = release
        host.leading = True
        await host.fleet_call("release", "a")
        await host._lock.acquire()  # a fleet operation holds the lock
        queued = asyncio.create_task(host.fleet_call("release", "b"))
        await asyncio.sleep(0.01)
        host.begin_drain()
        host._lock.release()
        with pytest.raises(host_module.FleetControlLost):
            await queued
        with pytest.raises(host_module.FleetControlLost):
            await host.fleet_call("launch", "c")
        assert calls == ["a"]

    run(go())


def test_a_release_pending_at_handover_leaves_lease_and_pin_alone():
    writes = []
    host = SimpleNamespace(revision=REV, releasing=set(), leading=True)

    async def fleet_call(*args):
        writes.append(args)

    async def delete(owner):
        writes.append(("tls", owner))

    host.fleet_call = fleet_call
    host.tls_store = SimpleNamespace(delete=delete)
    pool = bare_pool(host)
    pool.affinity = SimpleNamespace(picks={}, spills={})
    replica = Replica("w", MODEL, REV, None)

    class SlowClose:
        async def aclose(self):
            host.leading = False  # SIGTERM lands while the transport closes

    replica.transport = SlowClose()
    pool.replicas["w"] = replica
    run(pool._release(replica))
    assert writes == []
    assert "w" not in pool.replicas


def test_drain_hands_over_only_after_a_running_deepseek_update(tmp_path, monkeypatch):
    async def go():
        host, _ = make_host(tmp_path, monkeypatch)
        host.lease.acquire()
        host.leading = True
        done = asyncio.get_running_loop().create_future()
        host._scaler_call = done
        host.begin_drain()
        other = ControlLease(open_database(str(tmp_path / "main.db")), holder="new")
        assert other.acquire() is False  # the old scaler thread may still write
        done.set_result(None)
        await host._handover
        assert other.acquire() is True

    run(go())


def test_a_deferred_handover_keeps_renewing_the_lease_while_the_scaler_runs(tmp_path, monkeypatch):
    async def go():
        now = [1000.0]
        monkeypatch.setattr(control_lease, "RENEW_SECONDS", 0.01)
        host, _ = make_host(tmp_path, monkeypatch)
        host.lease._clock = lambda: now[0]
        host.lease.acquire()
        host.leading = True
        done = asyncio.get_running_loop().create_future()
        host._scaler_call = done
        host.begin_drain()
        other = ControlLease(
            open_database(str(tmp_path / "main.db")), holder="new", clock=lambda: now[0]
        )
        for _ in range(3):  # well past the 30 s lease, the old update still running
            now[0] += 25
            await asyncio.sleep(0.05)
            assert other.acquire() is False
        done.set_result(None)
        await host._handover
        assert other.acquire() is True

    run(go())
