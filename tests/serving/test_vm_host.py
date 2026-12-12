"""Azure serving host (flash.serving.vm): ledger, Lambda pool routing/scaling, engine pool."""

import asyncio
import os
import stat
import time
from types import SimpleNamespace

import pytest

from flash.serving.lambda_cloud.transport import WorkerError
from flash.serving.vm import host as host_module
from flash.serving.vm.lambda_pool import LambdaPool, PrimaryPool, Replica
from flash.serving.vm.ledger import SqliteLedger, open_database

MODEL = "Qwen/Qwen3.5-9B"
REV = "a" * 40


def run(coro):
    return asyncio.run(coro)


# ---- ledger ---------------------------------------------------------------------------------------
def test_ledger_round_trip_and_owner_only_file(tmp_path):
    path = tmp_path / "state" / "main.db"
    db = open_database(str(path))
    ledger = SqliteLedger(db, "leases")

    async def go():
        assert await ledger.get("x") is None
        await ledger.put("x", {"a": 1})
        await ledger.put("x", {"a": 2})
        await ledger.put("y", [1, 2])
        assert await ledger.get("x") == {"a": 2}
        items = {k: v async for k, v in ledger.items()}
        assert items == {"x": {"a": 2}, "y": [1, 2]}
        await ledger.delete("x")
        await ledger.delete("missing")
        assert await ledger.get("x") is None

    run(go())
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    # A second table in the same file is independent; the data survives reopening.
    other = SqliteLedger(open_database(str(path)), "pools")
    assert run(other.get("y")) is None
    assert run(SqliteLedger(open_database(str(path)), "leases").get("y")) == [1, 2]


def test_ledger_rejects_non_identifier_table(tmp_path):
    with pytest.raises(ValueError, match="identifier"):
        SqliteLedger(open_database(str(tmp_path / "d.db")), "x; drop")


# ---- pool routing -----------------------------------------------------------------------------------
class FakeHost:
    def __init__(self):
        self.revision = REV
        self.calls = []
        self.tls_store = SimpleNamespace(put=self._noop, delete=self._noop)

    async def _noop(self, *a):
        return None

    async def fleet_call(self, name, *args):
        self.calls.append((name, args[0]))


def ready_replica(pool, owner, revision=REV, in_flight=0):
    replica = Replica(owner, pool.model, revision, {"cert": "", "token": ""})
    replica.ready, replica.launched, replica.in_flight = True, True, in_flight
    replica.transport = SimpleNamespace(owner=owner)
    pool.replicas[owner] = replica
    return replica


def test_acquire_prefers_least_loaded_current_release():
    async def go():
        pool = LambdaPool(MODEL, FakeHost())
        ready_replica(pool, "old", revision="b" * 40, in_flight=0)
        ready_replica(pool, "busy", in_flight=5)
        ready_replica(pool, "light", in_flight=1)
        async with pool.acquire(time.monotonic() + 1) as replica:
            assert replica.owner == "light"
            assert replica.in_flight == 2
        assert pool.replicas["light"].in_flight == 1

    run(go())


def test_acquire_waits_for_a_free_slot_and_counts_backlog():
    async def go():
        pool = LambdaPool(MODEL, FakeHost())
        full = ready_replica(pool, "full", in_flight=pool.capacity)
        task = asyncio.create_task(pool.acquire(time.monotonic() + 5).__aenter__())
        await asyncio.sleep(0.05)
        assert not task.done()
        assert pool.stats().backlog == 1
        full.in_flight -= 1
        await pool._notify()
        replica = await asyncio.wait_for(task, 2)
        assert replica.owner == "full"
        assert pool.waiters == 0

    run(go())


def test_acquire_times_out_with_503():
    async def go():
        pool = LambdaPool(MODEL, FakeHost())
        with pytest.raises(WorkerError) as err:
            async with pool.acquire(time.monotonic() + 0.05):
                pass
        assert err.value.status_code == 503

    run(go())


# ---- pool scaling -----------------------------------------------------------------------------------
def test_tick_launches_toward_floor_one_at_a_time(monkeypatch):
    async def go():
        pool = LambdaPool(MODEL, FakeHost())
        started = []
        monkeypatch.setattr(
            pool, "_new_replica", lambda: Replica(f"n{len(started)}", MODEL, REV, {})
        )
        monkeypatch.setattr(
            pool,
            "start",
            lambda r, adopted=False: started.append(r) or pool.replicas.__setitem__(r.owner, r),
        )
        await pool.tick()
        assert started == []  # unconfigured (maximum 0): never launch
        await PrimaryPool(pool).update_autoscaler.aio(min_containers=2, max_containers=4)
        await pool.tick()
        await pool.tick()  # first one still booting: no second launch yet
        assert len(started) == 1
        started[0].ready = True
        await pool.tick()
        assert len(started) == 2

    run(go())


def test_tick_scales_with_load_beyond_the_floor(monkeypatch):
    async def go():
        pool = LambdaPool(MODEL, FakeHost())
        pool.target, pool.maximum = 0, 4
        launched = []
        monkeypatch.setattr(pool, "_new_replica", lambda: Replica("n", MODEL, REV, {}))
        monkeypatch.setattr(pool, "start", lambda r, adopted=False: launched.append(r))
        ready_replica(pool, "r1", in_flight=pool.capacity)
        pool.waiters = 1
        assert pool.wanted() == 2
        await pool.tick()
        assert len(launched) == 1

    run(go())


def test_tick_retires_idle_above_floor_and_old_release(monkeypatch):
    async def go():
        pool = LambdaPool(MODEL, FakeHost())
        pool.target, pool.maximum = 1, 4
        retired = []
        monkeypatch.setattr(
            pool, "retire", lambda r: retired.append(r.owner) or setattr(r, "retiring", True)
        )
        old = ready_replica(pool, "old", revision="b" * 40)
        new = ready_replica(pool, "new")
        busy_old = ready_replica(pool, "busy-old", revision="b" * 40, in_flight=1)
        for r in (old, new, busy_old):
            r.last_active = time.monotonic()
        await pool.tick()
        assert retired == ["old"]  # old release drains once a current one is ready; busy stays
        new.last_active = time.monotonic() - 10_000
        await pool.tick()
        assert "new" not in retired  # at the floor (busy-old still counts) only if above it
        busy_old.in_flight = 0
        await pool.tick()
        assert "busy-old" in retired

    run(go())


def test_primary_pool_reports_stats_and_takes_autoscaler_updates():
    async def go():
        pool = LambdaPool(MODEL, FakeHost())
        ready_replica(pool, "r", in_flight=3)
        primary = PrimaryPool(pool)
        stats = await primary.health.get_current_stats.aio()
        assert (stats.num_total_runners, stats.num_running_inputs, stats.backlog) == (1, 3, 0)
        await primary.update_autoscaler.aio(min_containers=1, max_containers=3, buffer_containers=0)
        assert (pool.target, pool.maximum) == (1, 3)

    run(go())


# ---- engine pool ------------------------------------------------------------------------------------
class FakeModalEngine:
    def __init__(self):
        self.calls = []
        self.generate = SimpleNamespace(remote=SimpleNamespace(aio=self._generate))
        self.register = SimpleNamespace(remote=SimpleNamespace(aio=self._register))
        self.unregister = SimpleNamespace(remote=SimpleNamespace(aio=self._unregister))
        self.health = SimpleNamespace(get_current_stats=SimpleNamespace(aio=self._stats))
        self.update_autoscaler = SimpleNamespace(aio=self._autoscale)
        self.runners = 0

    async def _generate(self, *args):
        self.calls.append(("generate", args))
        return {"request_id": args[3], "via": "modal"}

    async def _register(self, *args):
        self.calls.append(("register", args))

    async def _unregister(self, *args):
        self.calls.append(("unregister", args))

    async def _stats(self):
        return SimpleNamespace(num_total_runners=self.runners, num_running_inputs=0, backlog=0)

    async def _autoscale(self, **kwargs):
        self.calls.append(("autoscale", kwargs))


class FakeDeepInfer:
    async def aclose(self):
        pass


def make_pool(tmp_path, *, lambda_control=False, engine=None):
    engine = engine or FakeModalEngine()
    pool = host_module.VmEnginePool(
        environment="main",
        revision=REV,
        credentials={},
        database_path=str(tmp_path / "main.db"),
        lambda_control=lambda_control,
        deepseek_scaler=False,
        lambda_api=SimpleNamespace(),
        modal_engine=lambda model: engine,
        deepinfer=FakeDeepInfer(),
    )
    pool._body = lambda payload, record, checkpoint: {
        "payload": {"p": 1},
        "record": {"r": 1},
        "expected_checkpoint": checkpoint,
        "generation_id": "gen-1",
    }
    pool._record_payload = staticmethod(lambda record: {"r": 1})
    return pool, engine


def test_without_lambda_control_every_qwen_request_uses_modal_gpu(tmp_path):
    async def go():
        pool, engine = make_pool(tmp_path)
        assert pool.fleet is None
        result = await pool.generate(MODEL, SimpleNamespace(generation_id="gen-1"), None)
        assert result == {"request_id": "gen-1", "via": "modal"}
        await pool.register(MODEL, SimpleNamespace(deployment_generation="g1"))
        assert [c[0] for c in engine.calls] == ["generate", "register"]
        await pool.start()  # no control loops without lambda control
        assert pool._tasks == []
        await pool.aclose()

    run(go())


def test_unsupported_model_is_rejected_before_dispatch(tmp_path):
    async def go():
        pool, engine = make_pool(tmp_path)
        with pytest.raises(ValueError, match="Unsupported base model"):
            await pool.generate("nope/model", SimpleNamespace(generation_id="g"), None)
        assert engine.calls == []

    run(go())


class FakeTransport:
    def __init__(self, owner, results):
        self.owner, self.results = owner, results

    async def call(self, path, body=None):
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return {**result, "owner": self.owner}

    async def stream(self, body):
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        for event in result:
            yield event


def lambda_pool_with(pool, transports):
    lp = pool.pools[MODEL]
    for owner, transport in transports.items():
        ready_replica(lp, owner).transport = transport
    return lp


def force_lambda(pool):
    async def choose(model):
        return "lambda"

    pool.selection.choose = choose


def test_lambda_generate_retries_once_on_another_worker(tmp_path):
    async def go():
        pool, engine = make_pool(tmp_path)
        force_lambda(pool)
        failing = FakeTransport("a", [WorkerError("dead", retryable=True)])
        healthy = FakeTransport("b", [{"request_id": "gen-1"}])
        lp = lambda_pool_with(pool, {"a": failing, "b": healthy})
        lp.replicas["b"].in_flight = 1  # "a" is picked first
        result = await pool.generate(MODEL, SimpleNamespace(generation_id="gen-1"), None)
        assert result["owner"] == "b"
        assert engine.calls == []  # never crosses providers

    run(go())


def test_lambda_generate_does_not_retry_timeouts(tmp_path):
    async def go():
        pool, _ = make_pool(tmp_path)
        force_lambda(pool)
        lambda_pool_with(
            pool,
            {
                "a": FakeTransport("a", [WorkerError("slow", 504)]),
                "b": FakeTransport("b", [{"request_id": "gen-1"}]),
            },
        )
        pool.pools[MODEL].replicas["b"].in_flight = 1
        with pytest.raises(WorkerError):
            await pool.generate(MODEL, SimpleNamespace(generation_id="gen-1"), None)

    run(go())


def test_lambda_stream_retries_only_before_the_first_event(tmp_path):
    async def go():
        pool, _ = make_pool(tmp_path)
        force_lambda(pool)
        lambda_pool_with(
            pool,
            {
                "a": FakeTransport("a", [WorkerError("refused", connect_failed=True)]),
                "b": FakeTransport("b", [[{"type": "delta"}, {"type": "final"}]]),
            },
        )
        pool.pools[MODEL].replicas["b"].in_flight = 1
        events = [
            e async for e in pool.stream_generate(MODEL, SimpleNamespace(generation_id="g"), None)
        ]
        assert events == [{"type": "delta"}, {"type": "final"}]
        assert all(r.in_flight in (0, 1) for r in pool.pools[MODEL].replicas.values())

    run(go())


def test_restart_adopts_live_leases_with_stored_pins(tmp_path):
    async def go():
        pool, _ = make_pool(tmp_path, lambda_control=True)
        now = time.time()
        await pool.fleet.ledger.put(
            "1" * 32, {"model": MODEL, "revision": REV, "heartbeat": now, "instance_id": "i-1"}
        )
        await pool.fleet.ledger.put(
            "2" * 32,
            {"model": MODEL, "revision": REV, "heartbeat": now, "released": True},
        )
        await pool.fleet.ledger.put(  # no stored pin: left to the reaper
            "3" * 32, {"model": MODEL, "revision": REV, "heartbeat": now}
        )
        await pool.tls_store.put("1" * 32, {"cert": "c", "token": "t"})
        await pool.tls_store.put("2" * 32, {"cert": "c", "token": "t"})
        started = []
        pool.pools[MODEL].start = lambda replica, adopted=False: started.append(
            (replica.owner, adopted, replica.tls)
        )
        await pool._adopt()
        assert started == [("1" * 32, True, {"cert": "c", "token": "t"})]

    run(go())


def test_choose_is_modal_until_this_host_is_active(tmp_path):
    async def go():
        pool, _ = make_pool(tmp_path, lambda_control=True)
        assert await pool._choose(MODEL) == "modal"
        pool.active = True

        async def lambda_choice(model):
            return "lambda"

        pool.capacity.choose = lambda_choice
        assert await pool._choose(MODEL) == "modal"  # pool unconfigured: maximum 0
        pool.pools[MODEL].maximum = 4
        assert await pool._choose(MODEL) == "lambda"

    run(go())


_DEV_WIRING = {
    "FREESOLO_INTERNAL_KEY": "dev-internal-key",
    "PLATFORM_BACKEND_URL": "https://api-dev.freesolo.co",
    "SUPABASE_PROJECT_REF": "production-project-ref",
    "SUPABASE_PROJECT_REF_DEV": "dev-project-ref",
    "SUPABASE_SERVICE_ROLE_KEY": "dev-service-key",
    "SUPABASE_URL": "https://dev-project-ref.supabase.co",
}


def test_dev_wiring_is_accepted_and_main_is_unchecked():
    from flash.serving.vm.server import check_environment_wiring

    check_environment_wiring("dev", _DEV_WIRING)
    check_environment_wiring("main", {})
    with pytest.raises(ValueError, match="main or dev"):
        check_environment_wiring("staging", _DEV_WIRING)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"PLATFORM_BACKEND_URL": "https://api.freesolo.co"}, "PLATFORM_BACKEND_URL must be"),
        ({"SUPABASE_URL": "https://production-project-ref.supabase.co"}, "SUPABASE_URL must match"),
        ({"SUPABASE_PROJECT_REF": "dev-project-ref"}, "project refs must differ"),
        ({"SUPABASE_SERVICE_ROLE_KEY": ""}, "SUPABASE_SERVICE_ROLE_KEY"),
    ],
)
def test_dev_serving_fails_closed_on_production_wiring(override, message):
    from flash.serving.vm.server import check_environment_wiring

    with pytest.raises(ValueError, match=message):
        check_environment_wiring("dev", {**_DEV_WIRING, **override})


# ---- review fixes ------------------------------------------------------------------------------


def _bare_pool(revision="new"):
    from flash.serving.vm.lambda_pool import LambdaPool, Replica

    host = SimpleNamespace(revision=revision, shutting_down=False)
    pool = LambdaPool.__new__(LambdaPool)
    pool.model, pool.host, pool.replicas = "Qwen/Qwen3.5-9B-Base", host, {}
    pool.target, pool.maximum, pool.waiters, pool.capacity = 1, 2, 0, 64
    started = []
    pool.start = lambda replica, adopted=False: started.append(replica)
    pool._new_replica = lambda: Replica("fresh", pool.model, revision, None)

    def add(owner, rev, ready=True):
        replica = Replica(owner, pool.model, rev, None)
        replica.ready = replica.was_ready = ready
        pool.replicas[owner] = replica
        return replica

    return pool, add, started


def test_adopted_old_release_workers_do_not_block_a_new_release_launch():
    pool, add, started = _bare_pool()
    add("old-1", "old")
    asyncio.run(pool.tick())
    assert [r.owner for r in started] == ["fresh"]


def test_a_once_ready_unhealthy_worker_does_not_block_scale_up():
    pool, add, started = _bare_pool()
    pool.target = 2
    sick = add("sick", "new")
    sick.ready = False  # was ready, now failing /health
    asyncio.run(pool.tick())
    assert [r.owner for r in started] == ["fresh"]


def test_persistently_unhealthy_worker_is_released(monkeypatch):
    from flash.serving.vm import lambda_pool

    pool, add, _ = _bare_pool()
    replica = add("sick", "new")

    class Transport:
        async def call(self, path):
            raise RuntimeError("engine down")

    heartbeats = []

    async def heartbeat(owner, health):
        heartbeats.append(owner)

    replica.transport = Transport()
    pool.host.fleet = SimpleNamespace(heartbeat=heartbeat)
    now = [1000.0]
    monkeypatch.setattr(lambda_pool.time, "monotonic", lambda: now[0])
    asyncio.run(pool._heartbeat(replica))
    now[0] += lambda_pool.UNHEALTHY_GRACE_SECONDS + 1
    with pytest.raises(RuntimeError, match="unhealthy"):
        asyncio.run(pool._heartbeat(replica))
    assert heartbeats == ["sick"]


def test_host_shutdown_keeps_leases_for_readoption():
    pool, add, _ = _bare_pool()
    replica = add("keep", "new")
    released = []

    async def fleet_call(*args):
        released.append(args)

    pool.host.fleet_call = fleet_call
    pool.host.tls_store = SimpleNamespace(delete=lambda owner: released.append(owner))
    pool.host.shutting_down = True
    pool._notify = lambda: asyncio.sleep(0)

    from flash.serving.vm.lambda_pool import LambdaPool

    async def stop():
        task = asyncio.create_task(LambdaPool._run(pool, replica, True))
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    pool.host.fleet = SimpleNamespace(inspect=lambda owner: asyncio.sleep(3600))
    asyncio.run(stop())
    assert released == []
    assert "keep" not in pool.replicas


def test_modal_registration_starts_the_deploy_warm_window_first(tmp_path, monkeypatch):
    from flash.serving.app import inference_provider

    monkeypatch.setitem(
        inference_provider.MODEL_POLICIES,
        MODEL,
        inference_provider.ModelPolicy(max_capacity=4, deploy_warm_seconds=600),
    )

    async def go():
        pool, engine = make_pool(tmp_path)
        order = []
        original = pool.capacity.note_deploy

        async def note_deploy(model):
            order.append(("note", engine.calls[:]))
            return await original(model)

        refreshed = []

        async def refresh(model):
            refreshed.append(model)

        pool.capacity.note_deploy = note_deploy
        pool.capacity.refresh = refresh
        pool.active = True
        await pool.register(MODEL, SimpleNamespace(deployment_generation="g1"))
        # Opened before the engine was dispatched, renewed once registration finished.
        assert [[call[0] for call in calls] for _, calls in order] == [[], ["register"]]
        assert [c[0] for c in engine.calls] == ["register"]
        assert refreshed == [MODEL]
        assert await pool.capacity.state.get("deploy_warm_until:" + MODEL) is not None
        await pool.aclose()

    run(go())


def test_registration_survives_a_failed_deploy_window_write(tmp_path):
    async def go():
        pool, engine = make_pool(tmp_path)

        async def broken(model):
            raise RuntimeError("ledger unavailable")

        pool.capacity.note_deploy = broken
        await pool.register(MODEL, SimpleNamespace(deployment_generation="g1"))
        assert [c[0] for c in engine.calls] == ["register"]
        await pool.aclose()

    run(go())
