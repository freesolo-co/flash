"""Reserved 9B Base H100s on the serving host (flash.serving.vm.reserved): 6 slots, acquire,
watchdog, routing and the host's exclusive provider choice."""

import asyncio
from types import SimpleNamespace
from typing import ClassVar

import pytest

from flash.serving.lambda_cloud.api import LambdaAPIError
from flash.serving.vm import affinity, reserved
from flash.serving.vm import host as host_module
from flash.serving.vm.lambda_pool import LambdaPool, Replica

REV = "b" * 40
TLS = {"cert": "C", "token": "T"}
HEALTHY = {
    "ok": True,
    "canary_lane": True,
    "base_model": reserved.MODEL,
    "deployment_sha": REV,
    "configured_gpu": "H100",
}


def run(coro):
    return asyncio.run(coro)


@pytest.fixture(autouse=True)
def _launch_helpers(monkeypatch):
    from flash.serving.lambda_cloud import bootstrap, resources

    async def fake(api, env, region):
        return f"{env}-{region}"

    monkeypatch.setattr(resources, "firewall", fake)
    monkeypatch.setattr(resources, "cache_filesystem", fake)
    monkeypatch.setattr(bootstrap, "identity", lambda: {"key": "K", **TLS})
    monkeypatch.setattr(
        bootstrap,
        "user_data",
        lambda m, rev, c, tls, canary_lane=False: f"init {m} {rev} {tls['key']} lane={canary_lane}",
    )


class Store(dict):
    async def get(self, key):
        return super().get(key)

    async def put(self, key, value):
        self[key] = value

    async def delete(self, key):
        self.pop(key, None)


def offer(region, kind="gpu_1x_h100_pcie", cents=379):
    return {
        kind: {
            "instance_type": {
                "gpu_description": "H100 (80 GB PCIe)",
                "specs": {"gpus": 1},
                "architecture": "x86_64",
                "price_cents_per_hour": cents,
            },
            "regions_with_capacity_available": [{"name": region}] if region else [],
        }
    }


class FakeAPI:
    def __init__(self, catalog, reject=()):
        self.instances, self.catalog, self.launches, self.reject = [], catalog, [], reject
        self.restarts = []

    async def call(self, method, path, body=None):
        if path == "instances":
            return list(self.instances)
        if path == "instance-types":
            return self.catalog
        if path == "instance-operations/restart":
            self.restarts.append(body["instance_ids"])
            return {}
        assert path == "instance-operations/launch"
        self.launches.append(body)
        if body["region_name"] in self.reject:
            raise LambdaAPIError(400, "instance-operations/launch/insufficient-capacity")
        iid = f"new-{len(self.launches)}"
        self.instances.append({"id": iid, "name": body["name"], "status": "booting", "ip": None})
        return {"instance_ids": [iid]}


class Transport:
    health: ClassVar[dict] = HEALTHY
    fail: ClassVar[frozenset] = frozenset()

    def __init__(self, ip, tls):
        self.ip = ip

    async def call(self, path, body=None):
        if self.ip in self.fail:
            raise ConnectionError("down")
        return self.health if path == "/health" else {}

    async def aclose(self):
        pass


async def cycle(store, api, now=1000.0, transport=Transport):
    return await reserved.run_once(
        store, api, revision=REV, credentials={}, transport_factory=transport, clock=lambda: now
    )


def activate(api, ip_prefix="10.0.0."):
    for n, inst in enumerate(api.instances, 1):
        inst.update(status="active", ip=f"{ip_prefix}{n}")


# ---- configuration -------------------------------------------------------------------------------
def test_four_slots_all_9b_base_on_h100():
    assert reserved.SLOTS == (1, 2, 3, 4)
    assert reserved.MODEL == "Qwen/Qwen3.5-9B-Base"
    assert reserved.GPU == "H100"
    assert [reserved.instance_name(s) for s in (1, 4)] == [
        "flash-h100-reservation-20261207-1",
        "flash-h100-reservation-20261207-4",
    ]
    for gone in (5, 6, 7):
        with pytest.raises(ValueError, match="not declared"):
            reserved.instance_name(gone)


def test_score_batch_budget_follows_the_reserved_slots():
    from flash.server.domain.ops import score_batches

    assert score_batches.DEFAULT_MAX_INFLIGHT == 48 * reserved.SLOT_COUNT


@pytest.mark.parametrize("raw", [None, "", "off", " off "])
def test_mode_defaults_off(raw):
    assert reserved.parse_mode(raw, environment="dev", lambda_control=False) == "off"


def test_mode_needs_main_with_lambda_control():
    assert reserved.parse_mode("serve", environment="main", lambda_control=True) == "serve"
    assert reserved.parse_mode("acquire", environment="main", lambda_control=True) == "acquire"
    with pytest.raises(ValueError, match="must be one of"):
        reserved.parse_mode("on", environment="main", lambda_control=True)
    with pytest.raises(ValueError, match="needs main"):
        reserved.parse_mode("serve", environment="dev", lambda_control=True)
    with pytest.raises(ValueError, match="needs main"):
        reserved.parse_mode("acquire", environment="main", lambda_control=False)


# ---- acquisition ---------------------------------------------------------------------------------
def test_launches_one_h100_per_cycle_lowest_slot_first_with_canary_lane():
    store, api = Store(), FakeAPI(offer("us-east-1"))
    report, serving, _ = run(cycle(store, api))
    assert report["launch"] == "launched slot 1: gpu_1x_h100_pcie us-east-1"
    assert serving == {}
    body = api.launches[0]
    assert body["name"] == "flash-h100-reservation-20261207-1"
    assert body["user_data"] == f"init {reserved.MODEL} {REV} K lane=True"
    assert {t["key"] for t in body["tags"]} == {"reservation-campaign", "purpose"}
    record = store["slot-1"]
    assert record["tls"] == TLS  # never the private key
    assert record["state"] == "booting"
    assert record["instance_id"] == "new-1"
    run(cycle(store, api, 1100.0))
    assert [b["name"][-1] for b in api.launches] == ["1", "2"]


def test_active_worker_qualifies_and_is_published_as_serving():
    store, api = Store(), FakeAPI(offer("us-east-1"))
    run(cycle(store, api))
    activate(api)
    report, serving, _ = run(cycle(store, api, 1200.0))
    assert report[1] == "serving"
    assert list(serving) == [1]
    assert serving[1]["ip"] == "10.0.0.1"
    assert report["serving"] == [1]
    assert report["launch"].startswith("launched slot 2")


def test_identity_mismatch_does_not_qualify(monkeypatch):
    class WrongRevision(Transport):
        health: ClassVar[dict] = {**HEALTHY, "deployment_sha": "c" * 40}

    store, api = Store(), FakeAPI(offer("us-east-1"))
    run(cycle(store, api))
    activate(api)
    report, serving, _ = run(cycle(store, api, 1200.0, transport=WrongRevision))
    assert report[1] == "qualifying"
    assert serving == {}
    assert store["slot-1"]["last_error"] == "identity not ready"


def test_no_capacity_and_rejection_retry_next_cycle():
    store = Store()
    report, _, _ = run(cycle(store, FakeAPI(offer(None))))
    assert report["launch"] == "no H100 capacity; retrying next cycle"
    assert "slot-1" not in store
    api = FakeAPI(offer("us-east-1"), reject={"us-east-1"})
    report, _, _ = run(cycle(store, api))
    assert "rejected" in report["launch"]
    assert "slot-1" not in store
    assert list(store[reserved.REJECTED_KEY]) == ["gpu_1x_h100_pcie/us-east-1"]
    report, _, _ = run(cycle(store, api, 1001.0))
    assert report["launch"] == "no H100 capacity; retrying next cycle"  # placement cooling down


def test_gone_instance_is_reacquired_and_unrecorded_names_are_never_adopted():
    store, api = Store(), FakeAPI(offer("us-east-1"))
    run(cycle(store, api))
    api.instances.clear()
    report, _, _ = run(cycle(store, api, 1100.0))
    assert report[1] == "instance gone; will reacquire"
    assert "slot-1" not in store
    report, _, _ = run(cycle(store, api, 1200.0))
    assert report["launch"].startswith("launched slot 1")
    api.instances.append({"id": "stray", "name": reserved.instance_name(4), "status": "active"})
    report, _, _ = run(cycle(store, api, 1300.0))
    assert report[4] == "unrecorded or duplicate instance with this name; review"
    assert "slot-4" not in store


def test_terminated_old_campaign_instances_are_ignored():
    store, api = Store(), FakeAPI(offer("us-east-1"))
    api.instances.append(
        {"id": "old", "name": "flash-h100-reservation-20261127-1", "status": "active"}
    )
    report, _, _ = run(cycle(store, api))
    assert report[1] == "empty"
    assert report["launch"].startswith("launched slot 1")


# ---- watchdog ------------------------------------------------------------------------------------
def test_advance_quarantines_after_two_failures_and_reboots_after_ten_minutes():
    state = reserved.SlotState()
    state, restart = reserved.advance(state, False, 0, "x")
    assert state.healthy
    assert not restart
    state, restart = reserved.advance(state, False, 120, "x")
    assert not state.healthy
    assert not restart
    state, restart = reserved.advance(state, False, 600, "x")
    assert restart
    assert state.restarted_at == 600
    state, restart = reserved.advance(state, True, 720)
    assert state.healthy
    assert state.failures == 0
    assert state.restarted_at == 600


def serving_fleet(slots=2):
    store, api = Store(), FakeAPI(offer("us-east-1"))
    for n in range(slots):
        run(cycle(store, api, 1000.0 + n))
    activate(api)
    run(cycle(store, api, 1100.0))
    return store, api


def test_watchdog_reboots_only_when_another_slot_passed():
    store, api = serving_fleet(2)

    class SlotOneDown(Transport):
        fail: ClassVar[frozenset] = frozenset({"10.0.0.1"})

    for t in range(1200, 2400, 120):
        _, serving, _ = run(cycle(store, api, float(t), transport=SlotOneDown))
    assert api.restarts == [["new-1"]]
    assert not reserved.SlotState.load(serving[1]["health"]).healthy
    assert reserved.SlotState.load(serving[2]["health"]).healthy

    class AllDown(Transport):
        fail: ClassVar[frozenset] = frozenset({"10.0.0.1", "10.0.0.2"})

    store, api = serving_fleet(2)
    for t in range(1200, 2400, 120):
        run(cycle(store, api, float(t), transport=AllDown))
    assert api.restarts == []  # a shared cause never reboots them all


# ---- routing -------------------------------------------------------------------------------------
def slot_replica(slot, in_flight=0, quarantined=False):
    replica = Replica(reserved.owner(slot), reserved.MODEL, REV, TLS)
    replica.reserved_slot, replica.in_flight, replica.quarantined = slot, in_flight, quarantined
    replica.ready = True
    return replica


def test_base_model_requests_go_to_the_least_loaded_slot():
    router = reserved.Router()
    replicas = [slot_replica(1, 3), slot_replica(2, 1), slot_replica(3, 2)]
    assert router.pick(replicas, 64).reserved_slot == 2


def test_checkpoint_stays_on_its_first_slot_until_the_floor_then_spills():
    router = reserved.Router()
    replicas = [slot_replica(s) for s in reserved.SLOTS]
    first = reserved.affinity_order("org/ckpt", reserved.SLOTS)[0]
    for _ in range(affinity.LOAD_FLOOR):
        chosen = router.pick(replicas, 64, key="org/ckpt")
        assert chosen.reserved_slot == first
        chosen.in_flight += 1
    spill = router.pick(replicas, 64, key="org/ckpt")
    assert spill.reserved_slot == reserved.affinity_order("org/ckpt", reserved.SLOTS)[1]
    assert router.spills[spill.reserved_slot] == 1


def test_routing_avoids_quarantine_fails_open_and_waits_when_full():
    router = reserved.Router()
    sick, well = slot_replica(1, quarantined=True), slot_replica(2)
    assert router.pick([sick, well], 64).reserved_slot == 2
    assert router.pick([sick, well], 64, avoid=well.owner).reserved_slot == 1  # fail open
    assert router.pick([slot_replica(1, 64), slot_replica(2, 64)], 64) is None


# ---- pool membership and host provider choice -----------------------------------------------------
class FakeTransport:
    def __init__(self, ip, tls):
        self.ip, self.calls = ip, []

    async def call(self, path, body=None):
        self.calls.append(path)
        return {"via": self.ip}

    async def aclose(self):
        pass


def records(*slots, unhealthy=()):
    return {
        s: {
            "instance_id": f"i-{s}",
            "ip": f"10.0.0.{s}",
            "revision": REV,
            "tls": TLS,
            "health": reserved.SlotState(healthy=s not in unhealthy).dump(),
        }
        for s in slots
    }


def test_sync_makes_the_pool_exclusive_and_drains_on_demand_workers():
    async def go():
        host = SimpleNamespace(revision=REV, shutting_down=False)
        pool = LambdaPool(reserved.MODEL, host)
        pool.maximum, pool.target = 4, 2
        on_demand = Replica("a" * 32, reserved.MODEL, REV, TLS)
        on_demand.ready = True
        pool.replicas[on_demand.owner] = on_demand
        retired = []
        pool.retire = retired.append
        started = []
        pool.start = lambda replica, adopted=False: started.append(replica)
        assert not pool.exclusive
        await pool.sync_reserved(records(*reserved.SLOTS, unhealthy={3}), FakeTransport)
        assert pool.exclusive
        assert pool.replicas[reserved.owner(3)].quarantined
        await pool.tick()
        assert started == []
        assert retired == [on_demand]
        deadline = asyncio.get_running_loop().time() + 5
        async with pool.acquire(deadline) as replica:
            assert replica.reserved_slot is not None
        await pool.sync_reserved(records(1), FakeTransport)
        assert sorted(r.reserved_slot for r in pool._reserved()) == [1]
        await pool.sync_reserved({}, FakeTransport)
        assert not pool.exclusive

    run(go())


class FakeModalEngine:
    def __init__(self):
        self.calls = []


def make_host(tmp_path, mode="serve"):
    return host_module.VmEnginePool(
        environment="main",
        revision=REV,
        credentials={},
        database_path=str(tmp_path / "main.db"),
        lambda_control=True,
        deepseek_scaler=False,
        reserved_mode=mode,
        lambda_api=SimpleNamespace(),
        modal_engine=lambda model: FakeModalEngine(),
        deepinfer=SimpleNamespace(),
    )


def test_host_routes_9b_base_to_reserved_slots_and_registers_on_home_slots(tmp_path):
    async def go():
        pool = make_host(tmp_path)
        assert pool.reserved.mode == "serve"
        assert await pool._choose(reserved.MODEL) == "modal"  # inactive, no slots yet
        lp = pool.pools[reserved.MODEL]
        await lp.sync_reserved(records(*reserved.SLOTS), FakeTransport)
        assert await pool._choose(reserved.MODEL) == "lambda"
        record = SimpleNamespace(
            org_id="org", model_id="ckpt", serve_base_model=False, deployment_generation="g"
        )
        pool._record_payload = staticmethod(lambda r: {"r": 1})
        await pool.register(reserved.MODEL, record)
        registered = sorted(
            r.reserved_slot for r in lp.replicas.values() if "/register" in r.transport.calls
        )
        assert registered == sorted(
            reserved.affinity_order("org/ckpt", reserved.SLOTS)[: reserved.HOME_SLOTS]
        )
        pool._body = lambda payload, rec, checkpoint: {"generation_id": "g"}
        result = await pool.generate(reserved.MODEL, SimpleNamespace(generation_id="g"), record)
        first = reserved.affinity_order("org/ckpt", reserved.SLOTS)[0]
        assert result == {"via": f"10.0.0.{first}"}
        status = pool.status()["reserved_h100"]
        assert status["mode"] == "serve"
        assert status["slots"][first]["routed"]

    run(go())


def test_acquire_mode_never_routes(tmp_path):
    async def go():
        pool = make_host(tmp_path, mode="acquire")
        pool.fleet.api = FakeAPI(offer("us-east-1"))
        pool.reserved.transport_factory = Transport
        await pool.reserved.cycle()
        activate(pool.fleet.api)
        await pool.reserved.cycle()
        assert pool.reserved.report["serving"] == [1]
        assert not pool.pools[reserved.MODEL].exclusive
        assert pool.status()["reserved_h100"]["slots"][1]["routed"] is False

    run(go())


def test_reserved_mode_needs_lambda_control(tmp_path):
    with pytest.raises(ValueError, match="Lambda control"):
        host_module.VmEnginePool(
            environment="main",
            revision=REV,
            credentials={},
            database_path=str(tmp_path / "main.db"),
            lambda_control=False,
            deepseek_scaler=False,
            reserved_mode="serve",
            modal_engine=lambda model: FakeModalEngine(),
            deepinfer=SimpleNamespace(),
        )


def test_restart_routes_stored_serving_slots_before_the_first_probe(tmp_path):
    async def go():
        pool = make_host(tmp_path)
        for slot, record in records(1, 3).items():
            await pool.reserved.store.put(reserved.slot_key(slot), {**record, "state": "serving"})
        await pool.reserved.store.put(
            reserved.slot_key(4), {**records(4)[4], "state": "qualifying"}
        )
        pool.reserved.transport_factory = FakeTransport
        await pool.reserved.restore()
        lp = pool.pools[reserved.MODEL]
        assert lp.exclusive
        assert sorted(r.reserved_slot for r in lp._reserved()) == [1, 3]

    run(go())
