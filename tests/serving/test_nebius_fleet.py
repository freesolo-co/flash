"""Nebius Spot serving workers: placement, leases, reaping, provider choice and pool wiring."""

import asyncio
import base64
import json
from decimal import Decimal
from types import SimpleNamespace

import pytest

from flash.providers.nebius.client import NebiusApiError
from flash.serving.lambda_cloud.bootstrap import identity, user_data
from flash.serving.lambda_cloud.config import NoCapacityError
from flash.serving.nebius_cloud import config as spot_config
from flash.serving.nebius_cloud.chooser import FleetChooser
from flash.serving.nebius_cloud.fleet import NebiusFleet, StormGuard, bid_usd
from flash.serving.vm import host as host_module
from flash.serving.vm.lambda_pool import LambdaPool, PrimaryPool, Replica
from flash.serving.vm.ledger import SqliteLedger, open_database

BASE = "Qwen/Qwen3.5-9B-Base"  # Lambda policy: H100 only
MOE = "Qwen/Qwen3.6-35B-A3B"  # H200
REV = "a" * 40
OWNER = "1" * 32
H100, H200 = "gpu-h100-sxm", "gpu-h200-sxm"


def run(coro):
    return asyncio.run(coro)


def site(account, region, **overrides):
    values = {
        "key": f"{account}/{region}",
        "account": account,
        "profile": f"profile-{account}",
        "tenant_id": "tenant-x",
        "region": region,
        "project_id": f"project-{account}-{region}",
        "subnet_id": "vpcsubnet-1",
        "image_id": "computeimage-1",
        "preemptible_vm_limit": 8,
        "public_ip_limit": 10,
    }
    values.update(overrides)
    return spot_config.Site(**values)


US = site("second", "us-central1")
EU = site("second", "eu-north1", filesystem_id="computefilesystem-1")


def settings(*sites, mode="serve", models=None, max_usd="2.00"):
    return spot_config.Settings(
        mode=mode, sites=sites or (US, EU), models=models, max_usd=Decimal(max_usd)
    )


def row(project, name, labels, state="RUNNING", *, preemptible=True, ip="", rid=None):
    return {
        "metadata": {
            "id": rid or f"computeinstance-{name}",
            "name": name,
            "labels": labels,
            "parent_id": project,
        },
        "spec": {
            "preemptible": {"on_preemption": "STOP"} if preemptible else None,
            "network_interfaces": [{"public_ip_address": {}}] if ip else [{}],
        },
        "status": {
            "state": state,
            "network_interfaces": [{"public_ip_address": {"address": f"{ip}/32"}}] if ip else [],
        },
    }


class FakeCli:
    def __init__(self, prices, instances=None):
        self.price_map = {k: Decimal(str(v)) for k, v in prices.items()}
        self.instances = instances or {}
        self.refuse = {}  # project -> gRPC code
        self.ambiguous = set()
        self.created, self.deleted, self.policies = [], [], []
        self.gate = None  # an Event a create waits on

    async def prices(self):
        return self.price_map

    async def pricing_policy(self, gpu, project, *, region, profile, max_price):
        self.policies.append((gpu, project, region, profile, max_price))
        return f"policy-{gpu}-{max_price}"

    async def items(self, *args, profile=""):
        project = args[args.index("--parent-id") + 1]
        return list(self.instances.get(project, []))

    async def call(self, *args, body=None, timeout_s=60, profile=""):
        verb = args[2]
        if verb == "create":
            project = body["metadata"]["parent_id"]
            if self.gate is not None:
                await self.gate.wait()
            if project in self.refuse:
                raise NebiusApiError(code=self.refuse[project])
            if project in self.ambiguous:
                raise NebiusApiError("timed out")
            rid = f"computeinstance-{len(self.created)}"
            self.created.append((profile, body))
            self.instances.setdefault(project, []).append(
                {
                    "metadata": {**body["metadata"], "id": rid},
                    "spec": body["spec"],
                    "status": {"state": "STARTING"},
                }
            )
            return {"resource_id": rid}
        rid = args[args.index("--id") + 1]
        for rows in self.instances.values():
            for item in rows:
                if item["metadata"]["id"] == rid:
                    if verb == "delete":
                        self.deleted.append(rid)
                        item["status"]["state"] = "DELETING"
                        return {}
                    return item
        raise NebiusApiError(code="NotFound")


def make_fleet(tmp_path, cli, spot=None, environment="main", **kwargs):
    ledger = SqliteLedger(open_database(str(tmp_path / "s.db")), "nebius_leases")
    return NebiusFleet(spot or settings(), ledger, environment, cli=cli, **kwargs)


def render(site_):
    return f"cloud-init for {site_.key}"


# ---- config --------------------------------------------------------------------------------------
def test_sites_parse_with_defaults_and_us_regions_first():
    raw = json.dumps(
        {
            "main": {
                "profile": "flash",
                "tenant_id": "tenant-a",
                "regions": {
                    "eu-north1": {
                        "project_id": "project-1",
                        "subnet_id": "vpcsubnet-1",
                        "image_id": "computeimage-1",
                        "preemptible_vm_limit": 16,
                        "public_ip_limit": 15,
                    }
                },
            },
            "second": {
                "profile": "flash-2",
                "tenant_id": "tenant-b",
                "regions": {
                    "us-central1": {
                        "project_id": "project-2",
                        "subnet_id": "vpcsubnet-2",
                        "image_id": "computeimage-2",
                        "serving_vm_limit": 2,
                        "training_reserve": 1,
                        "filesystem_id": "computefilesystem-2",
                    }
                },
            },
        }
    )
    sites = spot_config.parse_sites(raw)
    assert [s.key for s in sites] == ["second/us-central1", "main/eu-north1"]
    assert (sites[1].serving_vm_limit, sites[1].training_reserve) == (4, 2)
    assert (sites[0].serving_vm_limit, sites[0].training_reserve) == (2, 1)
    assert sites[0].profile == "flash-2"
    assert sites[0].filesystem_id == "computefilesystem-2"
    with pytest.raises(ValueError, match="project_id"):
        spot_config.parse_sites(
            json.dumps({"a": {"profile": "p", "tenant_id": "tenant-1", "regions": {"r": {}}}})
        )


def test_switch_needs_lambda_control_and_sites():
    assert spot_config.settings_from_env({}, lambda_control=False).mode == "off"
    with pytest.raises(ValueError, match="LAMBDA_CONTROL"):
        spot_config.settings_from_env({"FLASH_VM_NEBIUS_SPOT": "serve"}, lambda_control=False)
    with pytest.raises(ValueError, match="SITES"):
        spot_config.settings_from_env({"FLASH_VM_NEBIUS_SPOT": "shadow"}, lambda_control=True)
    with pytest.raises(ValueError, match="one of"):
        spot_config.parse_mode("on", lambda_control=True)
    assert spot_config.parse_max_usd(None) == Decimal("2.00")
    assert spot_config.parse_models(" a, b ,") == frozenset({"a", "b"})


def test_spot_classes_follow_the_models_lambda_placements():
    assert spot_config.gpus_for(BASE) == ("H100",)
    assert spot_config.gpus_for(MOE) == ("H200",)
    assert settings(models=frozenset({BASE})).serves(BASE)
    assert not settings(models=frozenset({BASE})).serves(MOE)
    assert not settings(mode="off").serves(BASE)


def test_bid_is_twenty_percent_over_live_rounded_and_capped():
    assert bid_usd(Decimal("1.0"), Decimal("2.00")) == Decimal("1.20")
    assert bid_usd(Decimal("1.26"), Decimal("2.00")) == Decimal("1.56")
    assert bid_usd(Decimal("1.767"), Decimal("2.00")) == Decimal("2.00")


# ---- bootstrap -------------------------------------------------------------------------------------
def _setup(config):
    payload = json.loads(config.split("\n", 1)[1])
    return next(
        base64.b64decode(item["content"]).decode()
        for item in payload["write_files"]
        if item["path"].endswith("setup.sh")
    )


@pytest.mark.parametrize(
    ("mount", "expected", "absent"),
    [
        ("lambda", "mountpoint -q /data/hosting-cache && break", "virtiofs"),
        ("virtiofs", "mount -t virtiofs flash-serving-cache /data/hosting-cache", "sleep 5"),
        ("local", "mkdir -p /data/hosting-cache", "virtiofs"),
    ],
)
def test_worker_cache_mount_and_preemption_stop_timeouts(mount, expected, absent):
    script = _setup(user_data(BASE, REV, {}, identity(), cache_mount=mount))
    assert expected in script
    assert absent not in script
    assert "--stop-timeout 55" in script  # docker stop: room for the 55 s drain
    assert '"shutdown-timeout"' in script
    assert "systemctl restart docker" in script


# ---- placement and launch --------------------------------------------------------------------------
def test_launch_creates_a_labelled_preemptible_vm_with_a_public_ip(tmp_path):
    cli = FakeCli({("us-central1", H100): "1.26", ("eu-north1", H100): "1.767"})
    fleet = make_fleet(tmp_path, cli)
    result = run(fleet.launch(OWNER, BASE, render, REV, checked=True))
    assert result["status"] == "booting"
    assert result["provider"] == "nebius"
    profile, body = cli.created[0]
    assert profile == "profile-second"
    assert body["metadata"]["name"] == f"flash-main-{OWNER}"
    assert body["metadata"]["labels"] == {
        "flash-owner": "flash-serving",
        "flash-environment": "main",
        "flash-replica": OWNER,
    }
    spec = body["spec"]
    assert spec["preemptible"] == {"on_preemption": "STOP"}
    assert spec["network_interfaces"][0]["public_ip_address"] == {}
    assert spec["resources"] == {"platform": H100, "preset": "1gpu-16vcpu-200gb"}
    assert spec["spot_pricing_policy"] == {"id": "policy-H100-1.56"}
    assert spec["cloud_init_user_data"] == "cloud-init for second/us-central1"
    assert "filesystems" not in spec  # the US site has no cache filesystem
    record = run(fleet.ledger.get(OWNER))
    assert (record["site"], record["spot_gpu"], record["bid_usd"]) == (
        "second/us-central1",
        "H100",
        "1.56",
    )


def test_cheapest_site_wins_and_prices_above_the_cap_are_skipped(tmp_path):
    cli = FakeCli({("us-central1", H100): "2.30", ("eu-north1", H100): "1.767"})
    fleet = make_fleet(tmp_path, cli)
    run(fleet.launch(OWNER, BASE, render, REV, checked=True))
    body = cli.created[0][1]
    assert body["metadata"]["parent_id"] == EU.project_id
    assert body["spec"]["filesystems"][0]["mount_tag"] == "flash-serving-cache"
    cli.price_map[("eu-north1", H100)] = Decimal("2.01")
    fleet._prices = (0.0, {})
    with pytest.raises(NoCapacityError, match=r"\$2.00"):
        run(fleet.launch("2" * 32, BASE, render, REV, checked=True))


def test_equal_prices_follow_site_order(tmp_path):
    cli = FakeCli({("us-central1", H100): "1.5", ("eu-north1", H100): "1.5"})
    fleet = make_fleet(tmp_path, cli, settings(EU, US))  # US first regardless of input order
    run(fleet.launch(OWNER, BASE, render, REV, checked=True))
    assert cli.created[0][1]["metadata"]["parent_id"] == EU.project_id  # given order kept


def test_spot_class_follows_the_model(tmp_path):
    cli = FakeCli({("us-central1", H100): "1.0", ("us-central1", H200): "1.9"})
    fleet = make_fleet(tmp_path, cli, settings(US))
    run(fleet.launch(OWNER, MOE, render, REV, checked=True))
    assert cli.created[0][1]["spec"]["resources"]["platform"] == H200


def _busy(project, count, labels=None, *, ip=False):
    return [
        row(
            project,
            f"vm-{project}-{i}",
            labels or {"flash-owner": "flash-training"},
            ip="1.2.3.4" if ip else "",
        )
        for i in range(count)
    ]


@pytest.mark.parametrize(
    ("rows", "reason"),
    [
        (_busy(US.project_id, 6), "training reserve"),  # 6 + 1 > 8 - 2
        (_busy(US.project_id, 4, {"flash-owner": "flash-serving"}), "serving limit"),
        (_busy(US.project_id, 3, ip=True) + _busy(US.project_id, 7, ip=True, labels={}), "ips"),
    ],
)
def test_a_full_site_is_skipped(tmp_path, rows, reason):
    us = site("second", "us-central1", preemptible_vm_limit=20 if reason == "ips" else 8)
    cli = FakeCli({("us-central1", H100): "1.0", ("eu-north1", H100): "1.5"}, {us.project_id: rows})
    fleet = make_fleet(tmp_path, cli, settings(us, EU))
    run(fleet.launch(OWNER, BASE, render, REV, checked=True))
    assert cli.created[0][1]["metadata"]["parent_id"] == EU.project_id, reason


def test_refusals_move_on_and_are_skipped_for_ten_minutes(tmp_path):
    cli = FakeCli({("us-central1", H100): "1.0", ("eu-north1", H100): "1.5"})
    cli.refuse = {US.project_id: "ResourceExhausted", EU.project_id: "ResourceExhausted"}
    clock = [1000.0]
    fleet = make_fleet(tmp_path, cli)
    fleet.clock = lambda: clock[0]
    with pytest.raises(NoCapacityError, match="refused"):
        run(fleet.launch(OWNER, BASE, render, REV, checked=True))
    assert run(fleet.ledger.get(OWNER)) is None  # a refusal created nothing
    cli.refuse = {}
    with pytest.raises(NoCapacityError):
        run(fleet.launch(OWNER, BASE, render, REV, checked=True))  # both still skipped
    clock[0] += 601
    run(fleet.launch(OWNER, BASE, render, REV, checked=True))
    assert len(cli.created) == 1


def test_an_ambiguous_create_keeps_its_lease_and_is_never_repeated(tmp_path):
    cli = FakeCli({("us-central1", H100): "1.0"})
    cli.ambiguous = {US.project_id}
    fleet = make_fleet(tmp_path, cli, settings(US))
    with pytest.raises(NebiusApiError):
        run(fleet.launch(OWNER, BASE, render, REV, checked=True))
    assert run(fleet.ledger.get(OWNER))["instance_id"] is None
    cli.ambiguous = set()
    # The same owner reconciles instead of creating a second VM.
    assert run(fleet.launch(OWNER, BASE, render, REV, checked=True)) == {"status": "pending"}
    assert cli.created == []


# ---- inspect, heartbeat, reap ---------------------------------------------------------------------
def _launched(tmp_path, spot=None):
    cli = FakeCli({("us-central1", H100): "1.0"})
    fleet = make_fleet(tmp_path, cli, spot or settings(US))
    run(fleet.launch(OWNER, BASE, render, REV, checked=True))
    return cli, fleet, cli.instances[US.project_id][0]


def test_inspect_maps_nebius_states(tmp_path):
    cli, fleet, vm = _launched(tmp_path)
    assert run(fleet.inspect(OWNER))["status"] == "booting"
    vm["status"] = {
        "state": "RUNNING",
        "network_interfaces": [{"public_ip_address": {"address": "89.1.2.3/32"}}],
    }
    assert run(fleet.inspect(OWNER)) == {
        "id": vm["metadata"]["id"],
        "state": "RUNNING",
        "status": "active",
        "ip": "89.1.2.3",
    }
    vm["status"]["state"] = "STOPPED"
    assert run(fleet.inspect(OWNER))["status"] == "terminated"
    cli.instances[US.project_id].clear()
    assert run(fleet.inspect(OWNER))["status"] == "terminated"


def test_heartbeat_marks_ready_only_for_the_right_worker(tmp_path):
    _, fleet, _ = _launched(tmp_path)
    health = {"ok": True, "base_model": BASE, "deployment_sha": REV, "configured_gpu": "H100"}
    run(fleet.heartbeat(OWNER, health))
    assert run(fleet.ready_count(BASE, revision=REV)) == 1
    run(fleet.heartbeat(OWNER, {**health, "deployment_sha": "b" * 40}))
    assert run(fleet.ready_count(BASE)) == 0
    assert run(fleet.allocated_count(BASE)) == 1


def test_reap_deletes_preempted_and_unrecorded_vms_but_never_training_or_other_envs(tmp_path):
    cli, fleet, vm = _launched(tmp_path)
    health = {"ok": True, "base_model": BASE, "deployment_sha": REV, "configured_gpu": "H100"}
    run(fleet.heartbeat(OWNER, health))
    vm["status"]["state"] = "STOPPED"  # preempted
    serving = {"flash-owner": "flash-serving", "flash-environment": "main"}
    cli.instances[US.project_id] += [
        row(US.project_id, "flash-main-orphan", serving, rid="orphan"),
        row(US.project_id, "train", {"flash-owner": "flash-training"}, "STOPPED", rid="train"),
        row(US.project_id, "devvm", {**serving, "flash-environment": "dev"}, rid="dev"),
        row(US.project_id, "test", {**serving, "flash-owner": "flash-serving-test"}, rid="test"),
    ]
    result = run(fleet.reap())
    assert sorted(cli.deleted) == sorted([vm["metadata"]["id"], "orphan"])
    assert result["expired_owners"] == 2
    record = run(fleet.ledger.get(OWNER))
    assert record["released"]
    assert record["preempted"]
    with pytest.raises(RuntimeError, match="released"):
        run(fleet.heartbeat(OWNER, health))  # the replica's next heartbeat ends it


def test_release_deletes_by_ownership(tmp_path):
    cli, fleet, vm = _launched(tmp_path)
    run(fleet.release(OWNER))
    assert cli.deleted == [vm["metadata"]["id"]]
    assert run(fleet.ledger.get(OWNER))["released"]


def test_shadow_workers_are_never_counted(tmp_path):
    cli = FakeCli({("us-central1", H100): "1.0"})
    fleet = make_fleet(tmp_path, cli, settings(US))
    run(fleet.launch(OWNER, BASE, render, REV, shadow=True))
    assert run(fleet.allocated_count(BASE)) == 0
    assert run(fleet.allocations(BASE, REV)) == (0, 0)


def test_storm_guard_skips_sites_then_models():
    clock = [0.0]
    guard = StormGuard(clock=lambda: clock[0])
    guard.preempted("a", BASE)
    assert not guard.site_blocked("a")
    clock[0] += 60
    guard.preempted("a", BASE)
    assert guard.site_blocked("a")
    assert not guard.model_blocked(BASE)
    guard.preempted("b", BASE)
    assert guard.model_blocked(BASE)
    clock[0] += 2 * 3600 + 1
    assert not guard.site_blocked("a")
    assert not guard.model_blocked(BASE)


def test_a_storm_blocked_site_is_skipped(tmp_path):
    cli = FakeCli({("us-central1", H100): "1.0", ("eu-north1", H100): "1.5"})
    fleet = make_fleet(tmp_path, cli)
    fleet.storm.site_until[US.key] = fleet.clock() + 100
    run(fleet.launch(OWNER, BASE, render, REV, checked=True))
    assert cli.created[0][1]["metadata"]["parent_id"] == EU.project_id


# ---- provider choice ---------------------------------------------------------------------------------
class FakeLambdaFleet:
    environment = "main"
    api = object()

    def __init__(self, tmp_path, *, capacity=True):
        self.ledger = SqliteLedger(open_database(str(tmp_path / "s.db")), "leases")
        self.capacity, self.launched, self.shared_capacity = capacity, [], None

    async def allocations(self, model, revision):
        return 0, 0

    async def launch(self, owner, model, user_data, revision, *, checked=False):
        if not self.capacity:
            raise NoCapacityError("no Lambda")
        self.launched.append((owner, user_data))
        await self.ledger.put(owner, {"model": model, "revision": revision, "heartbeat": 0})
        return {"id": "l-1", "status": "booting"}

    async def allocated_count(self, model, *, exclude_revision=None):
        return 1

    async def ready_count(self, model, *, revision=None):
        return 1

    async def reap(self):
        return {"expired_owners": 1}


def bootstrap(provider, site_):
    return f"{provider}:{site_.key if site_ else '-'}"


def chooser(tmp_path, cli, spot=None, *, lambda_capacity=True):
    spot = spot or settings(US)
    return FleetChooser(
        FakeLambdaFleet(tmp_path, capacity=lambda_capacity), make_fleet(tmp_path, cli, spot), spot
    )


def test_spot_first_then_lambda_and_lease_routing(tmp_path):
    cli = FakeCli({("us-central1", H100): "1.0"})
    fleets = chooser(tmp_path, cli)
    assert run(fleets.launch(OWNER, BASE, bootstrap, REV))["provider"] == "nebius"
    assert cli.created[0][1]["spec"]["cloud_init_user_data"] == "nebius:second/us-central1"
    cli.price_map.clear()
    fleets.nebius._prices = (0.0, {})
    result = run(fleets.launch("2" * 32, BASE, bootstrap, REV))
    assert result["provider"] == "lambda"
    assert fleets.fleets["lambda"].launched == [("2" * 32, "lambda:-")]
    assert run(fleets.provider_of(OWNER)) == "nebius"
    assert run(fleets.provider_of("2" * 32)) == "lambda"
    assert run(fleets.ledger.get("2" * 32))["provider"] == "lambda"
    assert run(fleets.allocated_count(BASE)) == 2  # one Spot + the fake Lambda's one
    assert run(fleets.reap())["expired_owners"] == 1


def test_spot_is_skipped_unless_serving_the_model(tmp_path):
    cli = FakeCli({("us-central1", H100): "1.0"})
    for spot in (settings(US, mode="shadow"), settings(US, models=frozenset({MOE}))):
        fleets = chooser(tmp_path, cli, spot)
        assert fleets.providers_for(BASE) == ("lambda",)
    fleets = chooser(tmp_path, cli)
    fleets.nebius.storm.model_until[BASE] = fleets.nebius.clock() + 60
    assert fleets.providers_for(BASE) == ("lambda",)


def test_a_spot_only_launch_never_falls_back_to_lambda(tmp_path):
    fleets = chooser(tmp_path, FakeCli({}))
    with pytest.raises(NoCapacityError):
        run(fleets.launch(OWNER, BASE, bootstrap, REV, providers=("nebius",)))
    assert fleets.fleets["lambda"].launched == []


def test_a_slow_spot_create_does_not_block_lambda(tmp_path):
    async def go():
        cli = FakeCli({("us-central1", H100): "1.0"})
        cli.gate = asyncio.Event()
        fleets = chooser(tmp_path, cli)
        spot = asyncio.create_task(fleets.launch(OWNER, BASE, bootstrap, REV))
        await asyncio.sleep(0.01)
        assert fleets.locks["nebius"].locked()
        result = await asyncio.wait_for(
            fleets.launch("2" * 32, BASE, bootstrap, REV, providers=("lambda",)), 1
        )
        assert result["provider"] == "lambda"
        cli.gate.set()
        assert (await spot)["provider"] == "nebius"

    run(go())


# ---- pool wiring ----------------------------------------------------------------------------------------
class SpotHost:
    def __init__(self, serves=True, shadow=False, keeps=None, shadow_keeps=None):
        self.revision = REV
        self.tls_store = SimpleNamespace(put=self._noop, delete=self._noop)
        self.serves, self.shadow = serves, shadow
        self.keeps = serves if keeps is None else keeps
        self.shadow_keeps = shadow if shadow_keeps is None else shadow_keeps

    async def _noop(self, *a):
        return None

    def spot_serves(self, model):
        return self.serves

    def spot_shadow(self, model):
        return self.shadow

    def spot_keeps(self, model):
        return self.keeps

    def spot_shadow_keeps(self, model):
        return self.shadow_keeps


def _ready(pool, owner, provider="lambda", in_flight=0, last_active=None):
    import time

    replica = Replica(owner, pool.model, REV, {})
    replica.ready = replica.was_ready = replica.launched = True
    replica.provider, replica.in_flight = provider, in_flight
    replica.last_active = time.monotonic() if last_active is None else last_active
    pool.replicas[owner] = replica
    return replica


def _capture_starts(pool, monkeypatch):
    started = []
    monkeypatch.setattr(pool, "_new_replica", lambda: Replica(f"n{len(started)}", BASE, REV, {}))
    monkeypatch.setattr(
        pool,
        "start",
        lambda r, adopted=False: started.append(r) or pool.replicas.__setitem__(r.owner, r),
    )
    return started


def test_rebalance_launches_one_spot_surge_and_drains_a_lambda_worker(monkeypatch):
    async def go():
        pool = LambdaPool(BASE, SpotHost())
        started = _capture_starts(pool, monkeypatch)
        await PrimaryPool(pool).update_autoscaler.aio(min_containers=1, max_containers=4)
        busy = _ready(pool, "busy", in_flight=2)
        idle = _ready(pool, "idle")
        await pool.tick()
        await pool.tick()  # one surge at a time
        assert len(started) == 1
        assert started[0].only_provider == ("nebius",)
        surge = started[0]
        assert surge.rebalance
        surge.provider, surge.ready, surge.was_ready = "nebius", True, True
        await pool.tick()
        assert idle.retiring
        assert not busy.retiring
        assert not idle.routable()

    run(go())


def test_no_rebalance_without_spot_or_after_a_failed_surge(monkeypatch):
    async def go():
        pool = LambdaPool(BASE, SpotHost(serves=False))
        started = _capture_starts(pool, monkeypatch)
        await PrimaryPool(pool).update_autoscaler.aio(min_containers=1, max_containers=4)
        _ready(pool, "l1")
        await pool.tick()
        assert started == []
        pool.host.serves = True
        pool.rebalance_after = float("inf")  # a surge just failed: back off
        await pool.tick()
        assert started == []

    run(go())


def test_lambda_workers_retire_before_spot(monkeypatch):
    async def go():
        pool = LambdaPool(BASE, SpotHost(serves=False, keeps=True))  # no rebalance, Spot kept
        _capture_starts(pool, monkeypatch)
        monkeypatch.setattr("flash.serving.vm.lambda_pool.LAMBDA_PROXY_SCALEDOWN_SECONDS", -1)
        pool.target, pool.maximum = 1, 4
        spot = _ready(pool, "spot", provider="nebius", last_active=0.0)
        lam = _ready(pool, "lambda", last_active=10.0)  # more recently active, still goes first
        retired = []
        monkeypatch.setattr(
            pool, "retire", lambda r: retired.append(r.owner) or setattr(r, "retiring", True)
        )
        await pool.tick()
        assert retired == ["lambda"]
        assert not spot.retiring
        assert lam.retiring

    run(go())


def test_shadow_replicas_are_launched_but_never_routed(monkeypatch):
    async def go():
        pool = LambdaPool(BASE, SpotHost(serves=False, shadow=True))
        started = _capture_starts(pool, monkeypatch)
        await pool.tick()  # even unconfigured: the soak worker is independent of demand
        await pool.tick()
        assert len(started) == 1
        assert started[0].shadow
        assert started[0].only_provider == ("nebius",)
        started[0].ready = True
        assert not started[0].routable()
        assert pool._pick() is None
        assert pool.stats().num_total_runners == 0

    run(go())


def test_reserved_pools_never_launch_spot(monkeypatch):
    async def go():
        pool = LambdaPool(BASE, SpotHost())
        started = _capture_starts(pool, monkeypatch)
        await PrimaryPool(pool).update_autoscaler.aio(min_containers=1, max_containers=4)
        reserved_replica = _ready(pool, "reserved-1")
        reserved_replica.reserved_slot = 1
        pool.router = SimpleNamespace(pick=lambda *a: reserved_replica)
        _ready(pool, "l1")
        await pool.tick()
        assert started == []

    run(go())


def test_host_wires_the_chooser_only_when_spot_is_on(tmp_path):
    def make(spot, lambda_control=True):
        return host_module.VmEnginePool(
            environment="main",
            revision=REV,
            credentials={},
            database_path=str(tmp_path / f"{spot.mode}.db"),
            lambda_control=lambda_control,
            deepseek_scaler=False,
            lambda_api=SimpleNamespace(),
            modal_engine=lambda model: None,
            deepinfer=SimpleNamespace(),
            nebius=spot,
            nebius_cli=FakeCli({}),
        )

    off = make(spot_config.Settings())  # Spot off and no sites: the plain Lambda fleet
    assert not off._chooser
    assert off.status()["nebius_spot"] is None
    on = make(settings(US))
    assert on._chooser
    assert on.fleet.shared_capacity is on.capacity
    assert on.spot_serves(BASE)
    assert not on.spot_shadow(BASE)
    assert on.status()["nebius_spot"]["mode"] == "serve"
    with pytest.raises(ValueError, match="LAMBDA_CONTROL"):
        make(settings(US), lambda_control=False)
    with pytest.raises(NoCapacityError, match="off"):
        run(off.fleet_call("launch", OWNER, BASE, bootstrap, REV, providers=("nebius",)))


def test_live_prices_read_the_public_price_list_as_nebius_returns_it(monkeypatch):
    """The live API sends lowercase currency and string values across pages (seen 2026-12-17)."""
    import httpx

    from flash.serving.nebius_cloud import fleet as fleet_module

    pages = {
        "": {
            "items": [
                {
                    "region": "eu-north1",
                    "computeInstance": {"platform": "gpu-h100-sxm"},
                    "price": {"value": "1.767", "currency": "usd", "unitTitle": "GPU hour"},
                }
            ],
            "nextPageToken": "p2",
        },
        "p2": {
            "items": [
                {
                    "region": "us-central1",
                    "computeInstance": {"platform": "gpu-h200-sxm"},
                    "price": {"value": "2.062", "currency": "USD", "unitTitle": "GPU hour"},
                },
                {
                    "region": "eu-west1",
                    "computeInstance": {"platform": "gpu-h200-sxm"},
                    "price": {"value": "9", "currency": "eur", "unitTitle": "GPU hour"},
                },
            ]
        },
    }

    def handler(request):
        return httpx.Response(200, json=pages[request.url.params.get("pageToken", "")])

    real_client = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw)
    )
    prices = fleet_module._live_prices()
    assert prices == {
        ("eu-north1", "gpu-h100-sxm"): fleet_module.Decimal("1.767"),
        ("us-central1", "gpu-h200-sxm"): fleet_module.Decimal("2.062"),
    }


# ---- review fixes (PR #2113) --------------------------------------------------------------------
class _HealthTransport:
    def __init__(self, health):
        self.health = health

    async def call(self, path, body=None):
        return dict(self.health)

    async def aclose(self):
        return None


class _FleetRecorder:
    def __init__(self):
        self.heartbeats, self.launches = [], []

    async def heartbeat(self, owner, health=None):
        self.heartbeats.append(health)

    async def inspect(self, owner):
        return {"status": "active", "ip": "203.0.113.9"}


def test_a_draining_worker_leaves_routing_and_is_replaced(monkeypatch):
    async def go():
        host = SpotHost(serves=False, keeps=True)
        host.fleet = _FleetRecorder()
        pool = LambdaPool(BASE, host)
        started = _capture_starts(pool, monkeypatch)
        await PrimaryPool(pool).update_autoscaler.aio(min_containers=1, max_containers=4)
        worker = _ready(pool, "w")
        worker.transport = _HealthTransport(
            {"ok": True, "draining": True, "base_model": BASE, "deployment_sha": REV}
        )
        await pool._heartbeat(worker)
        assert worker.retiring
        assert not worker.routable()
        # the fleet never counts it as ready again
        assert host.fleet.heartbeats[-1]["ok"] is False
        await pool.tick()
        assert len(started) == 1  # a replacement for the drained worker

    run(go())


def test_a_worker_draining_at_startup_never_becomes_ready():
    async def go():
        host = SpotHost()
        host.fleet = _FleetRecorder()
        pool = LambdaPool(BASE, host)
        replica = Replica("w", BASE, REV, {})
        replica.transport = _HealthTransport(
            {"ok": True, "draining": True, "base_model": BASE, "deployment_sha": REV}
        )
        with pytest.raises(RuntimeError, match="draining"):
            await pool._wait_ready(replica)
        assert not replica.ready

    run(go())


def test_mark_draining_skips_reserved_slots():
    async def go():
        pool = LambdaPool(BASE, SpotHost())
        worker = _ready(pool, "w")
        slot = _ready(pool, "slot")
        slot.reserved_slot = 1
        assert pool.mark_draining("w")
        assert not pool.mark_draining("w")  # already draining
        assert not pool.mark_draining("slot")
        assert not pool.mark_draining("missing")
        assert worker.retiring
        assert not slot.retiring

    run(go())


class _FullLambdaFleet(FakeLambdaFleet):
    async def allocations(self, model, revision):
        return 4, 4  # the model's maximum of current-release Lambda workers


def test_a_rebalance_may_surge_one_worker_over_a_full_pool(tmp_path):
    cli = FakeCli({("us-central1", H100): "1.0"})
    spot = settings(US)
    fleets = FleetChooser(_FullLambdaFleet(tmp_path), make_fleet(tmp_path, cli, spot), spot)
    with pytest.raises(NoCapacityError, match="limit"):
        run(fleets.launch(OWNER, BASE, bootstrap, REV, providers=("nebius",)))
    result = run(fleets.launch(OWNER, BASE, bootstrap, REV, providers=("nebius",), rebalance=True))
    assert result["provider"] == "nebius"


def test_the_pool_carries_rebalance_intent_to_the_launch(monkeypatch):
    async def go():
        calls = []

        class Host(SpotHost):
            async def fleet_call(self, name, *args, **kwargs):
                calls.append(kwargs)
                return {"provider": "nebius"}

            fleet = SimpleNamespace()

        pool = LambdaPool(BASE, Host())
        monkeypatch.setattr(pool, "_bootstrap", lambda replica: "cloud-init")
        surge = Replica("s", BASE, REV, {})
        surge.only_provider, surge.rebalance = ("nebius",), True
        await pool._launch(surge)
        assert calls[0]["rebalance"] is True

    run(go())


def test_a_preemption_after_a_failed_heartbeat_still_counts_for_the_storm_guard(tmp_path):
    cli = FakeCli({("us-central1", H100): "1.0"})
    fleet = make_fleet(tmp_path, cli, settings(US))
    run(fleet.launch(OWNER, BASE, render, REV, checked=True))
    health = {"ok": True, "base_model": BASE, "deployment_sha": REV, "configured_gpu": "H100"}
    run(fleet.heartbeat(OWNER, health))
    run(fleet.heartbeat(OWNER, None))  # the worker stopped answering: readiness cleared
    assert run(fleet.ledger.get(OWNER))["ready_at"] == 0
    cli.instances[US.project_id][0]["status"]["state"] = "STOPPED"
    assert run(fleet.inspect(OWNER))["status"] == "terminated"
    assert run(fleet.ledger.get(OWNER))["preempted"]
    assert fleet.storm.sites[US.key]


def _host(tmp_path, spot, name):
    return host_module.VmEnginePool(
        environment="main",
        revision=REV,
        credentials={},
        database_path=str(tmp_path / f"{name}.db"),
        lambda_control=True,
        deepseek_scaler=False,
        lambda_api=SimpleNamespace(),
        modal_engine=lambda model: None,
        deepinfer=SimpleNamespace(),
        nebius=spot,
        nebius_cli=FakeCli({("us-central1", H100): "1.0"}),
    )


def test_spot_off_keeps_lifecycle_for_existing_spot_workers(tmp_path, monkeypatch):
    assert spot_config.settings_from_env({}, lambda_control=True).sites == ()
    raw = json.dumps(
        {
            "second": {
                "profile": "p",
                "tenant_id": "tenant-1",
                "regions": {
                    "us-central1": {
                        "project_id": "project-1",
                        "subnet_id": "vpcsubnet-1",
                        "image_id": "computeimage-1",
                    }
                },
            }
        }
    )
    kept = spot_config.settings_from_env({"FLASH_VM_NEBIUS_SITES": raw}, lambda_control=True)
    assert (kept.mode, [s.key for s in kept.sites]) == ("off", ["second/us-central1"])
    assert not kept.enabled
    off = _host(tmp_path, settings(US, mode="off"), "off")
    assert off._chooser  # sites configured: Spot leases are still managed
    assert not off.spot_serves(BASE)
    assert not off.spot_keeps(BASE)
    assert off.fleet.providers_for(BASE) == ("lambda",)

    async def go():
        pool = off.pools[BASE]
        monkeypatch.setattr(pool, "start", lambda r, adopted=False: None)
        spot_worker = _ready(pool, "spot", provider="nebius")
        await pool.tick()
        assert spot_worker.retiring  # drained, then released (deleted) once idle

    run(go())


def test_adopt_keeps_spot_pins_even_without_spot_sites(tmp_path):
    async def go():
        host = _host(tmp_path, spot_config.Settings(), "plain")
        assert not host._chooser
        await host._nebius_ledger.put(OWNER, {"model": BASE, "revision": REV, "heartbeat": 0})
        await host.tls_store.put(OWNER, {"cert": "c", "token": "t"})
        await host._adopt()
        assert await host.tls_store.get(OWNER) is not None

    run(go())


def test_obsolete_shadow_workers_are_released_before_a_replacement(monkeypatch):
    async def go():
        host = SpotHost(serves=False, shadow=True)
        pool = LambdaPool(BASE, host)
        started = _capture_starts(pool, monkeypatch)
        old = _ready(pool, "old-shadow")
        old.shadow, old.revision = True, "b" * 40  # soaking the previous release
        retired = []
        monkeypatch.setattr(
            pool, "retire", lambda r: retired.append(r.owner) or setattr(r, "retiring", True)
        )
        await pool.tick()
        assert retired == ["old-shadow"]
        assert len(started) == 1
        assert started[0].shadow
        host.shadow = host.shadow_keeps = False  # switched to serve/off: no soak worker at all
        await pool.tick()
        assert retired == ["old-shadow", started[0].owner]

    run(go())


def test_shadows_do_not_hold_the_scale_down_floor(monkeypatch):
    async def go():
        pool = LambdaPool(BASE, SpotHost(serves=False, keeps=True, shadow=True))
        _capture_starts(pool, monkeypatch)
        monkeypatch.setattr("flash.serving.vm.lambda_pool.LAMBDA_PROXY_SCALEDOWN_SECONDS", -1)
        pool.target, pool.maximum = 1, 4
        production = _ready(pool, "prod")
        shadow = _ready(pool, "shadow", provider="nebius")
        shadow.shadow = True
        await pool.tick()
        assert not production.retiring  # the only routable worker stays at the floor
        assert not shadow.retiring

    run(go())


def test_a_test_fleet_reaps_only_its_own_label(tmp_path):
    cli = FakeCli({("us-central1", H100): "1.0"})
    fleet = make_fleet(tmp_path, cli, settings(US), owner_label="flash-serving-test")
    serving = {"flash-owner": "flash-serving", "flash-environment": "main"}
    cli.instances[US.project_id] = [
        row(US.project_id, "deployed", serving, rid="deployed"),
        row(US.project_id, "test", {**serving, "flash-owner": "flash-serving-test"}, rid="test"),
    ]
    run(fleet.reap())
    assert cli.deleted == ["test"]  # the unrecorded test VM; never the deployed worker
    with pytest.raises(ValueError, match="flash-serving"):
        make_fleet(tmp_path, cli, settings(US), owner_label="flash-training")


def test_an_adopted_surge_still_replaces_a_lambda_worker(monkeypatch):
    async def go():
        pool = LambdaPool(BASE, SpotHost())
        _capture_starts(pool, monkeypatch)
        await PrimaryPool(pool).update_autoscaler.aio(min_containers=1, max_containers=2)
        # After a host restart: a full pool plus a ready Spot surge, all flags lost.
        lambdas = [_ready(pool, "l1", in_flight=1), _ready(pool, "l2")]
        _ready(pool, "spot", provider="nebius")
        await pool.tick()
        assert [r.owner for r in lambdas if r.retiring] == ["l2"]
        await pool.tick()
        assert [r.owner for r in lambdas if r.retiring] == ["l2"]  # one, not more

    run(go())
