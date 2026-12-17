"""Nebius Spot CLI, config, prices, capacity and VM ownership contracts; no paid resources."""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import time
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from flash.providers.core.base import CapacityUnavailableError, UnreconciledCreateError
from flash.providers.nebius import api, bootstrap, capacity, client, config, prices, queue
from flash.providers.nebius.handles import SpotJobHandle
from flash.providers.nebius.prices import Offer

REGIONS = {
    "eu-north1": {
        "project_id": "project-eunorth",
        "subnet_id": "vpcsubnet-eunorth",
        "image_id": "computeimage-eunorth",
        "preemptible_vm_limit": 10,
    },
    "us-central1": {
        "project_id": "project-uscentral",
        "subnet_id": "vpcsubnet-uscentral",
        "image_id": "computeimage-uscentral",
    },
}


def configure(monkeypatch, regions=None):
    monkeypatch.setenv("FLASH_NEBIUS_TENANT_ID", "tenant-test")
    monkeypatch.setenv("FLASH_NEBIUS_REGIONS", json.dumps(REGIONS if regions is None else regions))
    monkeypatch.setattr(config.shutil, "which", lambda name: "/usr/local/bin/nebius")


@pytest.fixture(autouse=True)
def nebius_env(monkeypatch):
    configure(monkeypatch)
    monkeypatch.setattr(api, "CREATE_RECHECK_SECONDS", 0)
    monkeypatch.setattr(api, "_delete_requested", {})


def labels(run_id="test", attempt=0):
    return {
        "flash-owner": "flash-training",
        "flash-run": run_id,
        "flash-attempt": str(attempt),
        "flash-spec": hashlib.sha256(b"{}").hexdigest(),
        "flash-source": hashlib.sha256(b"{}").hexdigest(),
    }


def owned_vm(**changes):
    """A Flash-owned VM as `nebius compute instance list` returns it."""
    vm = {
        "metadata": {
            "id": "computeinstance-test",
            "name": "flash-test-a0",
            "labels": labels(),
        },
        "spec": {"preemptible": {"on_preemption": "STOP"}},
        "status": {"state": "RUNNING"},
    }
    for key, value in changes.items():
        if key in ("id", "name", "labels"):
            vm["metadata"][key] = value
        elif key == "state":
            vm["status"]["state"] = value
        else:
            vm[key] = value
    return vm


class FakeNebius:
    """Answers the CLI calls Flash makes, per project; records every call."""

    def __init__(self):
        self.instances = {region["project_id"]: [] for region in REGIONS.values()}
        self.policies = {region["project_id"]: [] for region in REGIONS.values()}
        self.calls = []
        self.profiles = []
        self.created = []
        self.deleted = []
        self.create_error = None
        self.late_vm = None  # added to its project after a failed create (a late materialization)

    def __call__(self, *args, body=None, deadline_at=None, timeout_s=60, profile=""):
        self.calls.append(args)
        self.profiles.append(profile)
        if args[:4] == ("iam", "v2", "project", "list"):
            return {"items": [{"metadata": {"id": project}} for project in self.instances]}
        if args[:3] == ("compute", "instance", "list"):
            return {"items": list(self.instances[args[args.index("--parent-id") + 1]])}
        if args[:3] == ("compute", "instance", "create"):
            self.created.append(body)
            if self.create_error is not None:
                if self.late_vm is not None:
                    self.instances[body["metadata"]["parent_id"]].append(self.late_vm)
                raise self.create_error
            vm = owned_vm(
                id=f"computeinstance-new{len(self.created)}",
                name=body["metadata"]["name"],
                labels=body["metadata"]["labels"],
                state="STARTING",
            )
            self.instances[body["metadata"]["parent_id"]].append(vm)
            return {"metadata": {"id": vm["metadata"]["id"]}}
        if args[:3] == ("compute", "instance", "delete"):
            instance_id = args[args.index("--id") + 1]
            self.deleted.append(instance_id)
            for rows in self.instances.values():
                rows[:] = [row for row in rows if row["metadata"]["id"] != instance_id]
            return {}
        if args[:3] == ("billing", "pricing-policy", "list"):
            return {"items": list(self.policies[args[args.index("--parent-id") + 1]])}
        if args[:3] == ("billing", "pricing-policy", "create"):
            project = args[args.index("--parent-id") + 1]
            policy = {
                "metadata": {
                    "id": f"pricingpolicy-{len(self.policies[project]) + 1}",
                    "name": args[args.index("--name") + 1],
                },
                "spec": {
                    "compute_instance_spec": {
                        "v1": {
                            "platform": args[args.index("--compute-instance-spec-v1-platform") + 1]
                        }
                    },
                    "pricing": {
                        "max_price_v1": {
                            "max_price": args[args.index("--pricing-max-price-v1-max-price") + 1]
                        }
                    },
                },
            }
            self.policies[project].append(policy)
            return {"metadata": {"id": policy["metadata"]["id"]}}
        raise AssertionError(f"unexpected nebius call {args}")


@pytest.fixture
def fake(monkeypatch):
    nebius = FakeNebius()
    monkeypatch.setattr(client, "call", nebius)
    monkeypatch.setattr(api, "call", nebius)
    return nebius


def payload(run_id="test", attempt=0):
    return {
        "run_id": run_id,
        "attempt": attempt,
        "hf_repo": "org/artifacts",
        "phase": "sft",
        "job_spec_json": "{}",
        "source_snapshot": {},
        "env": {"FLASH_ARTIFACT_BLOB_SAS_URL": "https://blob.example/c?sig=secret"},
    }


def launch(monkeypatch, *, count=1, gpu="H200", attempt=0, region="eu-north1", run_id="test"):
    monkeypatch.setattr(bootstrap, "startup_script", lambda *a, **kw: "#!/bin/bash\ntrue\n")
    return api.create(
        name=f"flash-{run_id}-a{attempt}",
        offer=Offer(gpu, count, 1.5, region),
        payload=payload(run_id, attempt),
        image_reference="worker",
        gpu=gpu,
        gpu_count=count,
        capsule=b"capsule",
        disk_gb=500,
        deadline_at=time.time() + 100,
    )


@pytest.mark.parametrize(
    ("job_spec_json", "public"),
    [
        ('{"algorithm": "sft"}', False),
        ('{"algorithm": "grpo"}', False),
        ("{}", False),
        ('{"algorithm": "custom"}', True),  # its controller connects straight to the VM
        ("not json", True),  # unreadable: keep the always-reachable behavior
    ],
)
def test_only_custom_sessions_take_a_public_ipv4(monkeypatch, fake, job_spec_json, public):
    monkeypatch.setattr(bootstrap, "startup_script", lambda *a, **kw: "#!/bin/bash\ntrue\n")
    api.create(
        name="flash-test-a0",
        offer=Offer("H200", 1, 1.5, "eu-north1"),
        payload={**payload(), "job_spec_json": job_spec_json},
        image_reference="worker",
        gpu="H200",
        gpu_count=1,
        capsule=b"capsule",
        disk_gb=500,
        deadline_at=time.time() + 100,
    )
    (interface,) = fake.created[0]["spec"]["network_interfaces"]
    assert interface["ip_address"] == {}
    assert ("public_ip_address" in interface) is public


# --- configuration ---------------------------------------------------------------------------


def test_regions_parse_with_optional_slot_limit():
    regions = config.regions()
    assert list(regions) == ["eu-north1", "us-central1"]
    assert regions["eu-north1"].project_id == "project-eunorth"
    assert regions["eu-north1"].preemptible_vm_limit == 10
    assert regions["us-central1"].preemptible_vm_limit is None
    assert config.configured()


@pytest.mark.parametrize(
    "bad",
    [
        [],
        {"eu-north1": "project-x"},
        {"eu-north1": {"project_id": "p", "subnet_id": "s"}},
        {"eu-north1": {**REGIONS["eu-north1"], "preemptible_vm_limit": 0}},
        {"eu-north1": {**REGIONS["eu-north1"], "preemptible_vm_limit": "10"}},
    ],
)
def test_malformed_regions_leave_spot_unconfigured(monkeypatch, bad):
    configure(monkeypatch, bad)
    with pytest.raises(ValueError, match="FLASH_NEBIUS_REGIONS"):
        config.regions()
    assert not config.configured()


def test_configuration_needs_tenant_regions_and_cli(monkeypatch):
    monkeypatch.setattr(config.shutil, "which", lambda name: None)
    assert not config.configured()
    configure(monkeypatch)
    monkeypatch.delenv("FLASH_NEBIUS_TENANT_ID")
    assert not config.configured()
    with pytest.raises(RuntimeError, match="Configure"):
        config.scope_fingerprint()


def test_ownership_is_the_tenant_not_the_region_list(monkeypatch):
    before = config.scope_fingerprint()
    configure(monkeypatch, {"eu-north1": REGIONS["eu-north1"]})
    assert config.scope_fingerprint() == before  # dropping a region keeps live handles owned
    monkeypatch.setenv("FLASH_NEBIUS_TENANT_ID", "tenant-other")
    assert config.scope_fingerprint() != before


# --- CLI client ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("stderr", "code"),
    [
        (b"rpc error: code = ResourceExhausted desc = quota exceeded", "ResourceExhausted"),
        (b"RESOURCE_EXHAUSTED", "ResourceExhausted"),
        (b"not enough resources in zone", "ResourceExhausted"),
        (b"code = PermissionDenied", "PermissionDenied"),
        (b"something unexpected", ""),
    ],
)
def test_cli_errors_keep_only_a_status_name(monkeypatch, stderr, code):
    def run(command, **kw):
        raise subprocess.CalledProcessError(1, command, stderr=stderr + b" token=secret-value")

    monkeypatch.setattr(client.subprocess, "run", run)
    with pytest.raises(client.NebiusApiError) as raised:
        client.call("compute", "instance", "list")
    assert raised.value.code == code
    assert "secret-value" not in str(raised.value)


def test_request_body_goes_through_a_private_file_never_argv(monkeypatch):
    seen = {}

    def run(command, **kw):
        path = command[command.index("--file") + 1]
        seen["argv"] = command
        with open(path) as stream:
            seen["body"] = json.load(stream)
        return SimpleNamespace(stdout=b'{"metadata": {"id": "computeinstance-x"}}')

    monkeypatch.setattr(client.subprocess, "run", run)
    result = client.call("compute", "instance", "create", body={"secret": "worker-sas"})
    assert result == {"metadata": {"id": "computeinstance-x"}}
    assert seen["body"] == {"secret": "worker-sas"}
    assert "worker-sas" not in " ".join(seen["argv"])
    assert seen["argv"][:3] == ["nebius", "--format", "json"]


def test_call_refuses_past_the_deadline():
    with pytest.raises(TimeoutError):
        client.call("compute", "instance", "list", deadline_at=time.time() - 1)


# --- prices ----------------------------------------------------------------------------------


def _price_page(items, *, age_s=10):
    snapshot = (datetime.now(UTC) - timedelta(seconds=age_s)).isoformat().replace("+00:00", "Z")
    return {
        "snapshotTime": snapshot,
        "items": [
            {
                "region": region,
                "computeInstance": {"platform": platform},
                "price": {"value": value, "currency": "usd", "unitTitle": "GPU hour"},
            }
            for region, platform, value in items
        ],
    }


def _serve_prices(monkeypatch, page):
    import httpx

    def handler(request):
        return httpx.Response(200, json=page)

    real = httpx.Client

    monkeypatch.setattr(
        httpx, "Client", lambda **kw: real(transport=httpx.MockTransport(handler), **kw)
    )


def test_offers_span_every_configured_region_with_a_price(monkeypatch):
    _serve_prices(
        monkeypatch,
        _price_page(
            [
                ("eu-north1", "gpu-h100-sxm", "0.99"),
                ("eu-north1", "gpu-h200-sxm", "1.55"),
                ("us-central1", "gpu-h200-sxm", "2.30"),  # above the H200 rate: still offered
                ("eu-west1", "gpu-h200-sxm", "1.40"),  # not configured
                ("us-central1", "gpu-b200-sxm", "2.70"),  # above the B200 rate: still offered
                ("us-central1", "gpu-b200-sxm-a", "0.99"),  # me-west1's platform name
                ("us-central1", "gpu-rtx6000", "0.50"),  # RTX Pro 6000, one card only
                ("us-central1", "gpu-rtx6000-a", "0.40"),  # eu-south1/uk-south2's platform name
            ]
        ),
    )
    offers = prices.affordable_offers()
    assert {(o.gpu, o.count, o.region) for o in offers} == {
        ("H100", 1, "eu-north1"),
        ("H200", 1, "eu-north1"),
        ("H200", 1, "us-central1"),
        ("B200", 1, "us-central1"),
        ("RTX Pro 6000", 1, "us-central1"),
    }


def test_prices_as_old_as_nebius_serves_them_are_accepted(monkeypatch):
    # live snapshots are routinely 250-300 s old; a 300 s limit left runs queued.
    _serve_prices(monkeypatch, _price_page([("eu-north1", "gpu-h100-sxm", "0.99")], age_s=290))
    assert {(offer.gpu, offer.region) for offer in prices.affordable_offers()} == {
        ("H100", "eu-north1")
    }


def test_stale_prices_fail_closed(monkeypatch):
    _serve_prices(monkeypatch, _price_page([("eu-north1", "gpu-h100-sxm", "0.99")], age_s=1200))
    from flash.providers.core.base import CapacityLookupError

    with pytest.raises(CapacityLookupError):
        prices.affordable_offers()


# --- capacity --------------------------------------------------------------------------------


def test_slot_count_includes_other_owners_and_skips_deleting(fake):
    project = REGIONS["eu-north1"]["project_id"]
    fake.instances[project] = [
        owned_vm(id=f"computeinstance-{i}", labels={"owner": "someone"}) for i in range(9)
    ] + [
        owned_vm(id="computeinstance-gone", state="DELETING"),
        owned_vm(id="computeinstance-ondemand", spec={}),
    ]
    assert capacity.preemptible_in_use("eu-north1") == 9
    assert capacity.slot_available("eu-north1")
    fake.instances[project].append(owned_vm(id="computeinstance-tenth"))
    assert not capacity.slot_available("eu-north1")
    # a region with no configured limit never waits on a slot (and lists nothing)
    calls = len(fake.calls)
    assert capacity.slot_available("us-central1")
    assert len(fake.calls) == calls
    assert fake.deleted == []


def _old(vm, age_s=600):
    created = datetime.now(UTC) - timedelta(seconds=age_s)
    vm["metadata"]["created_at"] = created.isoformat().replace("+00:00", "Z")
    return vm


def test_slot_check_deletes_owned_preempted_vms_and_frees_their_slots(fake):
    project = REGIONS["eu-north1"]["project_id"]
    stopped = [_old(owned_vm(id=f"computeinstance-stopped{i}", state="STOPPED")) for i in range(2)]
    others = [
        # another owner's stopped VM still counts and is never touched
        _old(owned_vm(id="computeinstance-foreign", labels={"owner": "x"}, state="STOPPED")),
        # a just-created VM Nebius still reconciles reads STOPPED: it is starting, not preempted
        owned_vm(id="computeinstance-fresh", status={"state": "STOPPED", "reconciling": True}),
        # settled STOPPED but only seconds old: left to its own create's reconciliation
        _old(owned_vm(id="computeinstance-young", state="STOPPED"), age_s=5),
        owned_vm(id="computeinstance-starting", state="STARTING"),
        *[_old(owned_vm(id=f"computeinstance-run{i}")) for i in range(4)],
    ]
    fake.instances[project] = stopped + others
    assert len(fake.instances[project]) == REGIONS["eu-north1"]["preemptible_vm_limit"]
    # 10 VMs held the 10-slot region full; the two preempted ones are deleted and stop counting
    assert capacity.slot_available("eu-north1")
    assert sorted(fake.deleted) == ["computeinstance-stopped0", "computeinstance-stopped1"]
    assert capacity.preemptible_in_use("eu-north1") == len(others)
    assert sorted(fake.deleted) == ["computeinstance-stopped0", "computeinstance-stopped1"]
    # the delete went out as the account owning the region
    assert {
        profile
        for args, profile in zip(fake.calls, fake.profiles, strict=True)
        if args[:3] == ("compute", "instance", "delete")
    } == {config.regions()["eu-north1"].profile}


def test_a_failed_delete_is_not_fatal_and_is_retried(fake, monkeypatch):
    project = REGIONS["eu-north1"]["project_id"]
    fake.instances[project] = [_old(owned_vm(id="computeinstance-stopped", state="STOPPED"))]
    real = fake.__call__
    failures = [client.NebiusApiError(code="FailedPrecondition"), TimeoutError()]

    def flaky(*args, **kwargs):
        if args[:3] == ("compute", "instance", "delete") and failures:
            fake.calls.append(args)
            raise failures.pop(0)
        return real(*args, **kwargs)

    monkeypatch.setattr(api, "call", flaky)
    # a refused and a timed-out request: still counted, nothing raised, not remembered as sent
    assert capacity.preemptible_in_use("eu-north1") == 1
    assert capacity.preemptible_in_use("eu-north1") == 1
    assert fake.deleted == []
    assert api._delete_requested == {}
    # the next pass deletes it
    assert capacity.preemptible_in_use("eu-north1") == 0
    assert fake.deleted == ["computeinstance-stopped"]


def test_a_requested_delete_is_not_repeated_within_its_ttl(fake, monkeypatch):
    vm = _old(owned_vm(id="computeinstance-stopped", state="STOPPED"))
    monkeypatch.setattr(
        api, "call", lambda *args, **kwargs: fake.calls.append(args) or {}
    )  # Nebius accepted the delete but still lists the VM as STOPPED
    assert api.delete_stopped([vm]) == ["computeinstance-stopped"]
    assert api.delete_stopped([vm]) == ["computeinstance-stopped"]
    assert [args[:3] for args in fake.calls] == [("compute", "instance", "delete")]
    deleting = _old(owned_vm(id="computeinstance-deleting", state="DELETING"))
    assert api.request_delete(deleting)
    assert len(fake.calls) == 1


@pytest.mark.parametrize(
    ("status", "deleted"),
    [
        ({"state": "STOPPED"}, True),  # preempted
        ({"state": "ERROR"}, True),
        ({"state": "STOPPED", "reconciling": True}, False),  # still being created or stopped
        ({"state": "STARTING"}, False),
        ({"state": "RUNNING"}, False),
    ],
)
def test_the_poll_deletes_a_preempted_vm_the_moment_it_sees_it(fake, status, deleted):
    project = REGIONS["eu-north1"]["project_id"]
    fake.instances[project] = [owned_vm(status=status)]
    found = api.get_instance("computeinstance-test", delete_if_stopped=True)
    assert found["status"] in {"stopped", "error", "stopping", "starting", "running"}
    assert fake.deleted == (["computeinstance-test"] if deleted else [])
    # without the flag (cleanup's own reads) nothing is deleted
    fake.instances[project] = [owned_vm(id="computeinstance-other", status=status)]
    api.get_instance("computeinstance-other")
    assert "computeinstance-other" not in fake.deleted


def test_never_deletes_a_vm_flash_does_not_own():
    foreign = _old(owned_vm(labels={"owner": "someone"}, state="STOPPED"))
    on_demand = _old(owned_vm(spec={}, state="STOPPED"))
    assert not api.stopped_preemptible(foreign)
    assert not api.request_delete(foreign)
    assert not api.stopped_preemptible(on_demand)
    assert api.delete_stopped([foreign, on_demand]) == []


# --- queue selection -------------------------------------------------------------------------


def _queue(monkeypatch, offers, open_regions):
    from flash.runner.lifecycle import status

    states = []
    monkeypatch.setattr(queue, "affordable_offers", lambda **kw: offers)
    monkeypatch.setattr(queue, "slot_available", lambda region, **kw: region in open_regions)
    monkeypatch.setattr(
        status, "get_status", lambda run: SimpleNamespace(state="queued", error=None)
    )
    monkeypatch.setattr(status, "_update", lambda run, state: states.append(state))
    return states


def test_cheapest_class_wins_then_cheapest_region(monkeypatch):
    offers = [
        Offer("H200", 1, 1.20, "eu-north1"),  # cheaper live price, but a pricier class
        Offer("H100", 1, 1.10, "us-central1"),
        Offer("H100", 1, 0.99, "eu-north1"),
    ]
    _queue(monkeypatch, offers, {"eu-north1", "us-central1"})
    chosen = queue.wait_for_price(("H100", "H200"), "run", deadline_at=time.time() + 100)
    assert chosen == Offer("H100", 1, 0.99, "eu-north1")


def test_a_spot_queue_wait_does_not_hold_a_training_slot(monkeypatch):
    # A run waiting in the Spot queue does no supervision work; it parks its training-lane slot so
    # runs admitted beyond the lane's active bound still reach the queue.
    import threading

    from flash._internal.background import Limits, Supervisor

    owner = Supervisor({"training": Limits(1, 2)})
    in_queue = threading.Event()
    other_started = threading.Event()
    offers = [Offer("H100", 1, 0.99, "eu-north1")]
    _queue(monkeypatch, offers, {"eu-north1"})

    def affordable(**_kw):
        in_queue.set()
        assert other_started.wait(5), "the queued run kept its training slot"
        return offers

    monkeypatch.setattr(queue, "affordable_offers", affordable)
    chosen = []

    def queued_run():
        chosen.append(queue.wait_for_price("H100", "run", deadline_at=time.time() + 100))

    try:
        assert owner.submit("queued", "training", queued_run)
        assert in_queue.wait(1)
        assert owner.submit("other", "training", other_started.set)
        assert other_started.wait(5)
    finally:
        assert owner.close(5)
    assert chosen == [offers[0]]


def test_a_full_region_is_skipped_for_one_with_a_free_slot(monkeypatch):
    offers = [Offer("H100", 1, 0.99, "eu-north1"), Offer("H200", 1, 1.50, "us-central1")]
    _queue(monkeypatch, offers, {"us-central1"})
    chosen = queue.wait_for_price(("H100", "H200"), "run", deadline_at=time.time() + 100)
    assert chosen.region == "us-central1"
    assert chosen.gpu == "H200"


def test_every_affordable_region_full_reports_quota(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(time, "time", lambda: now[0])
    monkeypatch.setattr(time, "sleep", lambda seconds: now.__setitem__(0, now[0] + seconds))
    _queue(monkeypatch, [Offer("H100", 1, 0.99, "eu-north1")], set())
    log = io.StringIO()
    with pytest.raises(TimeoutError):
        queue.wait_for_price("H100", "run", deadline_at=150, log=log)
    assert "GPU quota full" in log.getvalue()
    assert "preemptible VM slots in use" in log.getvalue()


def test_count_must_match_the_plan(monkeypatch):
    offers = [Offer("H100", 1, 0.99, "eu-north1"), Offer("H100", 8, 0.99, "eu-north1")]
    _queue(monkeypatch, offers, {"eu-north1"})
    chosen = queue.wait_for_price("H100", "run", gpu_count=8, deadline_at=time.time() + 100)
    assert chosen.count == 8


# --- create, reconcile and refusal -----------------------------------------------------------


@pytest.mark.parametrize(
    ("region", "gpu", "count", "preset"),
    [
        ("eu-north1", "H100", 1, "1gpu-16vcpu-200gb"),
        ("us-central1", "B200", 1, "1gpu-20vcpu-224gb"),
    ],
)
def test_create_uses_the_offer_regions_project_and_a_capped_policy(
    monkeypatch, fake, region, gpu, count, preset
):
    from flash.providers.nebius.pricing import SPOT_GPUS

    instance_id = launch(monkeypatch, gpu=gpu, count=count, region=region)
    assert instance_id == "computeinstance-new1"
    body = fake.created[0]
    settings = REGIONS[region]
    assert body["metadata"]["parent_id"] == settings["project_id"]
    assert body["metadata"]["labels"] == labels()
    spec = body["spec"]
    assert spec["resources"] == {"platform": SPOT_GPUS[gpu].platform, "preset": preset}
    assert spec["boot_disk"]["managed_disk"]["spec"]["source_image_id"] == settings["image_id"]
    assert spec["boot_disk"]["managed_disk"]["spec"]["size_gibibytes"] == 558  # 500 -> 6 x 93
    assert spec["network_interfaces"][0]["subnet_id"] == settings["subnet_id"]
    assert spec["preemptible"] == {"on_preemption": "STOP"}
    policy = fake.policies[settings["project_id"]][0]
    assert spec["spot_pricing_policy"] == {"id": policy["metadata"]["id"]}
    # no price history in tests: the bid falls back to 2x the class rate, rounded up to $0.06
    expected = {"H100": "2.52", "B200": "5.34"}[gpu]
    assert policy["spec"]["pricing"]["max_price_v1"]["max_price"] == expected


def test_each_bid_gets_its_own_policy_and_running_vms_keep_theirs(monkeypatch, fake):
    from flash.providers.nebius import market

    project = REGIONS["eu-north1"]["project_id"]
    launch(monkeypatch, run_id="one")  # fallback bid: 2 x $2.06 = $4.12 -> $4.14
    hour = 3600.0 * int(time.time() // 3600)
    history = {("gpu-h200-sxm", "eu-north1"): [(hour, 3.0)]}
    monkeypatch.setattr(market, "history", lambda: history)
    launch(monkeypatch, run_id="two")  # 1.02 x $3.00 = $3.06
    bids = sorted(p["spec"]["pricing"]["max_price_v1"]["max_price"] for p in fake.policies[project])
    assert bids == ["3.06", "4.14"]


def test_pricing_policy_is_reused_and_never_silently_changed(monkeypatch, fake):
    launch(monkeypatch, run_id="one")
    launch(monkeypatch, run_id="two")
    assert len(fake.policies[REGIONS["eu-north1"]["project_id"]]) == 1
    policy = fake.policies[REGIONS["eu-north1"]["project_id"]][0]
    policy["spec"]["pricing"]["max_price_v1"]["max_price"] = "9.99"
    with pytest.raises(CapacityUnavailableError, match="pricing policy"):
        launch(monkeypatch, run_id="three")


def test_an_existing_attempt_vm_is_adopted_without_a_second_create(monkeypatch, fake):
    project = REGIONS["us-central1"]["project_id"]
    fake.instances[project].append(owned_vm(id="computeinstance-old", name="flash-test-a0"))
    assert launch(monkeypatch) == "computeinstance-old"
    assert fake.created == []


def test_a_stopped_vm_under_the_attempt_name_is_deleted_and_requeued(monkeypatch, fake):
    project = REGIONS["eu-north1"]["project_id"]
    fake.instances[project].append(
        owned_vm(id="computeinstance-dead", name="flash-test-a0", state="STOPPED")
    )
    with pytest.raises(CapacityUnavailableError, match="dead"):
        launch(monkeypatch)
    assert fake.deleted == ["computeinstance-dead"]  # never adopted, never a second create
    assert fake.created == []


def test_a_just_created_vm_nebius_still_reports_stopped_is_adopted(monkeypatch, fake):
    """2026-12-03: Nebius lists a new VM as STOPPED (reconciling) before STARTING; an ambiguous
    create that found it there failed the run as unreconciled and deleted the VM."""
    fake.create_error = client.NebiusApiError("timed out")
    fake.late_vm = owned_vm(id="computeinstance-late", name="flash-test-a0", state="STOPPED")
    fake.late_vm["status"]["reconciling"] = True
    assert launch(monkeypatch) == "computeinstance-late"
    assert api.get_instance("computeinstance-late")["status"] == "stopping"
    fake.late_vm["status"]["state"] = "STARTING"
    assert api.get_instance("computeinstance-late")["status"] == "starting"


def test_a_vm_of_another_launch_under_the_attempt_name_is_never_adopted(monkeypatch, fake):
    project = REGIONS["eu-north1"]["project_id"]
    fake.instances[project].append(
        owned_vm(name="flash-test-a0", labels={**labels(), "flash-spec": "other"})
    )
    with pytest.raises(UnreconciledCreateError, match="another launch"):
        launch(monkeypatch)


def test_create_gets_a_longer_cli_budget_than_reads(monkeypatch, fake):
    budgets = {}

    def record(*args, **kwargs):
        budgets[args[:3]] = kwargs.get("timeout_s", 60)
        return fake(*args, **kwargs)

    monkeypatch.setattr(api, "call", record)
    monkeypatch.setattr(client, "call", record)
    launch(monkeypatch)
    assert budgets[("compute", "instance", "create")] == api.CREATE_TIMEOUT_S > 60
    assert budgets[("compute", "instance", "list")] == 60


def test_earlier_attempt_vms_are_deleted_before_a_new_create(monkeypatch, fake):
    project = REGIONS["us-central1"]["project_id"]
    fake.instances[project].append(
        owned_vm(id="computeinstance-late", name="flash-test-a0", labels=labels(attempt=0))
    )
    assert launch(monkeypatch, attempt=1) == "computeinstance-new1"
    assert fake.deleted == ["computeinstance-late"]


def test_quota_refusal_requeues_and_is_recorded(monkeypatch, fake):
    from flash.providers.nebius import queue_board

    recorded = []
    monkeypatch.setattr(queue_board, "record_quota_refusal", recorded.append)
    fake.create_error = client.NebiusApiError(
        code="ResourceExhausted", exhausted=client.EXHAUSTED_QUOTA
    )
    with pytest.raises(CapacityUnavailableError, match="ResourceExhausted") as raised:
        launch(monkeypatch)
    assert raised.value.definitive is not False
    assert recorded == ["H200"]
    from flash.providers.nebius import offer_failures

    # the account will refuse again: the pair is ruled out at once, so the run moves on.
    assert offer_failures.ruled_out("test") == {("eu-north1", "H200")}


def test_stockout_is_never_reported_as_quota(monkeypatch, fake):
    from flash.providers.nebius import queue_board

    quota, stock = [], []
    monkeypatch.setattr(queue_board, "record_quota_refusal", quota.append)
    monkeypatch.setattr(queue_board, "record_stockout", stock.append)
    fake.create_error = client.NebiusApiError(
        code="ResourceExhausted", exhausted=client.EXHAUSTED_STOCK
    )
    with pytest.raises(CapacityUnavailableError) as raised:
        launch(monkeypatch)
    assert "quota" not in raised.value.cause.lower()
    assert "no H200 Spot GPUs in stock in eu-north1" in raised.value.cause
    assert (quota, stock) == ([], ["H200"])
    assert not queue_board.is_quota_refusal(str(raised.value))


@pytest.mark.parametrize(
    ("stderr", "expected"),
    [
        (
            b"rpc error: code = ResourceExhausted desc = Self-serve GPU quota exceeded",
            ("ResourceExhausted", "quota"),
        ),
        (
            b"RESOURCE_EXHAUSTED: Quota compute.instance.preemptible.count exceeded",
            ("ResourceExhausted", "quota"),
        ),
        (
            b"rpc error: code = ResourceExhausted desc = not enough resources in the zone",
            ("ResourceExhausted", "stock"),
        ),
        (b"insufficient capacity for platform gpu-h100-sxm", ("ResourceExhausted", "stock")),
        (
            b"rpc error: code = PermissionDenied desc = quota project not accessible",
            ("PermissionDenied", ""),
        ),
        (b"connection reset", ("", "")),
    ],
)
def test_resource_exhausted_is_split_into_quota_and_stock(stderr, expected):
    assert client._status(stderr) == expected
    assert client._status_code(stderr) == expected[0]


def test_account_refusal_rules_the_pair_out_at_once(monkeypatch, fake):
    from flash.providers.nebius import offer_failures

    fake.create_error = client.NebiusApiError(code="PermissionDenied")
    with pytest.raises(CapacityUnavailableError):
        launch(monkeypatch)
    assert offer_failures.ruled_out("test") == {("eu-north1", "H200")}


def test_a_pair_is_retried_once_then_the_run_moves_on(monkeypatch):
    from flash.providers.nebius import offer_failures

    offers = [Offer("H100", 1, 0.99, "eu-north1"), Offer("H100", 1, 1.10, "us-central1")]
    _queue(monkeypatch, offers, {"eu-north1", "us-central1"})
    offer_failures.record("run", "eu-north1", "H100")
    # one failure: the cheapest pair is retried once, in price order.
    assert queue.wait_for_price("H100", "run", deadline_at=time.time() + 100).region == "eu-north1"
    offer_failures.record("run", "eu-north1", "H100")
    assert (
        queue.wait_for_price("H100", "run", deadline_at=time.time() + 100).region == "us-central1"
    )
    # other runs keep their own counts.
    assert (
        queue.wait_for_price("H100", "other", deadline_at=time.time() + 100).region == "eu-north1"
    )


def test_out_of_pairs_waits_then_gives_up_after_the_no_capacity_timeout(monkeypatch):
    from flash.providers.core.base import SpotCapacityExhaustedError
    from flash.providers.nebius import offer_failures

    offers = [Offer("H100", 1, 0.99, "eu-north1"), Offer("H200", 1, 1.20, "us-central1")]
    _queue(monkeypatch, offers, {"eu-north1", "us-central1"})
    for _ in range(2):
        offer_failures.record("run", "eu-north1", "H100")
        offer_failures.record("run", "us-central1", "H200")
    # inside the window the run keeps waiting for the next round instead of failing.
    with pytest.raises(TimeoutError):
        queue.wait_for_price(("H100", "H200"), "run", deadline_at=time.time() + 0.5)
    since = offer_failures._load(offer_failures._path())["run"]["since"]
    assert since is not None
    # after the timeout without capacity it gives up, naming what it tried.
    monkeypatch.setattr(offer_failures, "NO_CAPACITY_TIMEOUT_S", 0.0)
    with pytest.raises(SpotCapacityExhaustedError, match="No Spot capacity") as raised:
        queue.wait_for_price(("H100", "H200"), "run", deadline_at=time.time() + 100)
    assert "H100 in eu-north1" in str(raised.value)
    assert "H200 in us-central1" in str(raised.value)


def test_cycling_queue_reason_says_when_it_retries_and_gives_up():
    from flash.providers.nebius import offer_failures, queue_board

    reason, detail = queue._queue_reason(
        False,
        False,
        None,
        cycling=offer_failures.OutOfPairs("wait", time.time() - 3600, retry_in_s=240),
    )
    assert reason == queue_board.REASON_CYCLING
    assert "again in 4 min" in detail
    assert "7.0 more hours" in detail


def test_vms_stay_visible_after_their_region_leaves_the_config(monkeypatch, fake):
    """Ownership is the tenant: dropping a region must not hide (and so leak) a live VM."""
    dropped = REGIONS["us-central1"]["project_id"]
    fake.instances[dropped].append(owned_vm(id="computeinstance-orphan"))
    configure(monkeypatch, {"eu-north1": REGIONS["eu-north1"]})
    assert api.get_instance("computeinstance-orphan")["status"] == "running"
    assert [vm["metadata"]["id"] for vm in api.list_instances()] == ["computeinstance-orphan"]
    api.terminate("computeinstance-orphan")
    assert fake.deleted == ["computeinstance-orphan"]


def test_a_failed_tenant_project_listing_fails_closed(monkeypatch, fake):
    def broken(*args, **kwargs):
        if args[:4] == ("iam", "v2", "project", "list"):
            raise client.NebiusApiError("Nebius operation failed or timed out")
        return fake(*args, **kwargs)

    monkeypatch.setattr(api, "call", broken)
    monkeypatch.setattr(client, "call", broken)
    with pytest.raises(client.NebiusApiError):
        api.get_instance("computeinstance-anything")


def test_permission_refusal_names_the_account(monkeypatch, fake):
    from flash.providers.nebius import queue as nebius_queue

    errors = []
    monkeypatch.setattr(nebius_queue, "set_account_error", lambda run, text: errors.append(text))
    fake.create_error = client.NebiusApiError(code="PermissionDenied")
    with pytest.raises(CapacityUnavailableError, match="account"):
        launch(monkeypatch)
    assert errors
    assert "operator must fix the provider account" in errors[0]


@pytest.mark.parametrize("state", ["ERROR", "STOPPED", "DELETING"])
def test_a_refused_create_that_leaves_a_dead_vm_record_requeues(monkeypatch, fake, state):
    """2026-12-03: Nebius refused every eu-north1 create for its public IPv4 quota but kept an
    ERROR record of the VM; Flash failed 37 runs as unreconciled instead of requeuing them."""
    from flash.providers.nebius import offer_failures

    fake.create_error = client.NebiusApiError(code="ResourceExhausted")
    fake.late_vm = owned_vm(id="computeinstance-dead", name="flash-test-a0", state=state)
    with pytest.raises(CapacityUnavailableError, match="ResourceExhausted") as raised:
        launch(monkeypatch)
    assert raised.value.definitive is not False
    assert fake.deleted == ["computeinstance-dead"]
    # counted like any refusal: one retry, then the run moves on.
    fake.late_vm = owned_vm(id="computeinstance-dead2", name="flash-test-a0", state=state)
    with pytest.raises(CapacityUnavailableError):
        launch(monkeypatch)
    assert offer_failures.ruled_out("test") == {("eu-north1", "H200")}


def test_a_refused_create_still_requeues_when_the_dead_record_cannot_be_deleted(monkeypatch, fake):
    fake.create_error = client.NebiusApiError(code="ResourceExhausted")
    fake.late_vm = owned_vm(id="computeinstance-dead", name="flash-test-a0", state="ERROR")

    def refuse_delete(instance_id):
        raise client.NebiusApiError("Nebius deletion is not confirmed")

    monkeypatch.setattr(api, "terminate", refuse_delete)
    with pytest.raises(CapacityUnavailableError, match="ResourceExhausted"):
        launch(monkeypatch)


@pytest.mark.parametrize("state", ["STOPPED", "ERROR", "DELETING"])
def test_a_vm_preempted_during_its_create_is_deleted_and_requeued(monkeypatch, fake, state):
    """2026-12-03: Nebius preempted VMs mid-create ("operation was aborted due to vm preemption")
    and runs failed as unreconciled_create instead of waiting in the queue."""
    from flash.providers.nebius import offer_failures

    fake.create_error = client.NebiusApiError("operation was aborted due to vm preemption")
    fake.late_vm = owned_vm(id="computeinstance-dead", name="flash-test-a0", state=state)
    with pytest.raises(CapacityUnavailableError, match="died during its create") as raised:
        launch(monkeypatch)
    assert raised.value.definitive is not False  # nothing can run on it: a clean requeue
    assert "computeinstance-dead" in fake.deleted
    # counted like a preemption: one retry of the pair, then the run moves on.
    assert offer_failures.record("test", "eu-north1", "H200") == 2


def test_an_ambiguous_create_adopts_a_vm_that_appears_late(monkeypatch, fake):
    fake.create_error = client.NebiusApiError("timed out")
    fake.late_vm = owned_vm(id="computeinstance-late", name="flash-test-a0", state="STARTING")
    assert launch(monkeypatch) == "computeinstance-late"


def test_an_ambiguous_create_with_no_vm_requeues_as_unknown(monkeypatch, fake):
    fake.create_error = client.NebiusApiError("timed out")
    with pytest.raises(CapacityUnavailableError, match="outcome unknown") as raised:
        launch(monkeypatch)
    assert raised.value.definitive is False


def test_an_unconfigured_region_is_refused(monkeypatch, fake):
    with pytest.raises(ValueError, match="not configured"):
        launch(monkeypatch, region="eu-west1")


# --- lifecycle -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("state", "status"),
    [
        ("CREATING", "starting"),
        ("STARTING", "starting"),
        ("RUNNING", "running"),
        ("STOPPING", "stopping"),
        ("STOPPED", "stopped"),
        ("DELETING", "stopped"),
        ("ERROR", "error"),
    ],
)
def test_instance_states_map_to_the_poller(fake, state, status):
    fake.instances[REGIONS["us-central1"]["project_id"]].append(owned_vm(state=state))
    assert api.get_instance("computeinstance-test") == {
        "id": "computeinstance-test",
        "status": status,
    }


def test_unowned_vms_are_invisible(fake):
    fake.instances[REGIONS["eu-north1"]["project_id"]].append(
        owned_vm(labels={"flash-owner": "someone-else"})
    )
    assert api.list_instances() == []
    assert api.get_instance("computeinstance-test") is None


def test_list_instances_filters_by_run_across_regions(fake):
    fake.instances[REGIONS["eu-north1"]["project_id"]].append(
        owned_vm(id="computeinstance-a", labels=labels(run_id="mine"))
    )
    fake.instances[REGIONS["us-central1"]["project_id"]] += [
        owned_vm(id="computeinstance-b", labels=labels(run_id="mine")),
        owned_vm(id="computeinstance-c", labels=labels(run_id="other")),
    ]
    found = [item["metadata"]["id"] for item in api.list_instances(run_id="mine")]
    assert found == ["computeinstance-a", "computeinstance-b"]


def test_terminate_deletes_and_confirms(fake):
    fake.instances[REGIONS["eu-north1"]["project_id"]].append(owned_vm())
    api.terminate("computeinstance-test")
    assert fake.deleted == ["computeinstance-test"]
    api.terminate("computeinstance-test")  # already gone: nothing to delete
    assert fake.deleted == ["computeinstance-test"]


def test_public_ip_is_the_global_ipv4(fake):
    vm = owned_vm()
    vm["status"]["network_interfaces"] = [
        {"public_ip_address": {"address": "10.0.0.5/32"}},
        {"public_ip_address": {"address": "34.1.2.3/32"}},
    ]
    fake.instances[REGIONS["eu-north1"]["project_id"]].append(vm)
    assert api.public_ip("computeinstance-test") == "34.1.2.3"


@pytest.mark.parametrize("bad", ["bid_test", "computeinstance-", "../etc", ""])
def test_handles_accept_only_nebius_instance_ids(bad):
    data = SpotJobHandle(
        instance_id="computeinstance-ok",
        gpu="H100",
        hourly_usd=1.26,
        attempt=0,
        started_ts=time.time(),
        name="flash-test-a0",
        run_id="test",
        hf_repo="org/artifacts",
        phase="sft",
        scope="scope",
    ).to_dict()
    assert SpotJobHandle.from_dict(data).instance_id == "computeinstance-ok"
    with pytest.raises(ValueError, match="instance identity is invalid"):
        SpotJobHandle.from_dict({**data, "instance_id": bad})


def test_startup_script_is_valid_cloud_config_within_the_size_limit(monkeypatch):
    refs = []

    def publish(payload, data, suffix, *, deadline_at):
        refs.append(suffix)
        return {"blob": f"capsules/x.{suffix}", "sha256": "0" * 64}

    monkeypatch.setattr(bootstrap, "_publish", publish)
    user_data = bootstrap.startup_script(
        payload(), b"capsule", "worker", deadline_at=time.time() + 100
    )
    # Nebius refuses user data that is not YAML (a bare "#!/bin/bash" script is InvalidArgument).
    assert user_data.startswith("#cloud-config\n")
    config = json.loads(user_data.removeprefix("#cloud-config\n"))
    (boot,) = config["write_files"]
    assert boot["path"] == bootstrap.BOOT_SCRIPT
    assert boot["permissions"] == "0700"
    assert boot["content"].startswith("#!/bin/bash\n")
    assert config["runcmd"] == [["bash", bootstrap.BOOT_SCRIPT]]
    assert len(user_data.encode()) <= 32_768
    assert refs == ["pyz", "py"]
    assert "/mnt/local" not in bootstrap.WORKER
    assert "foundrypf" not in bootstrap.WORKER


def test_the_price_wait_survives_a_control_plane_restart(monkeypatch):
    """A run already queued for 5 h (per the on-disk queue board) has waited 5 h, not 0."""
    from flash.providers.nebius import queue_board

    offers = [Offer("H100", 1, 1.0, "eu-north1")]
    _queue(monkeypatch, offers, {"eu-north1"})
    entered = time.time() - 5 * 3600
    monkeypatch.setattr(queue_board, "view", lambda run: SimpleNamespace(entered_at=entered))
    waited = []

    def entry_check(offers, gpus, count, cost_of, waited_s, **_kw):
        waited.append(waited_s)
        return offers, None

    monkeypatch.setattr(queue, "_entry_check", entry_check)
    queue.wait_for_price("H100", "run", deadline_at=time.time() + 100)
    assert waited[0] >= 5 * 3600 - 5


def test_a_run_new_to_the_queue_starts_its_wait_now(monkeypatch):
    from flash.providers.nebius import queue_board

    monkeypatch.setattr(queue_board, "view", lambda run: None)
    assert abs(queue._queued_since("run") - time.time()) < 5
    monkeypatch.setattr(
        queue_board, "view", lambda run: SimpleNamespace(entered_at=time.time() + 60)
    )
    assert abs(queue._queued_since("run") - time.time()) < 5  # a clock-skewed future entry: now
