"""Several Nebius accounts: each its own CLI profile, tenant, projects and per-region quotas."""

import json
import time

import pytest

from flash.providers.nebius import api, bootstrap, capacity, client, config, prices
from flash.providers.nebius.client import NebiusApiError
from flash.providers.nebius.prices import Offer
from tests.test_nebius_api import FakeNebius, _price_page, _serve_prices, owned_vm, payload


def _region(prefix):
    return {
        "project_id": f"project-{prefix}",
        "subnet_id": f"vpcsubnet-{prefix}",
        "image_id": f"computeimage-{prefix}",
    }


ACCOUNTS = {
    "main": {
        "profile": "flash-spot-main",
        "tenant_id": "tenant-main",
        "regions": {"eu-north1": {**_region("main-eunorth"), "preemptible_vm_limit": 1}},
    },
    "second": {
        "profile": "flash-spot-2",
        "tenant_id": "tenant-second",
        "regions": {
            "eu-north1": {**_region("second-eunorth"), "preemptible_vm_limit": 1},
            "uk-south2": _region("second-uksouth"),
        },
    },
}
PROFILE_OF_PROJECT = {
    "project-main-eunorth": "flash-spot-main",
    "project-second-eunorth": "flash-spot-2",
    "project-second-uksouth": "flash-spot-2",
}


class AccountFake(FakeNebius):
    """Each profile sees only its own tenant; a project used under another profile is refused."""

    def __init__(self):
        super().__init__()
        self.instances = {project: [] for project in PROFILE_OF_PROJECT}
        self.policies = {project: [] for project in PROFILE_OF_PROJECT}

    def __call__(self, *args, profile="", **kwargs):
        if args[:4] == ("iam", "v2", "project", "list"):
            tenant = args[args.index("--parent-id") + 1]
            expected = {"tenant-main": "flash-spot-main", "tenant-second": "flash-spot-2"}[tenant]
            if profile != expected:
                raise NebiusApiError("Nebius operation failed", code="PermissionDenied")
            self.calls.append(args)
            self.profiles.append(profile)
            return {
                "items": [
                    {"metadata": {"id": project}}
                    for project, owner in PROFILE_OF_PROJECT.items()
                    if owner == profile
                ]
            }
        if "--parent-id" in args:
            project = args[args.index("--parent-id") + 1]
            if PROFILE_OF_PROJECT.get(project, profile) != profile:
                raise NebiusApiError("Nebius operation failed", code="PermissionDenied")
        body = kwargs.get("body")
        if body and PROFILE_OF_PROJECT[body["metadata"]["parent_id"]] != profile:
            raise NebiusApiError("Nebius operation failed", code="PermissionDenied")
        return super().__call__(*args, profile=profile, **kwargs)


@pytest.fixture(autouse=True)
def accounts_env(monkeypatch):
    monkeypatch.delenv("FLASH_NEBIUS_TENANT_ID", raising=False)
    monkeypatch.delenv("FLASH_NEBIUS_REGIONS", raising=False)
    monkeypatch.setenv("FLASH_NEBIUS_ACCOUNTS", json.dumps(ACCOUNTS))
    monkeypatch.setattr(config.shutil, "which", lambda name: "/usr/local/bin/nebius")
    monkeypatch.setattr(api, "CREATE_RECHECK_SECONDS", 0)
    monkeypatch.setattr(api, "_tenant_projects", {})


@pytest.fixture
def fake(monkeypatch):
    nebius = AccountFake()
    monkeypatch.setattr(client, "call", nebius)
    monkeypatch.setattr(api, "call", nebius)
    return nebius


def test_each_account_region_is_its_own_site():
    sites = config.regions()
    assert list(sites) == ["main/eu-north1", "second/eu-north1", "second/uk-south2"]
    site = sites["second/eu-north1"]
    assert (site.nebius_region, site.account, site.profile, site.tenant_id) == (
        "eu-north1",
        "second",
        "flash-spot-2",
        "tenant-second",
    )
    assert site.project_id == "project-second-eunorth"
    assert config.tenant_id() == "tenant-main"  # the first account owns runs
    assert config.configured()


def test_single_account_configuration_is_unchanged(monkeypatch):
    monkeypatch.delenv("FLASH_NEBIUS_ACCOUNTS")
    monkeypatch.setenv("FLASH_NEBIUS_TENANT_ID", "tenant-solo")
    monkeypatch.setenv("FLASH_NEBIUS_REGIONS", json.dumps({"eu-north1": _region("solo")}))
    site = config.regions()["eu-north1"]
    assert (site.name, site.nebius_region, site.profile, site.account) == (
        "eu-north1",
        "eu-north1",
        "",
        "",
    )
    assert config.scope_fingerprint() == config.scope_fingerprint("tenant-solo")


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"a": {"profile": "p", "tenant_id": "t"}},  # no regions
        {"a": {"tenant_id": "t", "regions": {"eu-north1": _region("x")}}},  # no profile
        {
            "a": {"profile": "p", "tenant_id": "t", "regions": {"eu-north1": _region("x")}},
            "b": {"profile": "q", "tenant_id": "t", "regions": {"eu-north1": _region("y")}},
        },  # same tenant twice
        {"a/b": {"profile": "p", "tenant_id": "t", "regions": {"eu-north1": _region("x")}}},
    ],
)
def test_malformed_accounts_leave_spot_unconfigured(monkeypatch, bad):
    monkeypatch.setenv("FLASH_NEBIUS_ACCOUNTS", json.dumps(bad))
    assert not config.configured()


def test_every_account_owns_its_own_vms():
    for tenant in ("tenant-main", "tenant-second"):
        assert config.owns_scope(config.scope_fingerprint(tenant))
    assert not config.owns_scope(config.scope_fingerprint("tenant-elsewhere"))


def test_one_live_price_offers_every_account_in_that_region(monkeypatch):
    _serve_prices(
        monkeypatch,
        _price_page(
            [
                ("eu-north1", "gpu-h100-sxm", "0.90"),
                ("uk-south2", "gpu-rtx6000-a", "0.79"),
                ("us-central1", "gpu-h200-sxm", "1.00"),  # no account there
            ]
        ),
    )
    offers = {(offer.gpu, offer.region) for offer in prices.affordable_offers()}
    assert offers == {
        ("H100", "main/eu-north1"),
        ("H100", "second/eu-north1"),
        ("RTX Pro 6000", "second/uk-south2"),
    }


def test_slot_counts_are_per_account(fake):
    fake.instances["project-main-eunorth"].append(owned_vm())
    assert not capacity.slot_available("main/eu-north1")  # its one slot is taken
    assert capacity.slot_available("second/eu-north1")  # the other account's quota is separate
    assert fake.profiles == ["flash-spot-main", "flash-spot-2"]


def _launch(monkeypatch, site, gpu="H100"):
    monkeypatch.setattr(bootstrap, "startup_script", lambda *a, **kw: "#!/bin/bash\ntrue\n")
    return api.create(
        name="flash-test-a0",
        offer=Offer(gpu, 1, 1.0, site),
        payload=payload(),
        image_reference="worker",
        gpu=gpu,
        gpu_count=1,
        capsule=b"capsule",
        disk_gb=500,
        deadline_at=time.time() + 100,
    )


def test_create_runs_under_the_sites_account(monkeypatch, fake):
    instance_id = _launch(monkeypatch, "second/uk-south2", gpu="RTX Pro 6000")
    (body,) = fake.created
    assert body["metadata"]["parent_id"] == "project-second-uksouth"
    # the platform follows the Nebius region, not the site key
    assert body["spec"]["resources"]["platform"] == "gpu-rtx6000-a"
    (policy,) = fake.policies["project-second-uksouth"]
    assert policy["spec"]["compute_instance_spec"]["v1"]["platform"] == "gpu-rtx6000-a"
    assert instance_id in {item["metadata"]["id"] for item in api.list_instances()}


def test_listing_and_deleting_use_the_account_that_owns_the_vm(monkeypatch, fake):
    fake.instances["project-main-eunorth"].append(owned_vm(id="computeinstance-main"))
    fake.instances["project-second-uksouth"].append(owned_vm(id="computeinstance-second"))
    listed = {item["metadata"]["id"]: item[api.PROFILE_KEY] for item in api.list_instances()}
    assert listed == {
        "computeinstance-main": "flash-spot-main",
        "computeinstance-second": "flash-spot-2",
    }
    fake.profiles.clear()
    fake.calls.clear()
    api.terminate("computeinstance-second")
    deletes = [
        profile
        for call, profile in zip(fake.calls, fake.profiles, strict=True)
        if call[:3] == ("compute", "instance", "delete")
    ]
    assert deletes == ["flash-spot-2"]
    assert fake.deleted == ["computeinstance-second"]
    # the listed rows the CLI returned are not mutated
    assert api.PROFILE_KEY not in fake.instances["project-main-eunorth"][0]


def _two_class_offers():
    # both accounts sell H100 and H200 in eu-north1; second also sells H100 in uk-south2 cheaper.
    return [
        Offer("H200", 1, 0.80, "main/eu-north1"),
        Offer("H200", 1, 0.80, "second/eu-north1"),
        Offer("H100", 1, 0.90, "second/eu-north1"),
        Offer("H100", 1, 0.85, "second/uk-south2"),
        Offer("H100", 1, 0.90, "main/eu-north1"),
    ]


def test_failover_order_is_class_by_job_cost_then_account_order():
    from flash.providers.nebius import offer_failures, queue

    seconds = {"H100": 100.0, "H200": 200.0}  # H100 finishes the job for less

    def cost_of(offer):
        return offer.hourly_usd * seconds[offer.gpu] / 3600

    offers = _two_class_offers()
    order = []
    while offers:
        best = queue.best_offer(offers, cost_of)
        order.append((best.gpu, best.region))
        offers = [o for o in offers if o is not best]
        offer_failures.record("run", best.region, best.gpu, rule_out=True)
    # H100 on account 1, then H100 on account 2 (its cheapest region first), then H200 likewise.
    assert order == [
        ("H100", "main/eu-north1"),
        ("H100", "second/uk-south2"),
        ("H100", "second/eu-north1"),
        ("H200", "main/eu-north1"),
        ("H200", "second/eu-north1"),
    ]


def test_quota_refusal_on_the_first_account_moves_to_the_next(monkeypatch):
    from flash.providers.nebius import offer_failures, queue

    offers = [Offer("H100", 1, 0.90, "main/eu-north1"), Offer("H100", 1, 0.90, "second/eu-north1")]
    monkeypatch.setattr(queue, "affordable_offers", lambda **_: list(offers))
    monkeypatch.setattr(queue, "slot_available", lambda *_a, **_k: True)
    monkeypatch.setattr(queue, "_raise_if_cancelled", lambda *_: None)
    monkeypatch.setattr("flash.runner.lifecycle.status._update", lambda *a, **k: None)

    def pick():
        return queue.wait_for_price("H100", "run", deadline_at=time.time() + 100).region

    assert pick() == "main/eu-north1"
    offer_failures.record("run", "main/eu-north1", "H100", rule_out=True)  # quota refused
    assert pick() == "second/eu-north1"
