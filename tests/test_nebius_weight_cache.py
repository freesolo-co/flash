"""Nebius Spot base-model weight cache: config, VM attach, host fill/publish and fallbacks.

No paid resources: the Nebius CLI, the Hub and ``mount`` are faked; the shared filesystem is a tmp dir.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import threading
import time
from types import SimpleNamespace

import pytest

from flash.core.catalog import MODELS
from flash.core.spec import GpuSpec, JobSpec
from flash.providers.core.base import Candidate, CapacityUnavailableError
from flash.providers.nebius import api, bootstrap, config, weight_cache
from flash.providers.nebius import weight_cache_host as host
from flash.providers.nebius.client import NebiusApiError
from flash.providers.nebius.prices import Offer
from flash.runner.accounting.weight_cache import WEIGHT_CACHE_VOLUME_NAME
from tests.test_nebius_api import REGIONS, FakeNebius, configure
from tests.test_nebius_api import payload as api_payload

FILESYSTEM = "computefilesystem-eunorth"
MODEL = "Qwen/Qwen3.5-9B"
COMMIT = "a" * 40
FILES = {
    "config.json": b'{"model_type": "qwen"}',
    "model-00001-of-00002.safetensors": b"x" * 3000,
    "model-00002-of-00002.safetensors": b"y" * 2000,
    "model.safetensors.index.json": json.dumps(
        {
            "weight_map": {
                "a": "model-00001-of-00002.safetensors",
                "b": "model-00002-of-00002.safetensors",
            }
        }
    ).encode(),
    "original/consolidated.pth": b"ignored",
}
LFS = {"model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"}


def git_sha1(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


class FakeHub:
    """The Hub's revision API and file downloads, counting every call."""

    def __init__(self, files=None, commit=COMMIT, delay=0.0, corrupt=()):
        self.files = dict(FILES if files is None else files)
        self.commit = commit
        self.delay = delay
        self.corrupt = set(corrupt)
        self.revisions = []
        self.opened = []
        self.lock = threading.Lock()

    def revision(self, model, revision):
        with self.lock:
            self.revisions.append((model, revision))
        siblings = []
        for path, data in self.files.items():
            if path in LFS:
                blob = hashlib.sha256(data).hexdigest()
                siblings.append((path, blob, len(data), blob, None))
            else:
                siblings.append((path, git_sha1(data), len(data), None, git_sha1(data)))
        return self.commit, siblings

    def open(self, model, commit, path):
        with self.lock:
            self.opened.append(path)
        time.sleep(self.delay)
        data = self.files[path]
        return io.BytesIO(b"!" + data[1:] if path in self.corrupt else data)


@pytest.fixture
def nebius(monkeypatch):
    regions = json.loads(json.dumps(REGIONS))
    regions["eu-north1"]["weight_cache_filesystem_id"] = FILESYSTEM
    configure(monkeypatch, regions)
    monkeypatch.setattr(api, "CREATE_RECHECK_SECONDS", 0)
    monkeypatch.setattr(api, "_filesystem_refused", {})
    fake = FakeNebius()
    monkeypatch.setattr(api, "call", fake)
    from flash.providers.nebius import client

    monkeypatch.setattr(client, "call", fake)
    return fake


@pytest.fixture
def quick(monkeypatch):
    monkeypatch.setattr(host, "POLL_S", 0.01)


# --- configuration ------------------------------------------------------------------------------


def test_filesystem_is_optional_per_site(nebius):
    sites = config.regions()
    assert sites["eu-north1"].weight_cache_filesystem_id == FILESYSTEM
    assert sites["us-central1"].weight_cache_filesystem_id == ""
    assert config.weight_cache_sites() == {"eu-north1": FILESYSTEM}
    assert weight_cache.configured()


def test_unconfigured_cache_leaves_spot_configured(monkeypatch):
    configure(monkeypatch)
    assert config.configured()
    assert config.weight_cache_sites() == {}
    assert not weight_cache.configured()


@pytest.mark.parametrize("bad", ["", "vol-1", 7, "computefilesystem-a b"])
def test_malformed_filesystem_id_is_a_config_error(monkeypatch, bad):
    regions = json.loads(json.dumps(REGIONS))
    regions["eu-north1"]["weight_cache_filesystem_id"] = bad
    configure(monkeypatch, regions)
    with pytest.raises(ValueError, match="weight_cache_filesystem_id"):
        config.regions()


# --- which attempts stage weights ---------------------------------------------------------------


def spec(model=MODEL, revision="", volume=WEIGHT_CACHE_VOLUME_NAME):
    return JobSpec(
        run_id="wc-run",
        model=model,
        model_revision=revision,
        algorithm="sft",
        gpu=GpuSpec(type="H200", network_volume=volume, network_volume_gb=250),
    )


def test_plan_needs_the_managed_cache_and_a_catalog_model():
    with_cache = {"env": {"FLASH_WEIGHT_CACHE_DIR": "/weight-cache/hf-cache/hub"}}
    assert weight_cache.plan(spec(revision=COMMIT), with_cache) == {
        "model": MODEL,
        "revision": COMMIT,
    }
    assert weight_cache.plan(spec(), {"env": {}}) is None  # disabled or dropped for a retry
    assert "org/private-model" not in MODELS
    assert weight_cache.plan(spec(model="org/private-model"), with_cache) is None


def test_cacheless_retry_spec_attaches_nothing(monkeypatch):
    from flash.providers._lifecycle.net.worker import build_worker_env
    from flash.runner.supervise.retry_decision import _drop_weight_cache

    monkeypatch.delenv("FLASH_WEIGHT_CACHE_DISABLED", raising=False)
    cached = spec()
    assert "FLASH_WEIGHT_CACHE_DIR" in build_worker_env(cached)
    dropped = _drop_weight_cache(cached)
    env = build_worker_env(dropped)
    assert "FLASH_WEIGHT_CACHE_DIR" not in env
    assert weight_cache.plan(dropped, {"env": env}) is None


def test_retry_decision_never_drops_the_soft_nebius_cache(nebius):
    from flash.providers.nebius.provider import PROVIDER
    from flash.runner.supervise.retry_decision import (
        FailureObservation,
        RetryState,
        _managed_cache_mounted,
        transition_failure,
    )

    assert weight_cache.configured()
    # the flag arms "drop the cache and retry cacheless", which a placement-neutral cache with
    # in-VM fallback must not do: a transient poll error would cost every later attempt the cache.
    assert PROVIDER.supports_weight_cache is False
    chosen = Candidate("spot", "H200", 3.0, 141, 1)
    assert not _managed_cache_mounted(spec(), chosen)
    state = RetryState.initial_for_spec(
        JobSpec.from_dict({**spec().to_internal_dict(), "gpu": {"type": "H200", "max_retries": 2}})
    )
    state, plan = transition_failure(
        state,
        FailureObservation(
            "poll_error",
            chosen=chosen,
            candidates=(chosen, Candidate("spot", "B200", 4.0, 180, 1)),
            managed_cache_mounted=_managed_cache_mounted(spec(), chosen),
        ),
        attempt=0,
    )
    assert plan.retry
    assert not state.drop_weight_cache
    # a preemption keeps the cache too
    state, plan = transition_failure(state, FailureObservation("job_preempted", chosen), attempt=1)
    assert plan.retry
    assert not state.drop_weight_cache


# --- the VM create ------------------------------------------------------------------------------


def create(monkeypatch, *, region="eu-north1", plan=None, attempt=0):
    scripts = []

    def script(*args, weight_cache=None, **kwargs):
        scripts.append(weight_cache)
        return "#cloud-config\n{}"

    monkeypatch.setattr(bootstrap, "startup_script", script)
    instance = api.create(
        name=f"flash-test-a{attempt}",
        offer=Offer("H200", 1, 1.5, region),
        payload=api_payload("test", attempt),
        image_reference="worker",
        gpu="H200",
        gpu_count=1,
        capsule=b"capsule",
        disk_gb=500,
        deadline_at=time.time() + 100,
        weight_cache=plan,
    )
    return instance, scripts


PLAN = {"model": MODEL, "revision": ""}


def test_a_site_with_a_filesystem_attaches_it_and_tells_the_launcher(monkeypatch, nebius):
    create(monkeypatch, plan=PLAN)
    (body,) = nebius.created
    assert body["spec"]["filesystems"] == [
        {
            "attach_mode": "READ_WRITE",
            "mount_tag": host.MOUNT_TAG,
            "existing_filesystem": {"id": FILESYSTEM},
        }
    ]
    assert api.WEIGHT_CACHE_MOUNT_TAG == host.MOUNT_TAG


@pytest.mark.parametrize(("region", "plan"), [("us-central1", PLAN), ("eu-north1", None)])
def test_no_filesystem_or_no_plan_creates_the_vm_as_before(monkeypatch, nebius, region, plan):
    _, scripts = create(monkeypatch, region=region, plan=plan)
    assert "filesystems" not in nebius.created[0]["spec"]
    assert scripts == [None]


def test_launcher_gets_model_revision_and_tag(monkeypatch, nebius):
    _, scripts = create(monkeypatch, plan=PLAN)
    assert scripts == [{**PLAN, "mount_tag": host.MOUNT_TAG}]


def test_a_refused_filesystem_falls_back_to_a_cacheless_vm(monkeypatch, nebius):
    real = nebius.__call__

    def refuse_filesystem(*args, body=None, **kwargs):
        if args[:3] == ("compute", "instance", "create") and "filesystems" in body["spec"]:
            nebius.created.append(body)
            raise NebiusApiError("refused", code="NotFound")
        return real(*args, body=body, **kwargs)

    monkeypatch.setattr(api, "call", refuse_filesystem)
    instance, _ = create(monkeypatch, plan=PLAN)
    assert instance.startswith("computeinstance-")
    first, second = nebius.created
    assert "filesystems" in first["spec"]
    assert "filesystems" not in second["spec"]
    assert first["metadata"]["name"] == second["metadata"]["name"]
    # the site is remembered: the next attempt does not try the filesystem again
    create(monkeypatch, plan=PLAN, attempt=1)
    assert "filesystems" not in nebius.created[-1]["spec"]


def test_a_capacity_refusal_is_not_blamed_on_the_filesystem(monkeypatch, nebius):
    nebius.create_error = NebiusApiError("full", code="ResourceExhausted")
    with pytest.raises(CapacityUnavailableError):
        create(monkeypatch, plan=PLAN)
    # a full GPU pool is not the filesystem's fault: one create, no cacheless retry
    assert len(nebius.created) == 1
    assert "filesystems" in nebius.created[0]["spec"]
    assert api._filesystem_refused == {}


# --- host side: mount ---------------------------------------------------------------------------


def test_mount_success_and_failure(monkeypatch, tmp_path):
    calls = []
    mounted = set()

    def run(argv, **kwargs):
        calls.append(argv)
        mounted.add(argv[-1])
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(host.os.path, "ismount", lambda path: path in mounted)
    root = str(tmp_path / "fs")
    assert host.mount("flash-weights", root, run=run)
    assert calls == [["mount", "-t", "virtiofs", "flash-weights", root]]
    assert host.mount("flash-weights", root, run=run)  # already mounted: no second mount
    assert len(calls) == 1

    def fail(argv, **kwargs):
        return SimpleNamespace(returncode=32)

    assert not host.mount("flash-weights", str(tmp_path / "other"), run=fail)

    def hang(argv, **kwargs):
        raise host.subprocess.TimeoutExpired(argv, 60)

    assert not host.mount("flash-weights", str(tmp_path / "hung"), run=hang)


# --- host side: fill, hit, publish --------------------------------------------------------------


def fill(root, hub, revision="", **kwargs):
    return host.Filler(str(root), MODEL, revision, hub=hub, **kwargs).run()


def test_miss_fills_a_cache_huggingface_hub_reads_offline(tmp_path, quick):
    from huggingface_hub import snapshot_download

    hub = FakeHub()
    entry = fill(tmp_path, hub)
    assert entry == host.entry_dir(str(tmp_path), MODEL, COMMIT)
    assert sorted(hub.opened) == sorted(p for p in FILES if not p.startswith("original/"))
    cache = os.path.join(entry, "hf-cache", "hub")
    # the worker's prefetch reads exactly this layout, pinned or by branch, without the network
    for revision in (COMMIT, None):
        snapshot = snapshot_download(
            MODEL, revision=revision, cache_dir=cache, local_files_only=True
        )
        assert snapshot == host.snapshot_dir(entry, MODEL, COMMIT)
    link = os.path.join(snapshot, "config.json")
    assert os.path.islink(link)
    assert not os.path.isabs(os.readlink(link))
    with open(link, "rb") as handle:
        assert handle.read() == FILES["config.json"]
    assert os.listdir(tmp_path / host.LAYOUT / ".staging") == []
    assert os.listdir(tmp_path / host.LAYOUT / ".locks") == []


def test_a_hit_under_another_name_resolves_this_runs_revision_offline(tmp_path, quick):
    """Filled by commit, then requested as `main` and as a tag: the worker sees the entry
    read-only and resolves a branch or tag only through refs/, so the host writes each one."""
    from huggingface_hub import snapshot_download

    fill(tmp_path, FakeHub(), COMMIT)
    entry = host.entry_dir(str(tmp_path), MODEL, COMMIT)
    refs = os.path.join(entry, "hf-cache", "hub", host.repo_folder(MODEL), "refs")
    assert not os.path.exists(os.path.join(refs, "main"))
    for revision, ref_name in (("", "main"), ("v1.0", "v1.0")):
        assert fill(tmp_path, FakeHub(), revision) == entry
        with open(os.path.join(refs, ref_name)) as handle:
            assert handle.read() == COMMIT
        snapshot = snapshot_download(
            MODEL,
            revision=ref_name,
            cache_dir=os.path.join(entry, "hf-cache", "hub"),
            local_files_only=True,
        )
        assert snapshot == host.snapshot_dir(entry, MODEL, COMMIT)


@pytest.mark.parametrize("revision", ["../../escape", "/abs", "a//b", "a/./b"])
def test_a_revision_that_would_leave_refs_skips_the_cache(tmp_path, quick, revision):
    fill(tmp_path, FakeHub())
    assert fill(tmp_path, FakeHub(), revision) is None
    assert not os.path.exists(tmp_path / "escape")


def test_a_pinned_hit_needs_no_hub_call(tmp_path, quick):
    fill(tmp_path, FakeHub())
    hub = FakeHub()
    assert fill(tmp_path, hub, COMMIT) == host.entry_dir(str(tmp_path), MODEL, COMMIT)
    assert hub.revisions == []
    assert hub.opened == []


def test_an_unpinned_hit_resolves_the_commit_but_downloads_nothing(tmp_path, quick):
    fill(tmp_path, FakeHub())
    hub = FakeHub()
    assert fill(tmp_path, hub) == host.entry_dir(str(tmp_path), MODEL, COMMIT)
    assert hub.revisions == [(MODEL, "")]
    assert hub.opened == []


def test_a_moved_branch_is_a_miss_for_the_new_commit(tmp_path, quick):
    fill(tmp_path, FakeHub())
    hub = FakeHub(commit="b" * 40)
    assert fill(tmp_path, hub) == host.entry_dir(str(tmp_path), MODEL, "b" * 40)
    assert hub.opened


def test_a_corrupt_download_publishes_nothing(tmp_path, quick):
    hub = FakeHub(corrupt={"model-00002-of-00002.safetensors"})
    assert fill(tmp_path, hub) is None
    assert not os.path.exists(host.entry_dir(str(tmp_path), MODEL, COMMIT))
    assert os.listdir(tmp_path / host.LAYOUT / ".staging") == []
    assert os.listdir(tmp_path / host.LAYOUT / ".locks") == []


def test_a_snapshot_without_weights_is_never_published(tmp_path, quick):
    hub = FakeHub(files={"config.json": b"{}"})
    assert fill(tmp_path, hub) is None
    assert host.published(str(tmp_path), MODEL, COMMIT) is None


def test_hub_errors_return_none(tmp_path, quick):
    class Down(FakeHub):
        def revision(self, model, revision):
            raise OSError("hub unreachable")

    assert fill(tmp_path, Down()) is None


def test_an_incomplete_entry_is_replaced_not_served(tmp_path, quick):
    entry = host.entry_dir(str(tmp_path), MODEL, COMMIT)
    os.makedirs(host.snapshot_dir(entry, MODEL, COMMIT))  # no weights
    assert fill(tmp_path, FakeHub()) == entry
    assert host.published(str(tmp_path), MODEL, COMMIT) == entry


# --- host side: concurrent fillers --------------------------------------------------------------


def test_concurrent_fillers_download_once_and_all_hit(tmp_path, quick):
    hub = FakeHub(delay=0.05)
    results = []
    threads = [
        threading.Thread(target=lambda: results.append(fill(tmp_path, hub))) for _ in range(4)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    entry = host.entry_dir(str(tmp_path), MODEL, COMMIT)
    assert results == [entry] * 4
    # the lease let one VM download; the others waited for its publish
    assert len(hub.opened) == len([p for p in FILES if not p.startswith("original/")])
    assert os.listdir(tmp_path / host.LAYOUT / ".staging") == []


def test_racing_fillers_without_the_lease_still_publish_one_complete_entry(
    monkeypatch, tmp_path, quick
):
    # the lease is only an optimization: two VMs that both fill (e.g. both broke a stale lease)
    # each publish by rename, the loser discards its staging, and both use the winner's entry.
    monkeypatch.setattr(host._Lease, "acquire", lambda self: True)
    monkeypatch.setattr(host._Lease, "release", lambda self: None)
    barrier = threading.Barrier(2)
    renames = []
    real_rename = os.rename

    def rename(src, dst):
        if ".staging" in str(src):
            barrier.wait(5)  # both finished downloading before either publishes
        renames.append(dst)
        return real_rename(src, dst)

    monkeypatch.setattr(host.os, "rename", rename)
    hub = FakeHub()
    results = []
    threads = [
        threading.Thread(target=lambda: results.append(fill(tmp_path, hub))) for _ in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    entry = host.entry_dir(str(tmp_path), MODEL, COMMIT)
    assert results == [entry, entry]
    assert len(renames) == 2  # both tried to publish
    assert host.published(str(tmp_path), MODEL, COMMIT) == entry
    assert os.listdir(tmp_path / host.LAYOUT / ".staging") == []


def test_a_stale_lease_from_a_preempted_filler_is_taken_over(tmp_path, quick):
    locks = tmp_path / host.LAYOUT / ".locks"
    locks.mkdir(parents=True)
    lease = locks / f"{host.repo_folder(MODEL)}@{COMMIT}.lock"
    lease.write_text("someone else")
    old = time.time() - host.LEASE_STALE_S - 10
    os.utime(lease, (old, old))
    assert fill(tmp_path, FakeHub()) == host.entry_dir(str(tmp_path), MODEL, COMMIT)
    assert not lease.exists()


def test_a_fresh_lease_is_waited_on_until_stopped(tmp_path, quick):
    locks = tmp_path / host.LAYOUT / ".locks"
    locks.mkdir(parents=True)
    (locks / f"{host.repo_folder(MODEL)}@{COMMIT}.lock").write_text("live filler")
    stop = threading.Event()
    hub = FakeHub()
    threading.Timer(0.2, stop.set).start()
    assert fill(tmp_path, hub, stop=stop) is None
    assert hub.opened == []  # never downloaded beside the live filler


def test_old_staging_dirs_are_swept(tmp_path, quick):
    staging = tmp_path / host.LAYOUT / ".staging"
    old = staging / "models--x--y@c.dead"
    old.mkdir(parents=True)
    then = time.time() - host.STAGING_MAX_AGE_S - 10
    os.utime(old, (then, then))
    fill(tmp_path, FakeHub())
    assert not old.exists()


# --- host side: the launcher's stager -----------------------------------------------------------


def test_stager_mount_failure_runs_uncached(tmp_path, quick):
    hub = FakeHub()
    stager = host.Stager(
        {**PLAN, "mount_tag": host.MOUNT_TAG},
        "",
        root=str(tmp_path),
        run=lambda argv, **kw: SimpleNamespace(returncode=32),
        hub=hub,
    )
    stager.start()
    entry = stager.finish(deadline_at=time.time() + 30)
    assert entry is None
    env = {
        "FLASH_WEIGHT_CACHE_DIR": "/weight-cache/hf-cache/hub",
        "FLASH_WEIGHT_CACHE_COMMIT": COMMIT,
        "OTHER": "1",
    }
    assert stager.apply(env, entry) == []
    assert env == {"OTHER": "1"}  # the worker downloads into its own disk, exactly as before
    assert hub.revisions == []


def test_stager_hit_mounts_the_entry(monkeypatch, tmp_path, quick):
    monkeypatch.setattr(host, "mount", lambda *a, **kw: True)
    stager = host.Stager(
        {**PLAN, "mount_tag": host.MOUNT_TAG}, "", root=str(tmp_path), hub=FakeHub()
    )
    stager.start()
    reports = []
    entry = stager.finish(deadline_at=time.time() + 30, report=reports.append)
    assert entry == host.entry_dir(str(tmp_path), MODEL, COMMIT)
    env = {}
    assert stager.apply(env, entry) == ["-v", f"{entry}:/weight-cache:ro"]
    assert env == {
        "FLASH_WEIGHT_CACHE_DIR": "/weight-cache/hf-cache/hub",
        "FLASH_WEIGHT_CACHE_COMMIT": COMMIT,
    }


def test_stager_without_a_cache_is_a_no_op(tmp_path):
    stager = host.Stager(None, "", root=str(tmp_path))
    stager.start()
    assert stager.finish(deadline_at=time.time() + 30) is None


def test_stager_abandons_a_stalled_fill(monkeypatch, tmp_path, quick):
    monkeypatch.setattr(host, "mount", lambda *a, **kw: True)
    monkeypatch.setattr(host, "STALL_S", 0.2)
    release = threading.Event()

    class Hung(FakeHub):
        def open(self, model, commit, path):
            release.wait(10)
            return super().open(model, commit, path)

    stager = host.Stager({**PLAN, "mount_tag": host.MOUNT_TAG}, "", root=str(tmp_path), hub=Hung())
    stager.start()
    started = time.time()
    assert stager.finish(deadline_at=time.time() + 30) is None
    assert time.time() - started < 5
    assert stager.stop.is_set()  # the background fill stops instead of competing with the worker
    release.set()
    stager._thread.join(10)
    assert host.published(str(tmp_path), MODEL, COMMIT) is None
    assert os.listdir(tmp_path / host.LAYOUT / ".staging") == []


def test_stager_never_raises(monkeypatch, tmp_path, quick):
    def boom(*a, **kw):
        raise RuntimeError("unexpected")

    monkeypatch.setattr(host, "mount", boom)
    stager = host.Stager({**PLAN, "mount_tag": host.MOUNT_TAG}, "", root=str(tmp_path))
    stager.start()
    assert stager.finish(deadline_at=time.time() + 30) is None


# --- bootstrap ----------------------------------------------------------------------------------


def test_launcher_ships_a_flash_free_copy_of_the_host_module(monkeypatch):
    source = bootstrap.weight_cache_source()
    assert "from flash" not in source
    assert "import flash" not in source
    namespace = {"__name__": "flash_weight_cache"}
    exec(compile(source, "weight_cache_host", "exec"), namespace)
    assert namespace["MOUNT_TAG"] == api.WEIGHT_CACHE_MOUNT_TAG
    assert callable(namespace["snapshot_has_weights"])
    assert callable(namespace["Stager"])

    published = []

    def publish(payload, data, suffix, *, deadline_at):
        published.append(data)
        return {"blob": f"capsules/x.{suffix}", "sha256": "0" * 64}

    monkeypatch.setattr(bootstrap, "_publish", publish)
    cache = {**PLAN, "mount_tag": host.MOUNT_TAG}
    user_data = bootstrap.startup_script(
        api_payload(), b"capsule", "worker", deadline_at=time.time() + 100, weight_cache=cache
    )
    assert len(user_data.encode()) <= 32_768
    launcher = published[-1].decode()
    compile(launcher, "launch.py", "exec")
    assert repr(cache) in launcher
    # the worker sees the cache env only when the entry is bind-mounted, and the payload env file
    # is written after the staging decision
    assert "*cache_args" in bootstrap.WORKER
    assert bootstrap.WORKER.index("cache_args=staged_weights") < bootstrap.WORKER.index(
        "payload.env').write_text"
    )
