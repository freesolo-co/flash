"""Host side of the Nebius Spot base-model weight cache: runs on the bare VM, outside the image.

A region's Spot VMs can share one Nebius filesystem (attached with ``MOUNT_TAG``, mounted over
virtiofs). It holds one immutable Hugging Face hub cache per (model, resolved commit)::

    <root>/flash-weights-v1/models--org--name/<commit>/hf-cache/hub/models--org--name/...
    <root>/flash-weights-v1/.staging/models--org--name@<commit>.<nonce>/   private fill dirs
    <root>/flash-weights-v1/.locks/models--org--name@<commit>.lock        fill lease

The launcher stages the weights in a thread while ``docker pull`` runs (the image pull takes minutes
on every attempt anyway), then bind-mounts the published entry at ``/weight-cache`` so the worker's
own prefetch (``FLASH_WEIGHT_CACHE_DIR``) is a cache hit. A preemption retry therefore downloads
nothing, and even a first miss overlaps its download with the pull instead of the billed worker.

Safety rests on the layout, not on the lease: every filler writes only its own staging dir and
publishes it with one atomic directory rename, so a reader sees a complete entry or none, and two
fillers racing on the same model just discard the loser. The lease (an ``O_EXCL`` file kept fresh by
its holder) only stops a second VM from downloading the same model at the same time; a holder that
was preempted stops refreshing it and the next VM takes over.

Every failure (no filesystem, mount error, Hub error, full disk, a stalled fill) returns None, and the
launcher then starts the worker exactly as without a cache: it downloads the weights itself. Stdlib
only: ``bootstrap`` ships this module's source (minus the ``# flash-only`` lines) to the VM.
"""

import concurrent.futures
import contextlib
import fnmatch
import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.parse
import urllib.request
import uuid

from flash.engine.support.model_snapshot import snapshot_has_weights  # flash-only

MOUNT_TAG = "flash-weights"
HOST_ROOT = "/mnt/flash-weights"
CONTAINER_MOUNT = "/weight-cache"
CACHE_ENV = "FLASH_WEIGHT_CACHE_DIR"
# the commit the host staged: the entry is read-only, so the worker's prefetch must resolve exactly
# this commit, not whatever a branch or tag points at by the time the worker starts.
COMMIT_ENV = "FLASH_WEIGHT_CACHE_COMMIT"
LAYOUT = "flash-weights-v1"
HF_ENDPOINT = "https://huggingface.co"
# The worker prefetch's own ignore list (engine/worker/io/prefetch.py), so a hit is a full hit.
IGNORE = ("*.pth", "*.gguf", "original/*", "*.onnx", "*.msgpack", "*.h5")
MOUNT_TIMEOUT_S = 60
LEASE_REFRESH_S = 30
LEASE_STALE_S = 180  # a holder refreshes every 30 s; three minutes of silence means it is gone
STAGING_MAX_AGE_S = 6 * 3600  # older staging dirs belong to preempted fillers
# After the image pull, keep waiting for the fill while staged bytes keep moving, never longer.
STALL_S = 180
POLL_S = 5
DOWNLOAD_THREADS = 8
CHUNK = 8 * 1024 * 1024
_COMMIT = re.compile(r"[0-9a-f]{40}")


def mount(tag=MOUNT_TAG, path=HOST_ROOT, *, run=subprocess.run, timeout=MOUNT_TIMEOUT_S):
    """Mount the attached filesystem; True only if it is mounted and writable."""
    try:
        os.makedirs(path, exist_ok=True)
        if not os.path.ismount(path):
            code = run(
                ["mount", "-t", "virtiofs", tag, path],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout,
                check=False,
            ).returncode
            if code != 0 or not os.path.ismount(path):
                return False
        probe = os.path.join(path, f".probe-{uuid.uuid4().hex}")
        with open(probe, "wb"):
            pass
        os.unlink(probe)
        return True
    except Exception:
        return False


def repo_folder(model):
    return "models--" + model.replace("/", "--")


def entry_dir(root, model, commit):
    """The directory bind-mounted at ``/weight-cache`` for (model, commit)."""
    return os.path.join(root, LAYOUT, repo_folder(model), commit)


def snapshot_dir(entry, model, commit):
    return os.path.join(entry, "hf-cache", "hub", repo_folder(model), "snapshots", commit)


def published(root, model, commit):
    """The entry for (model, commit) if it is published and holds complete weights, else None."""
    entry = entry_dir(root, model, commit)
    snapshot = snapshot_dir(entry, model, commit)
    return entry if os.path.isdir(snapshot) and snapshot_has_weights(snapshot) else None


class _DropAuthOnRedirect(urllib.request.HTTPRedirectHandler):
    """The Hub redirects file downloads to presigned CDN URLs: never forward the token there."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlsplit(newurl).netloc != req.host:
            new.remove_header("Authorization")
        return new


_OPENER = urllib.request.build_opener(_DropAuthOnRedirect)


def _get(url, token, timeout=60):
    headers = {"User-Agent": "flash-weight-cache"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return _OPENER.open(urllib.request.Request(url, headers=headers), timeout=timeout)


class HubClient:
    """The two Hub calls a fill needs: list a revision's files, and fetch one file."""

    def __init__(self, token="", endpoint=HF_ENDPOINT):
        self.token = token
        self.endpoint = endpoint

    def revision(self, model, revision):
        """``(commit, [(path, blob_name, size, sha256 or None, git_sha1 or None)])``."""
        url = (
            f"{self.endpoint}/api/models/{model}/revision/"
            f"{urllib.parse.quote(revision or 'main', safe='')}?blobs=true"
        )
        with _get(url, self.token) as response:
            info = json.loads(response.read(64 * 1024 * 1024))
        commit = info.get("sha")
        if not isinstance(commit, str) or not _COMMIT.fullmatch(commit):
            raise RuntimeError("Hub returned no commit")
        files = []
        for sibling in info.get("siblings") or []:
            path = sibling.get("rfilename")
            if not isinstance(path, str) or not path or path.startswith("/") or ".." in path:
                raise RuntimeError("Hub returned an unsafe file name")
            lfs = sibling.get("lfs") or {}
            sha256 = lfs.get("sha256") or lfs.get("oid")
            git_sha1 = sibling.get("blobId")
            blob = sha256 or git_sha1
            if not isinstance(blob, str) or not re.fullmatch(r"[0-9a-f]{40,64}", blob):
                raise RuntimeError("Hub returned no blob id")
            size = lfs.get("size", sibling.get("size"))
            if not sha256 and type(size) is not int:
                git_sha1 = None  # a git blob id is checkable only with its exact size
            files.append((path, blob, size, sha256, None if sha256 else git_sha1))
        return commit, files

    def open(self, model, commit, path):
        return _get(
            f"{self.endpoint}/{model}/resolve/{commit}/{urllib.parse.quote(path)}",
            self.token,
            timeout=120,
        )


def _wanted(path):
    return not any(fnmatch.fnmatch(path, pattern) for pattern in IGNORE)


def _tree_bytes(paths):
    total = 0
    for top in paths:
        for folder, _dirs, files in os.walk(top):
            for name in files:
                with contextlib.suppress(OSError):
                    total += os.lstat(os.path.join(folder, name)).st_size
    return total


class _Lease:
    """An ``O_EXCL`` lease file refreshed by its holder; stale once the holder stops refreshing."""

    def __init__(self, path):
        self.path = path
        self.token = uuid.uuid4().hex
        self._stop = threading.Event()
        self._thread = None

    def acquire(self):
        for _ in range(2):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            except FileExistsError:
                try:
                    age = time.time() - os.stat(self.path).st_mtime
                except FileNotFoundError:
                    continue
                if age <= LEASE_STALE_S:
                    return False
                # the holder stopped refreshing (preempted mid-fill): break the lease, retry once.
                # two VMs breaking it together can both fill; staging + rename keeps that safe.
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(self.path)
                continue
            with os.fdopen(fd, "w") as handle:
                handle.write(self.token)
            self._thread = threading.Thread(target=self._refresh, daemon=True)
            self._thread.start()
            return True
        return False

    def _refresh(self):
        while not self._stop.wait(LEASE_REFRESH_S):
            with contextlib.suppress(OSError):
                os.utime(self.path)

    def release(self):
        self._stop.set()
        try:
            with open(self.path) as handle:
                mine = handle.read() == self.token
            if mine:
                os.unlink(self.path)
        except OSError:
            pass


class Filler:
    """Resolve, fill (or wait for another VM's fill) and publish one (model, revision) entry."""

    def __init__(self, root, model, revision, *, hub, stop=None):
        self.root = root
        self.model = model
        self.revision = revision or ""
        self.hub = hub
        self.stop = stop or threading.Event()
        self.base = os.path.join(root, LAYOUT)
        self.commit = revision if _COMMIT.fullmatch(self.revision) else None

    def _key(self):
        return f"{repo_folder(self.model)}@{self.commit}"

    def staging_paths(self):
        """Every staging dir filling this key (ours or another VM's): progress for the poller."""
        if self.commit is None:
            return []
        staging = os.path.join(self.base, ".staging")
        try:
            names = os.listdir(staging)
        except OSError:
            return []
        prefix = self._key() + "."
        return [os.path.join(staging, name) for name in names if name.startswith(prefix)]

    def staged_bytes(self):
        return _tree_bytes(self.staging_paths())

    def run(self):
        """The published entry path, or None (never raises)."""
        try:
            return self._run()
        except Exception:
            return None

    def _with_ref(self, entry, commit):
        """``entry`` once it resolves the requested revision offline, else None (no cache).

        The worker sees the entry read-only and resolves a branch or tag through ``refs/``, so an
        entry first filled under another name (or by commit) gets this run's ref written here, by
        the host. A name that would leave ``refs/`` is never written.
        """
        name = self.revision or "main"
        if not entry or name == commit:
            return entry
        if name.startswith("/") or any(part in ("", ".", "..") for part in name.split("/")):
            return None
        refs = os.path.join(entry, "hf-cache", "hub", repo_folder(self.model), "refs")
        ref = os.path.join(refs, name)
        try:
            with open(ref) as handle:
                if handle.read().strip() == commit:
                    return entry
        except OSError:
            pass
        try:
            os.makedirs(os.path.dirname(ref), exist_ok=True)
            tmp = f"{ref}.{uuid.uuid4().hex}.tmp"
            with open(tmp, "w") as handle:
                handle.write(commit)
            os.chmod(tmp, 0o644)
            os.replace(tmp, ref)
        except OSError:
            return None
        return entry

    def _run(self):
        if self.commit is not None:
            entry = published(self.root, self.model, self.commit)
            if entry:
                return entry  # a pinned commit's hit needs no Hub call at all
        commit, files = self.hub.revision(self.model, self.revision)
        if self.commit is not None and commit != self.commit:
            raise RuntimeError("Hub resolved a pinned commit to another commit")
        self.commit = commit
        for name in (".staging", ".locks", repo_folder(self.model)):
            os.makedirs(os.path.join(self.base, name), exist_ok=True)
        self._sweep_staging()
        lease = _Lease(os.path.join(self.base, ".locks", self._key() + ".lock"))
        while not self.stop.is_set():
            entry = published(self.root, self.model, commit)
            if entry:
                return self._with_ref(entry, commit)
            if lease.acquire():
                try:
                    return self._with_ref(self._fill(commit, files), commit)
                finally:
                    lease.release()
            # another VM is filling this model: wait for its entry (or its lease to go stale).
            self.stop.wait(POLL_S)
        return None

    def _sweep_staging(self):
        staging = os.path.join(self.base, ".staging")
        with contextlib.suppress(OSError):
            for name in os.listdir(staging):
                path = os.path.join(staging, name)
                with contextlib.suppress(OSError):
                    if time.time() - os.stat(path).st_mtime > STAGING_MAX_AGE_S:
                        shutil.rmtree(path, ignore_errors=True)

    def _fill(self, commit, files):
        entry = entry_dir(self.root, self.model, commit)
        if os.path.lexists(entry) and not published(self.root, self.model, commit):
            # an incomplete entry can only come from outside this protocol (or a corrupted disk):
            # move it aside under the lease rather than serve it, then fill afresh.
            broken = os.path.join(self.base, ".staging", f"{self._key()}.broken-{uuid.uuid4().hex}")
            os.rename(entry, broken)
            shutil.rmtree(broken, ignore_errors=True)
        stage = os.path.join(self.base, ".staging", f"{self._key()}.{uuid.uuid4().hex}")
        try:
            repo = os.path.join(stage, "hf-cache", "hub", repo_folder(self.model))
            blobs = os.path.join(repo, "blobs")
            snapshot = os.path.join(repo, "snapshots", commit)
            os.makedirs(blobs)
            os.makedirs(snapshot)
            wanted = [item for item in files if _wanted(item[0])]
            with concurrent.futures.ThreadPoolExecutor(DOWNLOAD_THREADS) as pool:
                for future in [pool.submit(self._download, commit, item, blobs) for item in wanted]:
                    future.result()
            for path, blob, *_ in wanted:
                link = os.path.join(snapshot, path)
                os.makedirs(os.path.dirname(link), exist_ok=True)
                os.symlink(os.path.relpath(os.path.join(blobs, blob), os.path.dirname(link)), link)
            if not snapshot_has_weights(snapshot):
                raise RuntimeError("filled snapshot has no complete weights")
            for folder, _dirs, names in os.walk(stage):
                os.chmod(folder, 0o755)
                for name in names:
                    path = os.path.join(folder, name)
                    if not os.path.islink(path):
                        os.chmod(path, 0o644)
            # the one atomic publish; it fails if another filler published first: use theirs.
            with contextlib.suppress(OSError):
                os.rename(stage, entry)
            return published(self.root, self.model, commit)
        finally:
            shutil.rmtree(stage, ignore_errors=True)

    def _download(self, commit, item, blobs):
        path, blob, size, sha256, git_sha1 = item
        target = os.path.join(blobs, blob)
        if os.path.exists(target):
            return  # the same blob under two names
        part = f"{target}.{uuid.uuid4().hex}.incomplete"
        for tries in range(3):
            if self.stop.is_set():
                raise RuntimeError("fill abandoned")
            digest = hashlib.sha256() if sha256 else hashlib.sha1()
            if git_sha1:
                digest.update(f"blob {size}\0".encode())
            written = 0
            try:
                with self.hub.open(self.model, commit, path) as response, open(part, "wb") as out:
                    while chunk := response.read(CHUNK):
                        if self.stop.is_set():
                            raise RuntimeError("fill abandoned")
                        out.write(chunk)
                        digest.update(chunk)
                        written += len(chunk)
                expected = sha256 or git_sha1
                if (type(size) is int and written != size) or (
                    expected and digest.hexdigest() != expected
                ):
                    raise RuntimeError("downloaded file does not match the Hub's checksum")
                os.replace(part, target)
                return
            except Exception:
                with contextlib.suppress(OSError):
                    os.unlink(part)
                if tries == 2 or self.stop.is_set():
                    raise
                self.stop.wait(5 * (tries + 1))


class Stager:
    """Stage one model in the background during the image pull; ``finish`` says what to mount."""

    def __init__(self, cache, token, *, root=HOST_ROOT, run=subprocess.run, hub=None):
        self.cache = cache or {}
        self.root = root
        self.run = run
        self.stop = threading.Event()
        self.filler = None
        self.entry = None
        if self.cache.get("model"):
            self.filler = Filler(
                root,
                self.cache["model"],
                self.cache.get("revision", ""),
                hub=hub or HubClient(token),
                stop=self.stop,
            )
        self._done = threading.Event()
        self._thread = None

    def start(self):
        if self.filler is None:
            self._done.set()
            return
        self._thread = threading.Thread(target=self._stage, daemon=True)
        self._thread.start()

    def _stage(self):
        try:
            if mount(self.cache.get("mount_tag", MOUNT_TAG), self.root, run=self.run):
                self.entry = self.filler.run()
        except Exception:
            self.entry = None
        finally:
            self._done.set()

    def staged_bytes(self):
        return self.filler.staged_bytes() if self.filler else 0

    def finish(self, *, deadline_at, report=None):
        """Wait while the fill moves (bounded by STALL_S and the deadline); the entry or None."""
        last, moved_at = -1, time.time()
        while not self._done.wait(POLL_S):
            now = time.time()
            staged = self.staged_bytes()
            if staged != last:
                last, moved_at = staged, now
                if report is not None:
                    report(staged)
            if now - moved_at > STALL_S or now >= deadline_at:
                self.stop.set()  # stop downloading beside the worker; its staging is discarded
                return None
        return self.entry

    def apply(self, env, entry):
        """Docker args for ``entry``; without one, drop the cache env so the worker downloads."""
        commit = getattr(self.filler, "commit", None)
        if not entry or not commit:
            env.pop(CACHE_ENV, None)
            env.pop(COMMIT_ENV, None)
            return []
        env[CACHE_ENV] = f"{CONTAINER_MOUNT}/hf-cache/hub"
        env[COMMIT_ENV] = commit
        # read-only: tenant code runs in the worker container, and every other tenant in the region
        # loads this entry. a hit never writes (huggingface_hub ignores its tree-cache write error).
        return ["-v", f"{entry}:{CONTAINER_MOUNT}:ro"]
