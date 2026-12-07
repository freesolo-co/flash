"""Bounded file previews from a validated environment archive; never imports its code."""

from __future__ import annotations

import os
import re
import shutil
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path

from flash.envs.loading.pull import _extract_environment_package_archive
from flash.server.domain.registry import blob_envs
from flash.server.domain.registry.envs import EnvPublishError, resolve_package

MAX_FILES = 50
MAX_PREVIEW_BYTES = 1024 * 1024
MAX_DOWNLOAD_BYTES = 25 * 1024 * 1024


# extracted packages, content-addressed by the archive's sha256 (immutable: a republish
# moves the head to a new digest), so the file browser reads one small head record per
# request instead of downloading and unpacking the whole archive on every click.
CACHE_MAX_ENTRIES = 8
CACHE_MAX_BYTES = 2 * 1024 * 1024 * 1024
_cache_lock = threading.Lock()


def _cache_dir() -> Path:
    configured = os.environ.get("FLASH_ENV_FILES_CACHE_DIR", "").strip()
    root = Path(configured) if configured else Path(tempfile.gettempdir()) / "flash-env-files"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _tree_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _evict(cache: Path, keep: Path) -> None:
    entries = sorted(
        (p for p in cache.iterdir() if p.is_dir() and re.fullmatch(r"[0-9a-f]{64}", p.name)),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    total = 0
    for index, entry in enumerate(entries):
        total += _tree_bytes(entry)
        if entry != keep and (index >= CACHE_MAX_ENTRIES or total > CACHE_MAX_BYTES):
            shutil.rmtree(entry, ignore_errors=True)


def _extracted(sha256: str, load) -> Path:
    cache = _cache_dir()
    final = cache / sha256
    root = final / "package"
    if root.is_dir():
        os.utime(final)
        return root
    with _cache_lock:
        if root.is_dir():
            return root
        data = load()
        staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=cache))
        try:
            try:
                _extract_environment_package_archive(data, staging)
            except (RuntimeError, ValueError) as exc:
                raise EnvPublishError("environment archive is invalid", status=502) from exc
            try:
                os.rename(staging, final)
            except OSError:
                if not root.is_dir():
                    raise
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        _evict(cache, final)
    return root


@contextmanager
def package_root(slug: str, key: dict):
    record = resolve_package(slug=slug, key=key)
    yield _extracted(record.sha256, lambda: blob_envs.download_record(record))


def file_path(root: Path, relative: str) -> Path:
    if (
        not isinstance(relative, str)
        or not relative
        or "\\" in relative
        or any(p in {"", ".", ".."} for p in relative.split("/"))
    ):
        raise EnvPublishError("invalid environment file path")
    path = root / relative
    if not path.is_file():
        raise EnvPublishError("environment file not found", status=404)
    return path


def tree(slug: str, key: dict):
    with package_root(slug, key) as root:
        files = sorted(p for p in root.rglob("*") if p.is_file())
        selected = [
            {"path": p.relative_to(root).as_posix(), "size": p.stat().st_size}
            for p in files[:MAX_FILES]
        ]
    readmes = sorted(
        (
            f["path"]
            for f in selected
            if re.fullmatch(
                r"readme(?:\.(?:md|markdown|mdx|txt|rst))?", f["path"].split("/")[-1], re.I
            )
        ),
        key=lambda p: (p.count("/"), p),
    )
    return {
        "dir": slug,
        "files": selected,
        "fileCount": len(files),
        "truncatedListing": len(files) > MAX_FILES,
        "readmePath": next(iter(readmes), None),
    }


def contents(slug: str, key: dict, paths: object):
    if (
        not isinstance(paths, list)
        or len(paths) > MAX_FILES
        or not all(isinstance(p, str) for p in paths)
    ):
        raise EnvPublishError("paths must be a list of at most 50 file paths")
    result = []
    with package_root(slug, key) as root:
        for relative in paths:
            path = file_path(root, relative)
            size = path.stat().st_size
            data = path.read_bytes() if size <= MAX_PREVIEW_BYTES else b""
            binary = b"\0" in data[:8000]
            result.append(
                {
                    "path": relative,
                    "size": size,
                    "content": None
                    if binary or size > MAX_PREVIEW_BYTES
                    else data.decode("utf-8", "replace"),
                    "binary": binary,
                    "truncated": size > MAX_PREVIEW_BYTES,
                }
            )
    return result


def raw(slug: str, key: dict, relative: str):
    with package_root(slug, key) as root:
        path = file_path(root, relative)
        if path.stat().st_size > MAX_DOWNLOAD_BYTES:
            raise EnvPublishError("environment file is too large to download", status=413)
        return path.read_bytes()
