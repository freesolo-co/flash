"""How often each Spot region and GPU class failed a run: one retry, then the run moves on.

Nebius preempts Spot VMs when it needs the hardware back, and a region short on a class keeps
reclaiming it or refusing creates (2026-12-03: eu-north1 H100s were preempted 2.5-5.5 minutes after
each create, so no attempt ever trained). The queue always prefers the same cheapest pair, so without
a limit a run went straight back to it. Each pair now gets one retry: after ``MAX_TRIES`` failures
(a preemption, a VM that never booted, or a create refused for quota or capacity) it is ruled out
for the rest of the run and the queue takes the next pair. When every affordable pair is ruled out
the run fails for lack of Spot capacity.

State lives beside the queue board under ``RUNS_DIR/.spot-queue`` (never a top-level ``*.json``,
which the run scanners would read as a run record), guarded by the board's lock. A failure to read
or write it only loses the count; it never disturbs the queue itself.
"""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
import time
from pathlib import Path

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX dev machines skip cross-process locking
    fcntl = None

# The first try plus one retry.
MAX_TRIES = 2
# Runs end long before this; older entries belong to finished runs.
KEEP_S = 14 * 24 * 3600.0


def _path() -> Path:
    from flash.runner.lifecycle import state

    return Path(state.RUNS_DIR) / ".spot-queue" / "offer_failures.json"


def _valid(entry) -> bool:
    return (
        isinstance(entry, list)
        and len(entry) == 4
        and isinstance(entry[0], str)
        and isinstance(entry[1], str)
        and type(entry[2]) is int
        and isinstance(entry[3], (int, float))
        and not isinstance(entry[3], bool)
    )


def _load(path: Path) -> dict[str, list[list]]:
    """``{run_id: [[region, gpu, failures, last_failed_at], ...]}``."""
    try:
        raw = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    return {
        run_id: [entry for entry in entries if _valid(entry)]
        for run_id, entries in raw.items()
        if isinstance(run_id, str) and isinstance(entries, list)
    }


@contextlib.contextmanager
def _locked():
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.parent / ".lock", "a") as lock:
        if fcntl is not None:
            fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            data = _load(path)
            yield data
            now = time.time()
            data = {
                run_id: kept
                for run_id, entries in data.items()
                if (kept := [entry for entry in entries if now - entry[3] <= KEEP_S])
            }
            fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".offer_failures.")
            try:
                with os.fdopen(fd, "w") as stream:
                    json.dump(data, stream)
                os.replace(temporary, path)
            except BaseException:
                Path(temporary).unlink(missing_ok=True)
                raise
        finally:
            if fcntl is not None:
                fcntl.flock(lock, fcntl.LOCK_UN)


def record(run_id: str, region: str, gpu: str) -> int:
    """Count one failure of ``region`` x ``gpu`` for ``run_id``; return its failures so far."""
    with contextlib.suppress(Exception), _locked() as data:
        entries = data.setdefault(run_id, [])
        for entry in entries:
            if entry[0] == region and entry[1] == gpu:
                entry[2] += 1
                entry[3] = time.time()
                return entry[2]
        entries.append([region, gpu, 1, time.time()])
        return 1
    return 0


def ruled_out(run_id: str) -> frozenset[tuple[str, str]]:
    """The ``(region, gpu)`` pairs that failed ``run_id`` ``MAX_TRIES`` times."""
    with contextlib.suppress(Exception):
        return frozenset(
            (entry[0], entry[1])
            for entry in _load(_path()).get(run_id, [])
            if entry[2] >= MAX_TRIES
        )
    return frozenset()


def log_line(region: str, gpu: str, failures: int, what: str) -> str:
    """The run-log line for one counted failure."""
    if failures >= MAX_TRIES:
        return f"Spot: {gpu} in {region} {what} again; this run moves on to the next GPU or region"
    return f"Spot: {gpu} in {region} {what}; retrying it once"
