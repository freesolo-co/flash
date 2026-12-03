"""How often each Spot region and GPU class failed a run: one retry, then the run moves on.

Nebius preempts Spot VMs when it needs the hardware back, and a region short on a class keeps
reclaiming it or refusing creates (2026-12-03: eu-north1 H100s were preempted 2.5-5.5 minutes after
each create, so no attempt ever trained). The queue always prefers the same cheapest pair, so without
a limit a run went straight back to it. Each pair now gets one retry: after ``MAX_TRIES`` failures
(a preemption or a VM that never booted) the run skips it and takes the next pair. A create refused
for quota or for the account is ruled out at once: with several accounts the run goes straight on
to the same class in the next account, then to the next class.

When every affordable pair has failed twice the run keeps waiting: ``CYCLE_PAUSE_S`` after its last
failure its counts are cleared and it starts a new round from the first pair. Only after
``NO_CAPACITY_TIMEOUT_S`` of running out of pairs does it fail for lack of Spot capacity. A VM that
stays up for ``CAPACITY_PROVEN_S`` had real capacity, so it restarts that clock.

State lives beside the queue board under ``RUNS_DIR/.spot-queue`` (never a top-level ``*.json``,
which the run scanners would read as a run record), guarded by the board's lock. A failure to read
or write it only loses the counts; it never disturbs the queue itself.
"""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX dev machines skip cross-process locking
    fcntl = None

# The first try plus one retry.
MAX_TRIES = 2
# After every affordable pair failed twice, wait this long after the last failure, then start over.
CYCLE_PAUSE_S = 5 * 60.0
# Give up after this long without capacity, counted from when the run first ran out of pairs.
NO_CAPACITY_TIMEOUT_S = 8 * 3600.0
# A VM up this long had real capacity: the no-capacity clock starts over.
CAPACITY_PROVEN_S = 30 * 60.0
# Runs end long before this; older entries belong to finished runs.
KEEP_S = 14 * 24 * 3600.0


def _path() -> Path:
    from flash.runner.lifecycle import state

    return Path(state.RUNS_DIR) / ".spot-queue" / "offer_failures.json"


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _valid_pair(entry) -> bool:
    return (
        isinstance(entry, list)
        and len(entry) == 4
        and isinstance(entry[0], str)
        and isinstance(entry[1], str)
        and type(entry[2]) is int
        and _number(entry[3])
    )


def _run(raw) -> dict:
    """One run's record: ``{"pairs": [[region, gpu, failures, last_failed_at]], "since": ts}``.

    ``since`` is when the run first ran out of affordable pairs (None while it has some left). A
    bare list is the 1.5.4 format, which had pairs only.
    """
    if isinstance(raw, list):
        raw = {"pairs": raw}
    if not isinstance(raw, dict):
        return {"pairs": [], "since": None}
    pairs = raw.get("pairs")
    since = raw.get("since")
    return {
        "pairs": [entry for entry in pairs if _valid_pair(entry)]
        if isinstance(pairs, list)
        else [],
        "since": since if _number(since) else None,
    }


def _load(path: Path) -> dict[str, dict]:
    try:
        raw = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    return {run_id: _run(entry) for run_id, entry in raw.items() if isinstance(run_id, str)}


def _last_activity(run: dict) -> float:
    return max([entry[3] for entry in run["pairs"]] + [run["since"] or 0.0])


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
                run_id: run
                for run_id, run in data.items()
                if (run["pairs"] or run["since"]) and now - _last_activity(run) <= KEEP_S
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


def record(
    run_id: str, region: str, gpu: str, *, vm_uptime_s: float = 0.0, rule_out: bool = False
) -> int:
    """Count one failure of ``region`` x ``gpu`` for ``run_id``; return its failures so far.

    A VM that was up for ``CAPACITY_PROVEN_S`` had real capacity, so the run's no-capacity clock
    starts over. ``rule_out`` skips the retry: a create refused for one account's quota or
    permissions will be refused again, so the run moves straight on to the next account.
    """
    with contextlib.suppress(Exception), _locked() as data:
        run = data.setdefault(run_id, {"pairs": [], "since": None})
        if vm_uptime_s >= CAPACITY_PROVEN_S:
            run["since"] = None
        for entry in run["pairs"]:
            if entry[0] == region and entry[1] == gpu:
                entry[2] = max(entry[2] + 1, MAX_TRIES if rule_out else 0)
                entry[3] = time.time()
                return entry[2]
        count = MAX_TRIES if rule_out else 1
        run["pairs"].append([region, gpu, count, time.time()])
        return count
    return 0


def ruled_out(run_id: str) -> frozenset[tuple[str, str]]:
    """The ``(region, gpu)`` pairs that failed ``run_id`` ``MAX_TRIES`` times this round."""
    with contextlib.suppress(Exception):
        run = _load(_path()).get(run_id)
        if run is not None:
            return frozenset(
                (entry[0], entry[1]) for entry in run["pairs"] if entry[2] >= MAX_TRIES
            )
    return frozenset()


@dataclass(frozen=True)
class OutOfPairs:
    """What a run that has ruled out every affordable pair does next."""

    action: str  # "wait" (pause before the next round), "retry" (counts cleared) or "give_up"
    since: float  # when the run first ran out of pairs
    retry_in_s: float = 0.0


def out_of_pairs(run_id: str) -> OutOfPairs:
    """Note that every affordable pair failed ``run_id`` twice, and decide what it does next."""
    now = time.time()
    with _locked() as data:
        run = data.setdefault(run_id, {"pairs": [], "since": None})
        if run["since"] is None:
            run["since"] = now
        since = run["since"]
        if now - since >= NO_CAPACITY_TIMEOUT_S:
            return OutOfPairs("give_up", since)
        last_failure = max((entry[3] for entry in run["pairs"]), default=since)
        wait = last_failure + CYCLE_PAUSE_S - now
        if wait > 0:
            return OutOfPairs("wait", since, wait)
        run["pairs"] = []
        return OutOfPairs("retry", since)


def log_line(region: str, gpu: str, failures: int, what: str) -> str:
    """The run-log line for one counted failure."""
    if failures >= MAX_TRIES:
        return f"Spot: {gpu} in {region} {what} again; this run moves on to the next GPU or region"
    return f"Spot: {gpu} in {region} {what}; retrying it once"
