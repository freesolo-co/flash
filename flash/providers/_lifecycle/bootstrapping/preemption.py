"""Spot preemption grace for the worker the bootstrap launches.

Stdlib only -- this ships inside the instance capsule alongside ``bootstrap.py``.

Nebius documents (docs.nebius.com/compute/virtual-machines/preemptible) that Compute "sends a
SIGTERM signal 60 seconds before stopping the VM" and SIGKILLs it if it has not stopped. The
bootstrap is the container's PID 1, so that SIGTERM reaches it through Docker. Instead of tearing
the worker down at once, a Spot bootstrap publishes the shared notice file the SFT ranks poll at
each step boundary, then gives the worker a bounded grace to save and upload an emergency
checkpoint before the usual group teardown and the retriable "interrupted by signal" marker.

Budget, measured from the SIGTERM (the provider kills the VM at 60 s):

* ``SAVE_WINDOW_S`` -- ranks start an emergency save only before this. torchrun gives ranks 30 s
  after its own SIGTERM when the host signals the whole container cgroup, so it stays well inside.
* ``WORKER_GRACE_S`` -- the bootstrap waits this long for the worker (save + upload) to exit.
* ``TEARDOWN_BY_S`` -- group teardown is bounded here, leaving the rest for the attempt marker.

An upload that cannot finish in time is never committed (the artifact manifest commits last), so
the previous durable checkpoint stays the resume point.
"""

from __future__ import annotations

import contextlib
import json
import os
import threading
import time

# Must match ``flash.engine.worker.train.core.child.preemption`` (pinned by a test).
NOTICE_ENV = "FLASH_PREEMPTION_NOTICE_PATH"
NOTICE_PATH = "/tmp/flash_preemption_notice.json"
SAVE_WINDOW_S = 20.0
WORKER_GRACE_S = 45.0
TEARDOWN_BY_S = 52.0


def spot_payload(payload: dict) -> bool:
    """Whether this attempt runs on a Spot VM, per the job spec the bootstrap carries."""
    try:
        spec = json.loads(payload.get("job_spec_json") or "{}")
    except (TypeError, ValueError):
        return False
    gpu = spec.get("gpu") if isinstance(spec, dict) else None
    return isinstance(gpu, dict) and gpu.get("spot") is True


def write_notice(path: str, *, source: str, received_at: float) -> bool:
    """Publish the notice once, whole: ``os.link`` fails if any process already published one."""
    if os.path.exists(path):
        return False
    body = json.dumps(
        {"source": source, "received_at": received_at, "save_by": received_at + SAVE_WINDOW_S}
    )
    temporary = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with open(temporary, "w", encoding="utf-8") as handle:
            handle.write(body)
        os.link(temporary, path)
        return True
    except OSError:
        return False
    finally:
        with contextlib.suppress(OSError):
            os.unlink(temporary)


class PreemptionGrace:
    """One attempt's SIGTERM bookkeeping. Disarmed (non-Spot) attempts keep the old fast teardown."""

    def __init__(self, path: str = NOTICE_PATH) -> None:
        self.path = path
        self.reset()

    def reset(self) -> None:
        self.armed = False
        self.received_at: float | None = None

    def arm(self, payload: dict, env: dict) -> None:
        """Enable the grace for a Spot attempt and hand the notice path to the worker."""
        if not spot_payload(payload):
            return
        # A stale notice would stop the new attempt's trainer at its first step.
        with contextlib.suppress(FileNotFoundError):
            os.remove(self.path)
        env[NOTICE_ENV] = self.path
        self.armed = True

    def on_signal(self) -> bool:
        """Record a shutdown signal; return True only for the first one."""
        if self.received_at is not None:
            return False
        self.received_at = time.time()
        if self.armed:
            write_notice(self.path, source="bootstrap", received_at=self.received_at)
        return True

    def worker_deadline(self) -> float | None:
        """Until when the worker may keep running after the signal, or None for no grace."""
        if not self.armed or self.received_at is None:
            return None
        return self.received_at + WORKER_GRACE_S

    def teardown_deadline(self, default: float) -> float:
        if not self.armed or self.received_at is None:
            return default
        return min(default, self.received_at + TEARDOWN_BY_S)


def wait_for_worker(process, deadline_at: float | None) -> bool:
    """Wait for the worker to exit by itself until ``deadline_at``; True when it did."""
    if deadline_at is None:
        return False
    while True:
        remaining = deadline_at - time.time()
        if remaining <= 0:
            return process.poll() is not None
        try:
            process.wait(timeout=min(remaining, 1.0))
            return True
        except Exception:  # subprocess.TimeoutExpired; a signal during wait is ignored once armed
            continue
