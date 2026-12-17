"""Spot preemption grace for the bootstrap's worker. Stdlib only: ships in the instance capsule.

Nebius SIGTERMs a preemptible VM 60 s before stopping it. A Spot bootstrap publishes the notice
file the SFT ranks poll at each step boundary, then gives the worker a bounded grace to save and
upload an emergency checkpoint. Budget from the SIGTERM: ranks start a save only within
``SAVE_WINDOW_S`` (inside torchrun's 30 s close timeout), the worker gets ``WORKER_GRACE_S`` to
exit, and group teardown is bounded at ``TEARDOWN_BY_S``.
"""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import threading
import time

NOTICE_ENV = "FLASH_PREEMPTION_NOTICE_PATH"
NOTICE_PATH = "/tmp/flash_preemption_notice.json"
SAVE_WINDOW_S = 20.0
WORKER_GRACE_S = 45.0
TEARDOWN_BY_S = 52.0


def write_notice(path: str, *, source: str, save_window_s: float = SAVE_WINDOW_S) -> bool:
    """Publish the notice once and whole (``os.link`` fails if it exists); True if this call did."""
    if os.path.exists(path):
        return False
    now = time.time()
    temporary = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(
                {"source": source, "received_at": now, "save_by": now + save_window_s}, handle
            )
        os.link(temporary, path)
        return True
    except OSError:
        return False
    finally:
        with contextlib.suppress(OSError):
            os.unlink(temporary)


class PreemptionGrace:
    """One attempt's SIGTERM state. Disarmed (non-Spot) attempts keep the immediate teardown."""

    def __init__(self, path: str = NOTICE_PATH) -> None:
        self.path = path
        self.reset()

    def reset(self) -> None:
        self.armed = False
        self.received_at: float | None = None

    def arm(self, payload: dict, env: dict) -> None:
        try:
            spot = json.loads(payload.get("job_spec_json") or "{}")["gpu"]["spot"] is True
        except (TypeError, ValueError, KeyError):
            spot = False
        if not spot:
            return
        # A stale notice would stop the new attempt's trainer at its first step.
        with contextlib.suppress(FileNotFoundError):
            os.remove(self.path)
        env[NOTICE_ENV] = self.path
        self.armed = True

    def on_signal(self) -> bool:
        """Record a shutdown signal; True only for the first one."""
        if self.received_at is not None:
            return False
        self.received_at = time.time()
        if self.armed:
            write_notice(self.path, source="bootstrap")
        return True

    def _since_signal(self, seconds: float) -> float | None:
        if self.armed and self.received_at is not None:
            return self.received_at + seconds
        return None

    def wait_for_worker(self, process) -> bool:
        """Wait out the grace for the worker to exit by itself; True when it did."""
        deadline = self._since_signal(WORKER_GRACE_S)
        if deadline is None:
            return False
        try:
            process.wait(timeout=max(0.0, deadline - time.time()))
            return True
        except subprocess.TimeoutExpired:
            return False

    def teardown_deadline(self, default: float) -> float:
        return min(default, self._since_signal(TEARDOWN_BY_S) or default)
