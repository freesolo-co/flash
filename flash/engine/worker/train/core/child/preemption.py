"""Spot preemption notice shared by the worker parent and the trainer ranks.

Nebius documents that Compute "sends a SIGTERM signal 60 seconds before stopping" a preemptible
VM, then SIGKILL. Which processes see that SIGTERM depends on the host: Docker forwards it to the
container's PID 1 (the bootstrap), while a systemd scope stop signals every process in the
container cgroup at once. Either way the notice lands here as one file, so every layer agrees:

* the bootstrap, worker parent, and trainer ranks each turn their own SIGTERM into the file;
* the SFT ranks poll it at each optimizer-step boundary and save one emergency checkpoint;
* the worker parent sees it after the child exits and reports a retriable preemption.

The file is created at most once (first writer wins) with its full content via ``os.link``, so a
reader never observes a partial notice. Stdlib only: the trainer children import it before torch.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import sys
import threading
import time

NOTICE_ENV = "FLASH_PREEMPTION_NOTICE_PATH"
# Exit status of a trainer rank that stopped for a preemption notice (EX_TEMPFAIL).
EMERGENCY_EXIT_CODE = 75
# Start an emergency save only within this many seconds of the notice. The bootstrap stamps its
# own ``save_by``; this default covers a notice first written by a rank or the worker parent.
DEFAULT_SAVE_WINDOW_S = 40.0

_received = threading.Event()


def notice_path() -> str | None:
    """The notice file for this process, or ``None`` when emergency checkpoints are disabled."""
    return os.environ.get(NOTICE_ENV) or None


def write_notice(path: str, *, source: str, save_window_s: float = DEFAULT_SAVE_WINDOW_S) -> bool:
    """Create the notice unless one exists; return whether this call created it."""
    if os.path.exists(path):
        return False
    now = time.time()
    body = json.dumps({"source": source, "received_at": now, "save_by": now + save_window_s})
    temporary = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with open(temporary, "w", encoding="utf-8") as handle:
            handle.write(body)
        os.link(temporary, path)
        return True
    except OSError:
        # FileExistsError included: another process published first, and its notice stands.
        return False
    finally:
        with contextlib.suppress(OSError):
            os.unlink(temporary)


def read_notice(path: str | None) -> dict | None:
    if not path:
        return None
    try:
        with open(path, encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def received(path: str | None = None) -> bool:
    """Whether this process got SIGTERM or any process published the notice file."""
    path = notice_path() if path is None else path
    return _received.is_set() or bool(path and os.path.exists(path))


def save_allowed(path: str | None, *, now: float | None = None) -> bool:
    """Whether there is still time to start an emergency save under the notice's deadline."""
    notice = read_notice(path)
    if notice is None:
        # A local SIGTERM whose file write failed: the signal itself is the clock start.
        return _received.is_set()
    save_by = notice.get("save_by")
    if isinstance(save_by, bool) or not isinstance(save_by, (int, float)):
        return True
    return (time.time() if now is None else now) < float(save_by)


def _handler(path: str, source: str):
    def handle(_signum, _frame) -> None:
        _received.set()
        write_notice(path, source=source)

    return handle


@contextlib.contextmanager
def sigterm_records_notice(path: str | None, *, source: str):
    """Turn SIGTERM into a preemption notice for the duration of the block.

    The process keeps running so it can reach a step boundary or finish an upload; the caller's
    supervisor (bootstrap grace, torchrun close timeout, provider SIGKILL) still bounds it.
    Signal handlers can only be installed from the main thread; elsewhere this is a no-op.
    """
    if not path or threading.current_thread() is not threading.main_thread():
        yield
        return
    previous = signal.signal(signal.SIGTERM, _handler(path, source))
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def ignore_sigterm_in_data_worker(_worker_id: int) -> None:
    """DataLoader ``worker_init_fn``: survive a cgroup-wide SIGTERM.

    A data worker killed by SIGTERM makes torch's SIGCHLD handler raise inside the rank, which would
    abort the emergency save. Workers still exit through the loader's own shutdown, its parent-death
    watchdog, or SIGKILL.
    """
    signal.signal(signal.SIGTERM, signal.SIG_IGN)


def _initialized_process_group():
    # Never import torch here: a process that has not imported it has no process group either.
    dist = sys.modules.get("torch.distributed")
    return dist if dist is not None and dist.is_initialized() else None


def requested(*, distributed: bool) -> bool:
    """Collective: whether any rank has seen the notice. Every rank must call it at the same step."""
    path = notice_path()
    if path is None:
        return False
    local = received(path)
    dist = _initialized_process_group() if distributed else None
    if dist is None:
        return local
    import torch

    device = torch.cuda.current_device() if dist.get_backend() == "nccl" else "cpu"
    flag = torch.tensor([int(local)], dtype=torch.int32, device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return bool(flag.item())


def broadcast_decision(decision: bool) -> bool:
    """Rank 0's emergency-save decision, applied on every rank."""
    dist = _initialized_process_group()
    if dist is None:
        return decision
    import torch

    device = torch.cuda.current_device() if dist.get_backend() == "nccl" else "cpu"
    flag = torch.tensor([int(decision)], dtype=torch.int32, device=device)
    dist.broadcast(flag, src=0)
    return bool(flag.item())


def _reset_for_tests() -> None:
    _received.clear()
