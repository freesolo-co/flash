"""Spot preemption notice for the worker parent and trainer ranks (stdlib only, imported pre-torch).

Each layer turns its own SIGTERM into the shared notice file; SFT ranks poll it at each optimizer
step boundary, save one emergency checkpoint, and exit with ``EMERGENCY_EXIT_CODE``.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import sys
import threading
import time

from flash.providers._lifecycle.bootstrapping.preemption import NOTICE_ENV, write_notice

EMERGENCY_EXIT_CODE = 75  # EX_TEMPFAIL
# Save window for a notice first written by a rank or the worker; the bootstrap stamps its own.
DEFAULT_SAVE_WINDOW_S = 40.0

_received = threading.Event()


def notice_path() -> str | None:
    return os.environ.get(NOTICE_ENV) or None


def received() -> bool:
    """Whether this process got SIGTERM or any process published the notice file."""
    path = notice_path()
    return _received.is_set() or bool(path and os.path.exists(path))


def save_allowed() -> bool:
    """Whether an emergency save may still start under the notice's ``save_by``."""
    try:
        with open(notice_path() or "", encoding="utf-8") as handle:
            return time.time() < json.load(handle)["save_by"]
    except (OSError, ValueError, KeyError, TypeError):
        # A local SIGTERM whose file write failed: the signal itself is the clock start.
        return _received.is_set()


@contextlib.contextmanager
def sigterm_records_notice(path: str | None, *, source: str):
    """Turn SIGTERM into the notice (and keep running) for the block; main thread only."""
    if not path or threading.current_thread() is not threading.main_thread():
        yield
        return

    def handle(_signum, _frame) -> None:
        _received.set()
        write_notice(path, source=source, save_window_s=DEFAULT_SAVE_WINDOW_S)

    previous = signal.signal(signal.SIGTERM, handle)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def ignore_sigterm_in_data_worker(_worker_id: int) -> None:
    """DataLoader ``worker_init_fn``: a SIGTERM-killed worker would abort the rank's emergency save.

    Such workers must be stopped with ``shutdown_data_workers`` before the rank exits.
    """
    signal.signal(signal.SIGTERM, signal.SIG_IGN)


def shutdown_data_workers(loader) -> None:
    """Stop a persistent DataLoader's workers through their queues, not SIGTERM.

    At interpreter exit multiprocessing terminates (SIGTERM) and then joins every daemon child, so a
    worker that ignores SIGTERM would keep the rank, torchrun and the Spot VM alive forever.
    """
    # A single-process iterator (num_workers=0) has no workers and no _shutdown_workers.
    shutdown = getattr(getattr(loader, "_iterator", None), "_shutdown_workers", None)
    if shutdown is not None:
        shutdown()


def _collective(value: bool, *, broadcast: bool) -> bool:
    # Never import torch here: a process that has not imported it has no process group either.
    dist = sys.modules.get("torch.distributed")
    if dist is None or not dist.is_initialized():
        return value
    import torch

    device = torch.cuda.current_device() if dist.get_backend() == "nccl" else "cpu"
    flag = torch.tensor([int(value)], dtype=torch.int32, device=device)
    if broadcast:
        dist.broadcast(flag, src=0)
    else:
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return bool(flag.item())


def requested() -> bool:
    """Collective: whether any rank has seen the notice. Every rank must call it at the same step."""
    return notice_path() is not None and _collective(received(), broadcast=False)


def broadcast_decision(decision: bool) -> bool:
    """Rank 0's emergency-save decision, applied on every rank."""
    return _collective(decision, broadcast=True)
