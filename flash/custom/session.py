"""One serialized GPU session with fail-closed sequencing and retry receipts."""

from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid
from collections import deque

from flash._internal.diagnostics import sanitize_diagnostic
from flash.custom.types import integer


def _reset_cuda_peak():
    """Start a fresh per-operation peak; best effort, a no-op without CUDA."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def _cuda_memory():
    """GPU memory at the end of an operation (GiB), or None without CUDA.

    Logged with every operation event so an out-of-memory failure shows whether memory crept up
    over earlier operations or spiked inside the failing one. Never raises.
    """
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        gib = 1024**3
        free, total = torch.cuda.mem_get_info()
        return {
            "allocated_gib": round(torch.cuda.memory_allocated() / gib, 2),
            "reserved_gib": round(torch.cuda.memory_reserved() / gib, 2),
            "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / gib, 2),
            "free_gib": round(free / gib, 2),
            "total_gib": round(total / gib, 2),
        }
    except Exception:
        return None


class SessionConflict(ValueError):
    """The caller must inspect/reconcile session state before doing more work."""


# A session that no controller has reached yet ends after at most this long: nothing is waiting
# to use the GPU, so holding it for the full idle allowance only wastes it.
UNATTACHED_IDLE_SECONDS = 300


class TrainingSession:
    def __init__(self, backend, *, max_steps=1000, idle_seconds=900):
        self.backend = backend
        self.id = uuid.uuid4().hex
        self.max_steps = integer(max_steps, "max_steps", 1, 1_000_000)
        self.idle_seconds = integer(idle_seconds, "idle_seconds", 30, 86400)
        self.version = 0
        self.step = 0
        self.sequence = 0
        self.failed = False
        self.closed = False
        # the controller's report that the user's algorithm raised: the session ends, and the
        # worker fails the run with this error (see ``flash.custom.worker``). None until then.
        self.aborted = None
        self.last_activity = time.monotonic()
        self.lock = threading.Lock()
        self.receipt = None
        self.events = deque(maxlen=1000)
        self.event_cursor = 0
        self.on_commit = None
        self.restored_state = {}
        # monotonic time of the first authenticated controller request, or None.
        self.attached_at = None
        self.on_attach = None

    def attach(self):
        """Record that a controller reached the session; billing and the idle clock start here."""
        # called from the server's event loop: never block on the operation lock here.
        if self.attached_at is not None:
            return
        self.attached_at = time.monotonic()
        self.last_activity = max(self.last_activity, self.attached_at)
        if self.on_attach is not None:
            self.on_attach(self)

    def status(self):
        return {
            "session_id": self.id,
            "model_version": self.version,
            "step": self.step,
            "sequence": self.sequence,
            "failed": self.failed,
            "closed": self.closed,
            "max_steps": self.max_steps,
            "restored_state": self.restored_state,
            **self.backend.info(),
        }

    def log(self, operation, result, duration):
        self.event_cursor += 1
        event = {
            "cursor": self.event_cursor,
            "operation": operation,
            "step": self.step,
            "model_version": self.version,
            "seconds": duration,
            "metrics": result.get("metrics", {}),
        }
        if result.get("error"):
            event["error"] = result["error"]
        memory = _cuda_memory()
        if memory is not None:
            event["cuda_memory"] = memory
        self.events.append(event)
        # prompts, token ids and credentials never enter worker stdout.
        print(json.dumps({"custom_training": event}, allow_nan=False), flush=True)

    def execute(self, request):
        if not isinstance(request, dict) or set(request) != {
            "session_id",
            "sequence",
            "model_version",
            "operation",
            "arguments",
        }:
            raise ValueError("invalid operation envelope")
        sequence = integer(request["sequence"], "sequence", 1, 2**53 - 1)
        integer(request["model_version"], "model_version", 0, 2**53 - 1)
        fingerprint = hashlib.sha256(
            json.dumps(request, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
        with self.lock:
            if request["session_id"] != self.id:
                raise SessionConflict(
                    "session changed; reconnect explicitly, never replay into new weights"
                )
            if sequence == self.sequence and self.receipt is not None:
                digest, result = self.receipt
                if digest != fingerprint:
                    raise SessionConflict("sequence already used for a different request")
                return result
            if sequence != self.sequence + 1:
                raise SessionConflict("out-of-order or expired request; no operation was executed")
            if self.closed or self.failed or self.aborted is not None:
                raise SessionConflict(
                    "session is closed or failed; no further operations are allowed"
                )
            if request["operation"] == "abort":
                return self._abort(request["arguments"], sequence, fingerprint)
            if request["model_version"] != self.version:
                raise SessionConflict(
                    "stale model version; inspect current weights before continuing"
                )
            operation = request["operation"]
            if operation == "optim_step" and self.step >= self.max_steps:
                raise ValueError("session optimizer-step limit reached")
            # validation must finish before any CUDA work or gradient mutation.
            arguments = self.backend.validate(operation, request["arguments"])
            if operation == "save_checkpoint":
                store = getattr(self.backend, "checkpoints", None)
                if store is not None and self.step in store.published:
                    raise ValueError(
                        "this step already has an immutable durable checkpoint; use its run/step-N reference"
                    )
                arguments["metadata"] = {
                    "session_id": self.id,
                    "model_version": self.version,
                    "step": self.step,
                }
            start = time.monotonic()
            _reset_cuda_peak()
            try:
                output = self.backend.execute(operation, arguments)
                # reject invalid numerical results before committing a success receipt.
                json.dumps(output, allow_nan=False)
            except BaseException as error:
                # a partially accumulated gradient or partially applied optimizer must never be replayed.
                self.failed = True
                self.log(
                    operation,
                    {"error": sanitize_diagnostic(error, limit=2000)},
                    time.monotonic() - start,
                )
                raise
            if operation == "load_checkpoint":
                self.restored_state = output.get("algorithm_state", {})
            if operation in {"optim_step", "load_checkpoint"}:
                self.version += 1
            if operation == "optim_step":
                self.step += 1
            if operation == "close":
                self.closed = True
            if self.on_commit is not None:
                try:
                    self.on_commit(self, operation, output)
                except BaseException:
                    self.failed = True
                    raise
            self.sequence = sequence
            self.last_activity = time.monotonic()
            output = {**output, **self.status()}
            self.receipt = (fingerprint, output)
            self.log(operation, output, time.monotonic() - start)
            return output

    def _abort(self, arguments, sequence, fingerprint):
        """End the session because the controller's algorithm raised; touches no weights.

        Handled before the model-version check and without the backend: the script may have
        failed with an operation's outcome unknown, and an abort must still get through. Weights
        stay as of the last committed operation, so the worker may still save the reached step.
        """
        error = arguments.get("error") if isinstance(arguments, dict) else None
        if not isinstance(error, str) or set(arguments) != {"error"}:
            raise ValueError("abort needs a string error")
        self.aborted = sanitize_diagnostic(error, limit=2000) or "the custom algorithm failed"
        self.sequence = sequence
        self.last_activity = time.monotonic()
        output = self.status()
        self.receipt = (fingerprint, output)
        self.log("abort", {"error": self.aborted}, 0.0)
        return output

    def expired(self):
        # a running GPU call holds the lock, so it cannot be killed as an idle session.
        if not self.lock.acquire(blocking=False):
            return False
        try:
            idle = self.idle_seconds
            if self.attached_at is None:
                idle = min(idle, UNATTACHED_IDLE_SECONDS)
            ended = self.closed or self.failed or self.aborted is not None
            return ended or (time.monotonic() - self.last_activity > idle)
        finally:
            self.lock.release()
