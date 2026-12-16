"""Forward Verl's durable metric journal through the driver, outside Ray log forwarding."""

from __future__ import annotations

import json
import os
import sys
import threading
from contextlib import contextmanager
from pathlib import Path

from flash.engine.worker.train.rl.child.inert_groups import ZERO_ADVANTAGE_GROUP_FRACTION

# Every scalar consumed by the parent's step accounting. The complete record stays in
# step_metrics.jsonl; only this bounded record crosses stdout alongside Ray's other writers.
_METRIC_KEYS = (
    "actor/pg_loss",
    "actor/grad_norm",
    "actor/kl_loss",
    "actor/entropy",
    "critic/rewards/mean",
    "critic/advantages/min",
    "critic/advantages/max",
    "response_length/mean",
    "response_length/clip_ratio",
    "timing_s/step",
    ZERO_ADVANTAGE_GROUP_FRACTION,
)


def _metric_line(record: dict, max_response_length: int | None = None) -> str:
    step, data = record["step"], record["data"]
    if isinstance(step, bool) or not isinstance(step, int) or not isinstance(data, dict):
        raise ValueError("invalid GRPO metric journal record")
    if data.get("actor/entropy") is None and data.get("actor/entropy_loss") is not None:
        # bypass mode measures entropy during the update rather than an old-log-prob pass.
        data = {**data, "actor/entropy": data["actor/entropy_loss"]}
    longest = data.get("response_length/max")
    if (
        max_response_length
        and isinstance(longest, (int, float))
        and not isinstance(longest, bool)
        and longest < max_response_length
    ):
        # verl counts a response as clipped when its length equals the padded batch width, and
        # the rollout pads to the batch's longest response: a batch whose responses all share one
        # length read 100% truncated. Nothing reached the limit, so nothing was truncated.
        data = {**data, "response_length/clip_ratio": 0.0}
    fields = [f"step:{step}"]
    fields.extend(
        f"{key}:{value!r}"
        for key in _METRIC_KEYS
        if (value := data.get(key)) is not None
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    )
    return " - ".join(fields)


def _forward_metrics(
    handle, stopped: threading.Event, emit, max_response_length: int | None = None
) -> None:
    pending = b""
    while True:
        # Observe completion before reading. A writer can append and stop between
        # an EOF read and an event check; that EOF cannot prove the final drain.
        draining = stopped.is_set()
        chunk = handle.read(65536)
        if chunk:
            pending += chunk
            while b"\n" in pending:
                line, pending = pending.split(b"\n", 1)
                emit(_metric_line(json.loads(line), max_response_length))
        elif draining:
            if pending:
                raise ValueError("truncated GRPO metric journal record")
            return
        else:
            stopped.wait(0.05)


@contextmanager
def stream_metrics(path: str, *, emit=None, max_response_length: int | None = None):
    """Stream during training and drain every committed record before the driver exits.

    Ray's asynchronous actor-log forwarding may discard its final backlog when the driver
    exits. Verl's file logger writes each metric record synchronously with buffering disabled;
    the driver owns this reader and joins it after the trainer RPC completes.
    """
    if emit is None:

        def emit(line):
            # Ray/tqdm may leave a colored warning or progress bar without a newline.
            # A single write within PIPE_BUF cannot interleave with another pipe writer.
            # TextIOWrapper writes of the full multi-kilobyte diagnostic row could split.
            payload = ("\n" + line + "\n").encode()
            fd = sys.stdout.fileno()
            if len(payload) > os.fpathconf(fd, "PC_PIPE_BUF"):
                raise ValueError("GRPO metric record exceeds the atomic pipe-write limit")
            if os.write(fd, payload) != len(payload):
                raise OSError("incomplete GRPO metric pipe write")

    journal = Path(path)
    journal.write_bytes(b"")  # A retry must never replay a previous attempt's evidence.
    stopped = threading.Event()
    errors: list[BaseException] = []

    def forward():
        try:
            with journal.open("rb") as handle:
                _forward_metrics(handle, stopped, emit, max_response_length)
        except BaseException as exc:
            errors.append(exc)

    reader = threading.Thread(target=forward, name="flash-grpo-metrics", daemon=True)
    reader.start()
    try:
        yield
    finally:
        stopped.set()
        reader.join()
        if errors:
            raise RuntimeError("GRPO metric journal forwarding failed") from errors[0]
