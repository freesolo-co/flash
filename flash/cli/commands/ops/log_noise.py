"""Hide Ray and runtime noise from `flash runs log` output; `--raw` prints everything.

A GRPO run's log is mostly Ray's own bookkeeping: `[state-dump]` actor tables, GCS event-loop
stats (`GCSServer.deadline_timer...`), `open_telemetry_metric_recorder ... Failed to export
metrics`, Ray dashboard module INFO lines, and the worker's multi-kilobyte HEARTBEAT JSON. Over a
thousand such lines can come before the first step metric.

Only lines matching a known noise pattern are hidden, one line at a time, and a line that looks
like a failure is never hidden even when it also matches one (`KEEP`): tracebacks, `error_*`
stages, exception names, OOM and `-9` exits, and vLLM's "No available memory for the cache blocks".
Worker stage lines, step metrics, warnings and everything unrecognised pass through.
"""

from __future__ import annotations

import re
import sys

from flash._internal.channel import CLI_NAME

# never hidden, whatever else the line matches
KEEP = re.compile(
    r"traceback|exception|\berror|error\b|error_|\boom\b|out of memory|"
    r"no available memory for the cache blocks|(?<![\w.:-])-9\b|signal 9\b|\bkilled\b|"
    r"fatal|critical|panic|\bcheck failed|^\[[\d\- :,]+ [EF] \d+ \d+\]",
    re.IGNORECASE,
)

_NOISE_PATTERNS = (
    # raylet / gcs debug-state dumps
    r"^\[state-dump\]",
    # gcs and raylet event-loop stats blocks (`Global stats`, per-handler timing rows)
    r"^\t\S.* - \d+ total \(\d+ active",
    r"^(Global stats: \d+ total|Queueing time: mean =|Execution time: +mean =|Event stats:$)",
    r"GCSServer\.deadline_timer",
    # pubsub / object-manager counters printed under those blocks
    r"^- (current|cumulative|active|num|last_|pending|total|spilled)[\w /().-]*: ",
    # the metrics agent is never running on a worker, so every export fails
    r"open_telemetry_metric_recorder.*Failed to export metrics",
    # Ray C++ components at INFO level: `[2026-12-12 08:11:30,126 I 827 827] (raylet) ...`
    r"^\[\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d+ I \d+ \d+\] \(",
    # Ray python components (dashboard modules, agents) at INFO/DEBUG level
    r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d+\s+(INFO|DEBUG) \S+:\d+ -- ",
    # the worker's raw heartbeat JSON snapshot (optionally provenance-tagged); `worker: stage=...
    # step=...` lines carry its content. `HEARTBEAT upload failed ...` diagnostics stay.
    r"^HEARTBEAT (\[[^\]]*\] )?\{",
)
NOISE = re.compile("|".join(_NOISE_PATTERNS))


def is_noise(line: str) -> bool:
    """Whether ``line`` (without its newline) is known noise and carries no failure signal."""
    return bool(NOISE.search(line)) and not KEEP.search(line)


class LogNoiseFilter:
    """Line filter that also works on a stream of pages split at arbitrary byte offsets."""

    def __init__(self) -> None:
        self.hidden = 0
        self._partial = ""

    def feed(self, text: str) -> str:
        """Filter the complete lines of ``text``; a trailing partial line waits for the next page."""
        text = self._partial + text
        cut = text.rfind("\n") + 1
        self._partial = text[cut:]
        return self._keep(text[:cut])

    def flush(self) -> str:
        """Filter and return whatever partial line is still buffered."""
        rest, self._partial = self._partial, ""
        return self._keep(rest)

    def filter(self, text: str) -> str:
        """Filter a whole text at once."""
        return self.feed(text) + self.flush()

    def _keep(self, text: str) -> str:
        kept = []
        for line in text.splitlines(keepends=True):
            if is_noise(line.rstrip("\r\n")):
                self.hidden += 1
            else:
                kept.append(line)
        return "".join(kept)


def print_hidden_note(noise: LogNoiseFilter | None, run_id: str) -> None:
    """One stderr line saying how much was hidden and how to see it."""
    if noise is None or not noise.hidden:
        return
    print(
        f"note: hid {noise.hidden:,} lines of Ray/runtime noise (state dumps, event stats, "
        f"metrics-export and INFO lines, heartbeat JSON); `{CLI_NAME} runs log {run_id} --raw` "
        "prints the full log",
        file=sys.stderr,
    )
