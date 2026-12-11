"""Training stall window evidence for instance pollers (see ``poll_instance``).

``state`` is the poller's mutable ``_PollState``: these helpers read and advance its
``last_progress``, ``last_training_hb_ts`` and ``longest_training_gap``.
"""

from __future__ import annotations

import math
import time

# training stall window = max(stall_after_s, factor x longest staged-heartbeat gap), at most
# TRAINING_STALL_MAX_FACTOR x stall_after_s (4500 s with the 1500 s default).
TRAINING_STALL_GAP_FACTOR = 2.0
TRAINING_STALL_MAX_FACTOR = 3.0


def record_training_gap(state, hb_ts: float) -> None:
    """Track the longest gap between consecutive staged training heartbeats of this session."""
    if state.last_training_hb_ts is not None and hb_ts > state.last_training_hb_ts:
        state.longest_training_gap = max(
            state.longest_training_gap, hb_ts - state.last_training_hb_ts
        )
    state.last_training_hb_ts = max(state.last_training_hb_ts or hb_ts, hb_ts)


def credit_liveness_ping(launch_ts: float, state, hb, hb_ts: float) -> None:
    """Credit the worker's own last-progress time carried by a liveness ping.

    A ping reports ``progress_age_s``, the age of the worker's last genuine progress, so
    ``ts - progress_age_s`` is when that progress happened. A wedged worker's age grows with every
    ping, so this never extends its window; it only stops a reattached poll from dating progress
    from VM start when the newest heartbeat is a ping (flash-1796773708 attempt 0 failed 4 s after
    a reattach, ~990 s after its last real progress).

    A ping never marks training as begun: a resumed attempt's baseline pings already carry the
    restored step, so only a staged heartbeat may tighten setup grace to the training limit.
    """
    if not isinstance(hb, dict):
        return
    age = hb.get("progress_age_s")
    if isinstance(age, bool) or not isinstance(age, (int, float)) or not math.isfinite(age):
        return
    if age < 0:
        return
    progress_ts = max(float(launch_ts), hb_ts - float(age))
    state.last_progress = max(state.last_progress, min(progress_ts, time.time()))


def training_stall_limit(stall_after_s: float, state) -> float:
    """The training stall window: the configured limit, widened for runs whose steps are slower.

    A healthy multi-turn run whose environment tool calls are slow can take longer than the flat
    limit between staged heartbeats (flash-1796773708: ~1540 s steps killed at 1500 s). Allow twice
    the longest gap this session has seen, capped so a wedged worker still fails in bounded time.
    """
    widened = TRAINING_STALL_GAP_FACTOR * state.longest_training_gap
    return max(stall_after_s, min(widened, TRAINING_STALL_MAX_FACTOR * stall_after_s))
