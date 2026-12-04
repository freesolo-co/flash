"""T6: replay a deterministic stall through the real retry state machine, old vs same-shape policy."""
import os
from flash.core.spec import JobSpec, GpuSpec
from flash.providers.core.base import Candidate
from flash.runner.supervise.retry_decision import RetryState, FailureObservation, transition_failure

# Modal on-demand $/GPU-hr from `flash gpus`; usable VRAM classes that fit 9B SFT (need 32 GB).
MODAL = [("L40S", 48, 2.43), ("A100 SXM", 80, 2.97), ("RTX Pro 6000", 96, 3.51), ("H100", 80, 4.43),
         ("H200", 141, 5.02), ("B200", 180, 6.73)]
cands = tuple(Candidate("modal", g, p, v, 1) for g, v, p in MODAL)
SETUP_S, STALL_S = 600, 1500  # cold start, then STALL_AFTER_S of silence (poll.py:37)

def run(flag):
    os.environ["FLASH_AB_STALL_SAME_SHAPE"] = flag
    spec = JobSpec(run_id="t6", model="Qwen/Qwen3.5-9B", algorithm="sft", gpu=GpuSpec())
    state = RetryState.initial_for_spec(spec)
    chosen, attempt, seq, cost = cands[0], 0, [], 0.0
    while True:
        seq.append(chosen.gpu); cost += chosen.hourly_usd * (SETUP_S + STALL_S) / 3600
        state, plan = transition_failure(state, FailureObservation("stalled", chosen, cands), attempt=attempt)
        if not plan.retry:
            return seq, cost, plan.action, state
        attempt += 1
        if "same" in plan.action:
            continue
        bigger = [c for c in cands if c.vram_gb > state.usable_vram_floor]
        chosen = min(bigger, key=lambda c: c.hourly_usd)

print("initial retry budget:", RetryState.initial_for_spec(JobSpec(run_id="x", model="Qwen/Qwen3.5-9B", algorithm="sft", gpu=GpuSpec())))
for name, flag in (("current", "0"), ("same-shape, cap 1", "1")):
    seq, cost, reason, _ = run(flag)
    print(f"{name:18s} attempts={len(seq)} gpus={' -> '.join(seq)}  wasted=${cost:.2f}  ({reason})")
