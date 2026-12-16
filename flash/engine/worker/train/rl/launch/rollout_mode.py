"""Choose the GRPO rollout scheduler for a run: Flash decides, users never configure it.

APRIL (active partial rollouts) pauses unfinished generations across each weight update and resumes
them under the new policy, so a step never waits on its slowest rollout. Single- and multi-turn
episodes, images and stop sequences all resume (a stop string split by a pause is cut where vLLM
would have stopped, see ``missed_stop_length``); a structured-output turn cannot resume its grammar
mid-response, so an interrupted one restarts from its prompt under the new policy. Only a dataset
with fewer than (warm-up + 1) batches of distinct prompts cannot use APRIL: the warm-up and first
batches share a submission step, and rollout identities would collide if they revisited an example.

Every other run is scheduled synchronously. An operator override on the internal spec
(``train.rollout_mode``) forces one scheduler, and an ineligible forced APRIL fails at launch.
"""

from __future__ import annotations

from flash.engine.worker.train.core.rollout.modes import APRIL, APRIL_WARMUP_BATCHES, SYNC

# Whether eligible runs use APRIL when no override is set. The 2026-12-08 A/Bs (9B-Base, one H100):
# GSM8K 1,024-token cap, 1.48x per step at equal reward; decision with thinking, 1,536-token cap,
# 2 seeds x 30 steps, 1.39-1.50x per step and -31% cost, held-out index APRIL - sync = -0.5 points
# (95% CI -1.8..+0.6), within noise.
AUTO_APRIL = True
# Longest per-turn completion cap APRIL is chosen for automatically. The A/Bs ran caps up to 1,536
# tokens; published losses from partial rollouts (RollVerify, arXiv 2610.09914) were at 32K, where a
# rollout's tokens span more policies. Longer caps stay synchronous until measured.
AUTO_APRIL_MAX_COMPLETION_TOKENS = 4096
# Whether multi-turn runs are chosen automatically. 2026-12-08 A/Bs (9B-Base, H200, 30 steps, one
# seed): tau (7.7 turns, uniform ~2.6K-token episodes) was 1.13x SLOWER (57.5 -> 64.8 s/step, the
# pause and resume of long contexts cost more than the 2 s of tail it removed) at equal reward;
# miniwob (7 turns, screenshots, structured outputs) was 1.40x faster and -29% cost, but its reward
# trailed sync late (0.343 vs 0.405 over steps 17-24). Multi-turn stays synchronous until a
# multi-seed held-out A/B shows a win.
AUTO_APRIL_MULTI_TURN = False
# Whether single-turn runs with stop sequences / structured outputs are chosen automatically. Their
# APRIL handling (cut at a split stop string, restart an interrupted grammar) is unit-tested but has
# no single-turn live A/B yet; operators can force it to measure one.
AUTO_APRIL_STOP_SEQUENCES = False
AUTO_APRIL_STRUCTURED_OUTPUTS = False


def april_blocker(train, *, prompt_count: int, prompts_per_step: int) -> str:
    """Why APRIL cannot schedule this run, or "" when it can."""
    needed = (APRIL_WARMUP_BATCHES + 1) * int(prompts_per_step)
    if int(prompt_count) < needed:
        return f"needs at least {needed} training prompts, the dataset has {prompt_count}"
    return ""


def choose_rollout_mode(
    train,
    *,
    multi_turn: bool,
    prompt_count: int,
    prompts_per_step: int,
    max_completion_tokens: int,
    relative_judge: bool = False,
) -> str:
    """The scheduler for this run; logs the choice and its reason."""
    forced = getattr(train, "rollout_mode", None) if train is not None else None
    blocker = april_blocker(train, prompt_count=prompt_count, prompts_per_step=prompts_per_step)
    if relative_judge:
        # a relative judge holds each finished rollout until its whole group arrives; APRIL pauses
        # unfinished siblings across the weight update, so the group would never complete.
        blocker = "the relative judge needs every rollout of a group in the same step"
    if forced == APRIL and blocker:
        raise ValueError(f"rollout_mode override 'april' cannot schedule this run: {blocker}")
    if forced in (SYNC, APRIL):
        mode, reason = forced, "operator override"
    elif blocker:
        mode, reason = SYNC, blocker
    elif int(max_completion_tokens) > AUTO_APRIL_MAX_COMPLETION_TOKENS:
        mode, reason = (
            SYNC,
            (
                f"completions up to {max_completion_tokens} tokens exceed the "
                f"{AUTO_APRIL_MAX_COMPLETION_TOKENS}-token limit for automatic APRIL"
            ),
        )
    elif multi_turn and not AUTO_APRIL_MULTI_TURN:
        mode, reason = SYNC, "automatic APRIL is off for multi-turn runs"
    elif getattr(train, "stop_sequences", ()) and not AUTO_APRIL_STOP_SEQUENCES:
        mode, reason = SYNC, "automatic APRIL is off for runs with stop sequences"
    elif getattr(train, "structured_outputs", "") and not AUTO_APRIL_STRUCTURED_OUTPUTS:
        mode, reason = SYNC, "automatic APRIL is off for structured-output runs"
    elif AUTO_APRIL:
        mode, reason = APRIL, f"eligible {'multi' if multi_turn else 'single'}-turn run"
    else:
        mode, reason = SYNC, "automatic APRIL is off"
    print(f"[rl-verl] rollout scheduler: {mode} ({reason})", flush=True)
    return mode
