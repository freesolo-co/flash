"""Choose the GRPO rollout scheduler for a run: Flash decides, users never configure it.

APRIL (active partial rollouts) pauses unfinished generations across each weight update and resumes
them under the new policy, so a step never waits on its slowest rollout. It applies only where a
pause cannot change what the run generates or how it is graded:

- single-turn: a multi-turn episode keeps one policy per environment interaction;
- no structured outputs: a resumed request would restart the grammar from the response start;
- no stop sequences: a stop string split by a pause would not be matched after the resume;
- at least (warm-up + 1) batches of distinct prompts: the warm-up and first batches share a
  submission step, and rollout identities would collide if they revisited an example.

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
# Longest completion cap APRIL is chosen for automatically. The A/Bs ran caps up to 1,536 tokens;
# published losses from partial rollouts (RollVerify, arXiv 2610.09914) were at 32K, where a
# rollout's tokens span more policies. Longer caps stay synchronous until measured.
AUTO_APRIL_MAX_COMPLETION_TOKENS = 4096


def april_blocker(train, *, multi_turn: bool, prompt_count: int, prompts_per_step: int) -> str:
    """Why APRIL cannot schedule this run, or "" when it can."""
    if multi_turn:
        return "multi-turn episodes keep one policy per environment interaction"
    if getattr(train, "structured_outputs", ""):
        return "a resumed structured-output generation would restart its grammar"
    if getattr(train, "stop_sequences", ()):
        return "a stop sequence split by a pause would not be matched after the resume"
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
) -> str:
    """The scheduler for this run; logs the choice and its reason."""
    forced = getattr(train, "rollout_mode", None) if train is not None else None
    blocker = april_blocker(
        train, multi_turn=multi_turn, prompt_count=prompt_count, prompts_per_step=prompts_per_step
    )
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
    elif AUTO_APRIL:
        mode, reason = APRIL, "eligible single-turn run"
    else:
        mode, reason = SYNC, "automatic APRIL is off"
    print(f"[rl-verl] rollout scheduler: {mode} ({reason})", flush=True)
    return mode
