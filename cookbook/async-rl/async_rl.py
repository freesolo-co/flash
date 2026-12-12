"""Asynchronous off-policy RL with importance-sampling correction (algorithm = "custom").

The loop keeps one rollout batch in flight: batch k+1 is requested *before* the update on
batch k, so its reward scoring (CPU, judges, sandboxes...) overlaps GPU training, and most of
its samples come from a policy one update older than the one they train. The stale samples
are corrected with the behavior policy's logprobs recorded at sampling time and a clipped
ratio (PPO-clip here; swap in cispo_loss_fn / importance_sampling_loss_fn(max_ratio=...) from
flash.custom.rl_losses). Each step logs `staleness` (updates between sampling and training)
and the loss's mean ratio and clip fraction, the two numbers that tell you whether the lag is
hurting.

All GPU operations on one session run in submission order, so "async" here overlaps host work
(rewards, data prep) with GPU work; it does not run two GPU kernels at once. Uses the
grpo-math environment (push ../grpo-math and set its id in configs/async.toml).

Run: flash train configs/async.toml   (keep the process running)
"""

import asyncio
import json

from flash.custom.rl_losses import completion_datum, group_advantages, ppo_clip_loss_fn

GROUPS_PER_STEP = 4
GROUP_SIZE = 4  # GROUPS_PER_STEP * GROUP_SIZE rows per update; the session's max_batch is 16
MAX_TOKENS = 192
TEMPERATURE = 1.0
LEARNING_RATE = 5e-5
CLIP = 0.2


def render(messages):
    """Qwen3.5 chat format with thinking off, exactly as serving renders a generation prompt."""
    turns = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
    return turns + "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def cut_at(tokens, logprobs, stop_id):
    """Keep the completion through its first <|im_end|>; a Base model may keep going."""
    if stop_id in tokens:
        end = tokens.index(stop_id) + 1
        return tokens[:end], logprobs[:end]
    return tokens, logprobs


async def start_rollout(client, env, examples, stop_id):
    """Queue GROUP_SIZE samples per example now; return a task that scores them.

    All sample calls reach the session's queue before this returns, so they run ahead of any
    update submitted afterwards: the batch comes from the current policy, and its reward
    scoring (in the returned task) overlaps whatever the caller trains next.
    """
    prompts = [await client.encode(render(env.prompt_messages(ex))) for ex in examples]
    samples = [
        asyncio.create_task(
            client.sample(p, max_tokens=MAX_TOKENS, temperature=TEMPERATURE, num_samples=GROUP_SIZE)
        )
        for p in prompts
    ]
    await asyncio.sleep(0)  # let every sample task submit its call before the caller's next one
    return asyncio.create_task(finish_rollout(env, examples, prompts, samples, stop_id))


async def finish_rollout(env, examples, prompts, samples, stop_id):
    rows, old, texts, owners, versions = [], [], [], [], []
    for example, prompt, task in zip(examples, prompts, samples, strict=True):
        sampled = await task
        # every result carries the session status: "step" is the policy version that sampled.
        versions.extend([sampled["step"]] * GROUP_SIZE)
        for sequence in sampled["sequences"]:
            # "logprobs" is the behavior policy at temperature 1, scored by the same forward
            # pass training uses; at TEMPERATURE = 1 it equals the sampling distribution.
            tokens, behavior = cut_at(sequence["tokens"], sequence["logprobs"], stop_id)
            rows.append(completion_datum(prompt, tokens))
            old.append(behavior)
            texts.append(sequence["text"])
            owners.append(example)
    rewards = await asyncio.gather(
        *(asyncio.to_thread(env.reward, text, ex) for text, ex in zip(texts, owners, strict=True))
    )
    return {
        "rows": rows,
        "old": old,
        "rewards": rewards,
        "advantages": group_advantages(rewards, GROUP_SIZE),
        "versions": versions,
    }


async def main(client):
    env = client.environment()
    examples = env.dataset()
    stop_id = (await client.encode("<|im_end|>"))[0]
    max_steps = client.config["train"]["max_steps"]
    start = client.restored_state.get("next_example", 0)

    def batch_at(offset):
        return [examples[(offset + i) % len(examples)] for i in range(GROUPS_PER_STEP)]

    pending = await start_rollout(client, env, batch_at(start), stop_id)
    for step in range(client.step, max_steps):
        batch = await pending
        start += GROUPS_PER_STEP
        if step + 1 < max_steps:
            # in flight while this step trains: sampled by the policy before this update.
            pending = await start_rollout(client, env, batch_at(start), stop_id)
        loss_fn = ppo_clip_loss_fn(batch["advantages"], batch["old"], clip_low=CLIP, clip_high=CLIP)
        backward = await client.forward_backward_custom(batch["rows"], loss_fn, gradients=True)
        update = await client.optim_step(
            learning_rate=LEARNING_RATE, algorithm_state={"next_example": start}
        )
        rewards, rows = batch["rewards"], batch["rows"]
        print(
            json.dumps(
                {
                    "step": step + 1,
                    "staleness": sum(step - v for v in batch["versions"]) / len(rows),
                    "reward_mean": sum(rewards) / len(rewards),
                    "correct_rate": sum(r == 1.0 for r in rewards) / len(rewards),
                    **backward["metrics"],
                    **update["metrics"],
                }
            ),
            flush=True,
        )
