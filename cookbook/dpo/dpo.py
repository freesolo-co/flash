"""Offline DPO from a preference dataset (algorithm = "custom").

Reads (prompt, chosen, rejected) triples from the run's [environment], freezes the starting
adapter's logprobs as the DPO reference with one forward pass, then trains with the torch-free
flash.custom.rl_losses.dpo_loss_fn. Greedy accuracy on held-out prompts is measured before and
after training with the environment's own reward.

Run: flash train configs/dpo.toml   (keep the process running; custom scripts drive the GPU)
"""

import asyncio
import json

from flash.custom.rl_losses import completion_datum, dpo_loss_fn

BETA = 0.1
# NLL on the chosen replies (RPO). Without it the run below drifted: chosen and rejected share
# the end-of-turn token after a number, DPO pushed that token down, and replies stopped ending.
SFT_WEIGHT = 1.0
LEARNING_RATE = (
    2e-5  # DPO margins explode at LoRA SFT rates: 2e-4 hit margin 100+ and broke held-out replies
)
PAIRS = 64  # preference pairs used for training
PAIRS_PER_STEP = 8  # 16 rows per optimizer step (the session's max_batch is 16)
EVAL_PROMPTS = 16
IM_END = "<|im_end|>"


def render(messages):
    """Qwen3.5 chat format with thinking off, exactly as serving renders a generation prompt."""
    turns = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
    return turns + "<|im_start|>assistant\n<think>\n\n</think>\n\n"


async def encode_pairs(client, env, rows):
    """chosen/rejected completion rows, interleaved: [c0, r0, c1, r1, ...]."""
    data = []
    for row in rows:
        prompt = await client.encode(render(env.prompt_messages(row)))
        for reply in (row["metadata"]["chosen"], row["metadata"]["rejected"]):
            completion = await client.encode(reply + IM_END)
            data.append(completion_datum(prompt, completion))
    return data


async def sequence_logprobs(client, data, batch):
    sums = []
    for start in range(0, len(data), batch):
        scored = await client.forward(data[start : start + batch])
        sums.extend(sum(row["logprobs"]) for row in scored["outputs"])
    return sums


async def accuracy(client, env, rows):
    """Greedy held-out accuracy, plus the first few replies to eyeball."""
    hits, replies = 0.0, []
    for row in rows:
        prompt = await client.encode(render(env.prompt_messages(row)))
        sampled = await client.sample(prompt, max_tokens=24, temperature=0)
        text = sampled["sequences"][0]["text"]
        hits += await asyncio.to_thread(env.reward, text, row)
        replies.append(text.split("<|im_end|>")[0])
    print(json.dumps({"sample_replies": replies[:3]}), flush=True)
    return hits / len(rows)


async def main(client):
    env = client.environment()
    eval_env = client.environment(split="eval")
    held_out = eval_env.dataset()[:EVAL_PROMPTS]
    data = await encode_pairs(client, env, env.dataset()[:PAIRS])
    state = client.restored_state
    if state:
        reference, before = state["reference"], state["eval_before"]
    else:
        if client.step:
            raise ValueError("DPO resume needs the frozen reference in algorithm_state")
        reference = await sequence_logprobs(client, data, 2 * PAIRS_PER_STEP)
        before = await accuracy(client, eval_env, held_out)
        print(json.dumps({"eval_accuracy_before": before}), flush=True)
    rows_per_step = 2 * PAIRS_PER_STEP
    for step in range(client.step, client.config["train"]["max_steps"]):
        start = (step * rows_per_step) % len(data)
        batch = data[start : start + rows_per_step]
        ref = [[value] for value in reference[start : start + rows_per_step]]
        backward = await client.forward_backward_custom(
            batch, dpo_loss_fn(ref, beta=BETA, sft_weight=SFT_WEIGHT), gradients=True
        )
        update = await client.optim_step(
            learning_rate=LEARNING_RATE,
            algorithm_state={"reference": reference, "eval_before": before},
        )
        print(
            json.dumps({"step": step + 1, **backward["metrics"], **update["metrics"]}), flush=True
        )
    after = await accuracy(client, eval_env, held_out)
    print(json.dumps({"eval_accuracy_before": before, "eval_accuracy_after": after}), flush=True)
