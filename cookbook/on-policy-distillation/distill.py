"""On-policy distillation (algorithm = "custom").

The student samples answers to the environment's prompts; a teacher scores the student's own
tokens (teacher.py: any OpenAI-compatible /v1/completions with echo + logprobs); each token
gets advantage teacher_logprob - student_logprob, and a policy-gradient step on those
advantages minimizes the reverse KL(student || teacher) on the student's own distribution.
Unlike SFT on teacher samples, the student is corrected exactly where it goes off-track, and
unlike RL every token gets a dense signal.

Teacher calls run on worker threads concurrently, so a remote teacher's latency overlaps.
Logged per step: `reverse_kl` (mean student - teacher logprob over sampled tokens; it should
fall) and, before/after, greedy held-out accuracy with the environment's reward.

Run (the teacher variables are read from this shell, see teacher.py):
    TEACHER_BASE_URL=... TEACHER_MODEL=... flash train configs/distill.toml
"""

import asyncio
import json

from teacher import CompletionsTeacher

from flash.custom.rl_losses import (
    completion_datum,
    importance_sampling_loss_fn,
    reverse_kl_advantages,
)

PROMPTS_PER_STEP = 4
SAMPLES_PER_PROMPT = 4  # 16 rows per update; the session's max_batch is 16
MAX_TOKENS = 64
LEARNING_RATE = 1e-4
EVAL_PROMPTS = 16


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


async def accuracy(client, env, rows):
    hits = 0.0
    for row in rows:
        prompt = await client.encode(render(env.prompt_messages(row)))
        sampled = await client.sample(prompt, max_tokens=MAX_TOKENS, temperature=0)
        hits += await asyncio.to_thread(env.reward, sampled["sequences"][0]["text"], row)
    return hits / len(rows)


async def main(client):
    teacher = CompletionsTeacher()
    env = client.environment()
    eval_env = client.environment(split="eval")
    held_out = eval_env.dataset()[:EVAL_PROMPTS]
    examples = env.dataset()
    stop_id = (await client.encode("<|im_end|>"))[0]
    state = client.restored_state
    before = state.get("eval_before")
    if before is None:
        before = await accuracy(client, eval_env, held_out)
        print(json.dumps({"eval_accuracy_before": before}), flush=True)
    for step in range(client.step, client.config["train"]["max_steps"]):
        rows, student, pending = [], [], []
        for index in range(PROMPTS_PER_STEP):
            example = examples[(step * PROMPTS_PER_STEP + index) % len(examples)]
            prompt = await client.encode(render(env.prompt_messages(example)))
            sampled = await client.sample(
                prompt, max_tokens=MAX_TOKENS, temperature=1.0, num_samples=SAMPLES_PER_PROMPT
            )
            for sequence in sampled["sequences"]:
                # "logprobs" is the student at temperature 1 under the training forward pass.
                tokens, logprobs = cut_at(sequence["tokens"], sequence["logprobs"], stop_id)
                rows.append(completion_datum(prompt, tokens))
                student.append(logprobs)
                pending.append(asyncio.to_thread(teacher.logprobs, prompt, tokens))
        teacher_logprobs = await asyncio.gather(*pending)
        advantages = reverse_kl_advantages(student, teacher_logprobs)
        token_count = sum(len(row) for row in student)
        reverse_kl = -sum(sum(row) for row in advantages) / token_count
        loss_fn = importance_sampling_loss_fn(advantages, student, normalize="token")
        backward = await client.forward_backward_custom(rows, loss_fn, gradients=True)
        update = await client.optim_step(
            learning_rate=LEARNING_RATE, algorithm_state={"eval_before": before}
        )
        print(
            json.dumps(
                {
                    "step": step + 1,
                    "reverse_kl": reverse_kl,
                    "tokens": token_count,
                    **backward["metrics"],
                    **update["metrics"],
                }
            ),
            flush=True,
        )
    after = await accuracy(client, eval_env, held_out)
    print(json.dumps({"eval_accuracy_before": before, "eval_accuracy_after": after}), flush=True)
