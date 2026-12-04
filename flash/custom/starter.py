"""Online DPO from your environment. Select this file with algorithm = "custom", [custom] file
and [environment] id in run.toml.

client.environment() loads the run's [environment] with the loader SFT/GRPO use: env.dataset(),
env.prompt_messages(example) and env.reward(completion, example). This script samples two answers
per example, ranks them by the environment's reward and trains toward the better one.

Run: flash train run.toml
Install local dependencies: pip install 'freesolo-flash[custom]' freesolo
(freesolo is the SDK client.environment() loads your environment with).
No torch? Use forward_backward_custom(data, loss_fn, gradients=True): loss_fn gets plain
float lists and returns (loss, metrics, dloss_dlogprobs), one list per row shaped like its
logprobs. forward_backward(data) minimizes -sum(weights * logprobs), so weights =
-dL/dlogprob train any loss built from token logprobs.
Async is the default. For blocking calls, use def main(client), remove await, and
replace asyncio.to_thread(file_operation, ...) with file_operation(...).
To score only an answer position, give Datum target_positions (and target_tokens for option
ids); flash.custom.losses.option_ce_brier_loss_fn(targets) is a ready option CE+Brier loss_fn.
"""

import asyncio
import json
from pathlib import Path

from flash.custom import Datum


def render(messages):
    """Qwen chat format, ending at the assistant turn the model completes (text content only)."""
    turns = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
    return turns + "<|im_start|>assistant\n"


def make_dpo_loss(reference, prompt_lengths, *, beta=0.1):
    from flash.custom.client import _require_torch

    torch = _require_torch()
    functional = torch.nn.functional

    # reference probabilities stay frozen at the initial adapter. chosen/rejected rows are paired.
    reference_scores = [
        sum(probs[prompt_length - 1 :])
        for probs, prompt_length in zip(reference, prompt_lengths, strict=True)
    ]

    def loss_fn(data, logprobs):
        # position i predicts tokens[i+1]; the first completion target is prompt_length-1.
        scores = [
            probs[prompt_length - 1 :].sum()
            for probs, prompt_length in zip(logprobs, prompt_lengths, strict=True)
        ]
        margins = torch.stack(
            [
                scores[index]
                - scores[index + 1]
                - (reference_scores[index] - reference_scores[index + 1])
                for index in range(0, len(data), 2)
            ]
        )
        loss = -functional.logsigmoid(beta * margins).mean()
        return loss, {"preference_margin": margins.mean().item()}

    return loss_fn


async def main(client):
    restored = client.restored_state
    if restored:
        data = [Datum(tokens) for tokens in restored["tokens"]]
        prompt_lengths = restored["prompt_lengths"]
        reference = restored["reference"]
    else:
        if client.step:
            raise ValueError("DPO resume requires the original frozen reference in algorithm_state")
        env = client.environment()
        data, prompt_lengths = [], []
        for example in env.dataset()[:8]:
            prompt = await client.encode(render(env.prompt_messages(example)))
            sampled = await client.sample(prompt, max_tokens=128, num_samples=2)
            answers = sampled["sequences"]
            rewards = [
                await asyncio.to_thread(env.reward, answer["text"], example) for answer in answers
            ]
            if rewards[0] == rewards[1]:
                continue  # a tie says nothing about which answer to prefer.
            chosen, rejected = answers if rewards[0] > rewards[1] else answers[::-1]
            for answer in (chosen, rejected):
                data.append(Datum(prompt + answer["tokens"]))
                prompt_lengths.append(len(prompt))
        if not data:
            raise ValueError("every sampled pair tied on the reward; use more examples")
        scored = await client.forward(data, top_k=5)
        reference = [row["logprobs"] for row in scored["outputs"]]
        await asyncio.to_thread(
            Path("initial-probabilities.json").write_text, json.dumps(scored, indent=2)
        )
    objective = make_dpo_loss(reference, prompt_lengths)
    for step in range(client.step, client.config["train"]["max_steps"]):
        backward = await client.forward_backward_custom(data, objective)
        update = await client.optim_step(
            learning_rate=3e-4,
            algorithm_state={
                "tokens": [row.tokens for row in data],
                "prompt_lengths": prompt_lengths,
                "reference": reference,
                "next_step": step + 1,
            },
        )
        print(
            json.dumps({"step": step + 1, **backward["metrics"], **update["metrics"]}), flush=True
        )
        if update.get("checkpoint_ref"):
            print("Saved", update["checkpoint_ref"], flush=True)
    print(
        json.dumps(
            await client.sample(data[0].tokens[: prompt_lengths[0]], max_tokens=16, temperature=0),
            indent=2,
        )
    )
