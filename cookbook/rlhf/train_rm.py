"""Stage 1 of RLHF: a pairwise (Bradley-Terry) reward model as a LoRA (algorithm = "custom").

The reward model is the language model itself, asked environment.JUDGE_TEMPLATE about a
(question, response) pair. Its score is s = logprob("Yes") - logprob("No") at the first reply
position, read with Datum target_positions + target_tokens (2 target entries per row, no
generation). Training minimizes the Bradley-Terry loss -log sigmoid(s_chosen - s_rejected)
over the environment's preference pairs; the gradient is written by hand (ds/dlogprob_yes = 1,
ds/dlogprob_no = -1), so no torch is needed.

Held-out pairwise accuracy (s_chosen > s_rejected) is logged before and after. Deploy the
final adapter with `flash models deploy <run>/final` and point configs/rl.toml at it.

Run: flash train configs/rm.toml   (keep the process running)
"""

import json
import math

from environment import judge_messages

from flash.custom import Datum

PAIRS_PER_STEP = 8  # 16 rows per call; the session's max_batch is 16
LEARNING_RATE = 1e-4


def render(messages):
    """Qwen3.5 chat format with thinking off, exactly as serving renders a generation prompt."""
    turns = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
    return turns + "<|im_start|>assistant\n<think>\n\n</think>\n\n"


async def judge_datum(client, question, response, yes_id, no_id):
    prompt = await client.encode(render(judge_messages(question, response)))
    # the model reads tokens[:-1]: the appended placeholder is never input, only a target slot.
    return Datum(
        [*prompt, yes_id], target_tokens=[[yes_id, no_id]], target_positions=[len(prompt) - 1]
    )


async def pairs(client, rows, yes_id, no_id):
    data = []
    for row in rows:
        for reply in (row["metadata"]["chosen"], row["metadata"]["rejected"]):
            data.append(await judge_datum(client, row["input"], reply, yes_id, no_id))  # noqa: PERF401
    return data


def bradley_terry_loss_fn(_data, logprobs):
    """Rows alternate chosen, rejected; each row's logprobs are [[yes, no]]."""
    scores = [row[0][0] - row[0][1] for row in logprobs]
    count = len(scores) // 2
    loss, grads, wins = 0.0, [], 0
    for index in range(0, len(scores), 2):
        margin = scores[index] - scores[index + 1]
        loss += math.log1p(math.exp(-margin)) if margin > -30 else -margin
        slope = -1.0 / (1.0 + math.exp(min(margin, 30.0))) / count  # dL/dmargin
        grads += [[[slope, -slope]], [[-slope, slope]]]
        wins += margin > 0
    return loss / count, {"bt_accuracy": wins / count}, grads


async def pairwise_accuracy(client, data):
    wins = 0
    for start in range(0, len(data), 2 * PAIRS_PER_STEP):
        scored = await client.forward(data[start : start + 2 * PAIRS_PER_STEP])
        scores = [row["logprobs"][0][0] - row["logprobs"][0][1] for row in scored["outputs"]]
        wins += sum(scores[i] > scores[i + 1] for i in range(0, len(scores), 2))
    return wins / (len(data) // 2)


async def main(client):
    env = client.environment()
    held_out_rows = client.environment(split="eval").dataset()
    yes_id = (await client.encode("Yes"))[0]
    no_id = (await client.encode("No"))[0]
    print(json.dumps({"yes_token_id": yes_id, "no_token_id": no_id}), flush=True)
    train = await pairs(client, env.dataset(), yes_id, no_id)
    held_out = await pairs(client, held_out_rows, yes_id, no_id)
    before = client.restored_state.get("accuracy_before")
    if before is None:
        before = await pairwise_accuracy(client, held_out)
        print(json.dumps({"heldout_pair_accuracy_before": before}), flush=True)
    rows = 2 * PAIRS_PER_STEP
    for step in range(client.step, client.config["train"]["max_steps"]):
        start = (step * rows) % len(train)
        backward = await client.forward_backward_custom(
            train[start : start + rows], bradley_terry_loss_fn, gradients=True
        )
        update = await client.optim_step(
            learning_rate=LEARNING_RATE, algorithm_state={"accuracy_before": before}
        )
        print(
            json.dumps({"step": step + 1, **backward["metrics"], **update["metrics"]}), flush=True
        )
    after = await pairwise_accuracy(client, held_out)
    print(
        json.dumps({"heldout_pair_accuracy_before": before, "heldout_pair_accuracy_after": after})
    )
