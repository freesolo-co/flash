"""RLHF: preference pairs for the reward model, and a reward-model reward for GRPO.

Stage 1 (train_rm.py, custom) reads `metadata.chosen` / `metadata.rejected` and trains a
pairwise reward model. Stage 2 (configs/rl.toml, built-in GRPO) scores each policy reply with
that reward model, deployed with `flash models deploy <rm-run>/final`:

    [environment.params]
    reward_model = "<rm-run>/final"      # unset: a rule-based stand-in reward (no RM)
    [environment] secrets = ["FLASH_API_KEY"]

The RM is asked JUDGE_TEMPLATE and its score is logprob("Yes") - logprob("No") for the first
reply token, exactly the quantity train_rm.py trains; the reward is sigmoid(score) in [0, 1].
The call goes to Flash serving's OpenAI-compatible endpoint (FLASH_SERVE_URL, default
https://serve.freesolo.co/v1, model = the checkpoint id) and requests just those two token ids
(logprob_token_ids), so no sampling is involved. `metadata.correct` logs a rule-based check of the gold answer beside the learned
reward, the usual guard against the policy gaming the RM.
"""

from __future__ import annotations

import json
import math
import os
import re
import urllib.request
from pathlib import Path

from freesolo.datasets.types import TaskExample
from freesolo.environments import EnvironmentSingleTurn, RewardResult

DATASET_DIR = Path(__file__).parent / "dataset"
# Qwen3.5 token ids of "Yes" and "No" (the same in every Qwen3.5 size).
YES_ID, NO_ID = 9175, 2665
JUDGE_TEMPLATE = (
    "Question: {question}\nResponse: {response}\n\n"
    "Is the response correct, helpful and polite? Answer Yes or No."
)


def load_jsonl(path):
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def clean(text):
    return text.split("<|im_end|>")[0].strip()


def judge_messages(question, response):
    return [
        {"role": "user", "content": JUDGE_TEMPLATE.format(question=question, response=response)}
    ]


def rm_score(reward_model, question, response, serve_url, api_key):
    """logprob(Yes) - logprob(No) from the deployed reward-model checkpoint."""
    body = {
        "model": reward_model,  # a deployed checkpoint id is its OpenAI model name
        "messages": judge_messages(question, response),
        "temperature": 0.0,
        "max_tokens": 1,
        "logprobs": True,
        "top_logprobs": 0,
        "logprob_token_ids": [YES_ID, NO_ID],
    }
    request = urllib.request.Request(
        f"{serve_url.rstrip('/')}/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=300) as reply:
        payload = json.load(reply)
    first = payload["choices"][0]["logprobs"]["content"][0]
    # with logprob_token_ids, top_logprobs lists exactly those ids (plus the sampled token).
    values = {item["token"]: item["logprob"] for item in first["top_logprobs"]}
    return values["Yes"] - values["No"]


def is_correct(response, answer):
    """Exact answer check: the last number for arithmetic, a whole-word match for capitals.

    A substring test would credit "860" for 86, and the reply restates the operands, so for
    numbers only the final one counts.
    """
    if answer.lstrip("-").isdigit():
        numbers = re.findall(r"-?\d+", response.replace(",", ""))
        return float(bool(numbers) and numbers[-1] == answer)
    return float(re.search(rf"\b{re.escape(answer)}\b", response, re.IGNORECASE) is not None)


class RLHFEnv(EnvironmentSingleTurn):
    # the RM endpoint is remote; keep concurrent scoring modest.
    max_score_concurrency = 16

    def __init__(self, split="train", reward_model=""):
        self.dataset = load_jsonl(DATASET_DIR / f"{split}.jsonl")
        self.reward_model = reward_model
        self.serve_url = os.environ.get("FLASH_SERVE_URL", "https://serve.freesolo.co/v1")
        self.api_key = os.environ.get("FLASH_API_KEY", "")
        if reward_model and not self.api_key:
            raise ValueError("reward_model needs FLASH_API_KEY: list it in [environment] secrets")

    def build_prompt_messages(self, example: TaskExample, prompt_text: str):
        return [{"role": "user", "content": example.input}]

    def score_response(self, example: TaskExample, response_text: str) -> RewardResult:
        response = clean(response_text)
        correct = is_correct(response, example.metadata["answer"])
        if self.reward_model:
            score = rm_score(
                self.reward_model, example.input, response, self.serve_url, self.api_key
            )
            reward = 1.0 / (1.0 + math.exp(-score))
        else:
            # stand-in without an RM: correct and concise.
            reward = correct * (1.0 if len(response) <= 80 else 0.5)
        return RewardResult(score=reward, metadata={"correct": correct})


def load_environment(split: str = "train", reward_model: str = "", **_kwargs) -> RLHFEnv:
    return RLHFEnv(split=split, reward_model=reward_model)
