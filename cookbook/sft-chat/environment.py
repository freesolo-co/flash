"""Chat instruction-following with exact answers: SFT trains on `output`, the scorer checks it.

load_environment(split="train" | "eval"). Each row's `output` is the full assistant reply SFT
imitates, and score_response compares a reply to it after trimming whitespace, so the same
environment both trains (SFT) and measures held-out accuracy (`flash env eval`).
"""

from __future__ import annotations

import json
from pathlib import Path

from freesolo.datasets.types import TaskExample
from freesolo.environments import EnvironmentSingleTurn, RewardResult

DATASET_DIR = Path(__file__).parent / "dataset"


def load_jsonl(path):
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def normalize(text):
    text = text.split("<|im_end|>")[0].strip()
    return " ".join(text.split()).lower()


class ChatSFTEnv(EnvironmentSingleTurn):
    def __init__(self, split="train"):
        self.dataset = load_jsonl(DATASET_DIR / f"{split}.jsonl")

    def build_prompt_messages(self, example: TaskExample, prompt_text: str):
        return [{"role": "user", "content": example.input}]

    def score_response(self, example: TaskExample, response_text: str) -> RewardResult:
        expected = normalize(str(example.output))
        got = normalize(response_text)
        return RewardResult(score=1.0 if got == expected else 0.0, threshold=1.0)


def load_environment(split: str = "train", **_kwargs) -> ChatSFTEnv:
    return ChatSFTEnv(split=split)
