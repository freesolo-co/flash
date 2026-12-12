"""Preference pairs for offline DPO (dpo.py) and a reward for online DPO (`flash custom init`).

Each row carries `metadata.chosen` and `metadata.rejected` replies for its prompt. The reward
scores a sampled reply 1.0 when it equals the chosen reply after trimming, 0.0 otherwise, so the
same environment grades held-out accuracy and drives the online-DPO starter's pair ranking.
load_environment(split="preferences" | "eval").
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
    return " ".join(text.split("<|im_end|>")[0].split()).lower()


class PreferenceEnv(EnvironmentSingleTurn):
    def __init__(self, split="preferences"):
        self.dataset = load_jsonl(DATASET_DIR / f"{split}.jsonl")

    def build_prompt_messages(self, example: TaskExample, prompt_text: str):
        return [{"role": "user", "content": example.input}]

    def score_response(self, example: TaskExample, response_text: str) -> RewardResult:
        chosen = normalize(example.metadata["chosen"])
        return RewardResult(score=float(normalize(response_text) == chosen), threshold=1.0)


def load_environment(split: str = "preferences", **_kwargs) -> PreferenceEnv:
    return PreferenceEnv(split=split)
