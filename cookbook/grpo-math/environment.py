"""Arithmetic word problems with a verifiable reward, for GRPO and the custom RL recipes.

The prompt asks for step-by-step work that ends with a line "Answer: N". The reward is graded
so a cold-start group rarely ties at zero:

* 1.0  the last "Answer:" line holds the right integer;
* 0.1  a well-formed "Answer: <integer>" line with the wrong value;
* 0.0  no parsable answer line.

`metadata.correct` is the clean success bit (the shaped 0.1 never counts as success).
load_environment(split="train" | "eval").
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from freesolo.datasets.types import TaskExample
from freesolo.environments import EnvironmentSingleTurn, RewardResult

DATASET_DIR = Path(__file__).parent / "dataset"
ANSWER = re.compile(r"Answer:\s*(-?\d+)\s*$", re.MULTILINE)
INSTRUCTIONS = (
    "Solve the problem. Show brief working, then finish with a final line of the form "
    "'Answer: <integer>'."
)


def load_jsonl(path):
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def extract_answer(text):
    """The integer on the last 'Answer:' line, or None."""
    text = text.split("<|im_end|>")[0]
    matches = ANSWER.findall(text)
    return int(matches[-1]) if matches else None


def math_reward(text, expected):
    got = extract_answer(text)
    if got is None:
        return 0.0, False
    return (1.0, True) if got == int(expected) else (0.1, False)


class MathEnv(EnvironmentSingleTurn):
    def __init__(self, split="train"):
        self.dataset = load_jsonl(DATASET_DIR / f"{split}.jsonl")

    def build_prompt_messages(self, example: TaskExample, prompt_text: str):
        return [{"role": "user", "content": f"{INSTRUCTIONS}\n\n{example.input}"}]

    def score_response(self, example: TaskExample, response_text: str) -> RewardResult:
        score, correct = math_reward(response_text, example.metadata["answer"])
        return RewardResult(
            score=score, success=correct, threshold=1.0, metadata={"correct": float(correct)}
        )


def load_environment(split: str = "train", **_kwargs) -> MathEnv:
    return MathEnv(split=split)
