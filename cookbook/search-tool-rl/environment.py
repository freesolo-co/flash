"""Search-augmented QA (Search-R1 style) with a native tool: multi-turn GRPO.

The model sees a question about an invented town and one declared tool, `search(query)`,
backed by a small local corpus (dataset/corpus.jsonl, BM25-free keyword overlap so it needs no
dependencies). Flash renders the tool with the chat template's own `tools=` and parses calls
with the serving parser; this environment only executes them. The episode ends when the model
answers without calling a tool, or after MAX_TURNS assistant turns.

Reward (a pure function of the transcript):

* 1.0  final reply contains "Answer: <gold>" (case-insensitive);
* 0.2  wrong or missing answer, but the model searched at least once (shaping for cold start);
* 0.0  otherwise.

`metadata.correct` is the clean success bit; `metadata.searches` counts tool calls.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from freesolo.datasets.types import TaskExample
from freesolo.environments import (
    EnvironmentEpisode,
    EnvironmentMultiTurn,
    EnvironmentStepResult,
    RewardResult,
)

DATASET_DIR = Path(__file__).parent / "dataset"
MAX_TURNS = 4
TOP_K = 2
SYSTEM = (
    "You answer questions about towns using the search tool. Search first, then reply with a "
    "final line 'Answer: <answer>' and no tool call."
)
SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search",
        "description": "Search the town encyclopedia. Returns the most relevant passages.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "keywords to look up"}},
            "required": ["query"],
            "additionalProperties": False,
        },
    },
}
WORD = re.compile(r"[a-z0-9]+")


def load_jsonl(path):
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


CORPUS = load_jsonl(DATASET_DIR / "corpus.jsonl")


def search(query, k=TOP_K):
    """The k passages sharing the most words with the query (ties keep corpus order)."""
    terms = set(WORD.findall(str(query).lower()))
    scored = [(len(terms & set(WORD.findall(doc["text"].lower()))), doc) for doc in CORPUS]
    hits = [doc for score, doc in sorted(scored, key=lambda pair: -pair[0]) if score > 0][:k]
    return "\n".join(f"[{doc['id']}] {doc['text']}" for doc in hits) or "No results."


def run_call(call):
    if call["function"]["name"] != "search":
        return f"Unknown tool {call['function']['name']!r}."
    try:
        arguments = json.loads(call["function"]["arguments"] or "{}")
    except json.JSONDecodeError:
        return "Arguments must be a JSON object with a query string."
    return search(arguments.get("query", ""))


def answer_is_correct(text, gold):
    text = text.split("<|im_end|>")[0]
    lines = [line for line in text.lower().splitlines() if line.strip().startswith("answer:")]
    return bool(lines) and gold.lower() in lines[-1]


class SearchEnv(EnvironmentMultiTurn):
    tool_schemas = (SEARCH_TOOL,)

    def __init__(self, split="train"):
        self.dataset = load_jsonl(DATASET_DIR / f"{split}.jsonl")

    def start_episode(self, example: TaskExample, prompt_text: str):
        return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": example.input}]

    def max_episode_turns(self, example: TaskExample) -> int:
        return MAX_TURNS

    def step_episode(self, example, messages, assistant_response):
        calls = messages[-1].get("tool_calls") or []
        replies = tuple(
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "name": call["function"]["name"],
                "content": run_call(call),
            }
            for call in calls
        )
        return EnvironmentStepResult(
            done=not replies, messages=replies, final_response_text=assistant_response
        )

    def score_episode(self, example: TaskExample, episode: EnvironmentEpisode) -> RewardResult:
        searches = sum(1 for message in episode.messages if message.get("role") == "tool")
        correct = answer_is_correct(episode.response_text, example.metadata["answer"])
        score = 1.0 if correct else (0.2 if searches else 0.0)
        return RewardResult(
            score=score,
            success=correct,
            threshold=1.0,
            metadata={"correct": float(correct), "searches": float(searches)},
        )


def load_environment(split: str = "train", **_kwargs) -> SearchEnv:
    return SearchEnv(split=split)
