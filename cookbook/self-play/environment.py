"""Nim positions for multi-agent self-play (self_play.py) and a single-move scorer.

Game: a pile of sticks; players alternate taking 1, 2 or 3; whoever takes the last stick wins.
The winning move from a pile of n is to take n % 4 (when that is nonzero), leaving a multiple of
four. Rows are positions {"input": prompt, "metadata": {"pile": n}}.

score_response grades one move: 1.0 for the winning move (or any legal move from a losing
position), 0.3 for another legal move, 0.0 for an illegal or unparsable reply. self_play.py
uses the game helpers below to play whole games of the policy against itself.
"""

from __future__ import annotations

import re

from freesolo.datasets.types import TaskExample
from freesolo.environments import EnvironmentSingleTurn, RewardResult

MOVE = re.compile(r"take\s*:?\s*([0-9]+)", re.IGNORECASE)
MAX_TAKE = 3


def move_prompt(pile, player):
    return (
        f"We are playing Nim. There are {pile} sticks in the pile. On each turn a player takes "
        f"1, 2 or 3 sticks, and whoever takes the last stick wins. You are player {player} and "
        "it is your turn. Reply with only 'Take: <number>'."
    )


def parse_move(text, pile):
    """The number of sticks taken, or None for an unparsable or illegal move."""
    match = MOVE.search(text.split("<|im_end|>")[0])
    if match is None:
        return None
    take = int(match.group(1))
    return take if 1 <= take <= min(MAX_TAKE, pile) else None


def move_score(text, pile):
    take = parse_move(text, pile)
    if take is None:
        return 0.0
    if pile % 4 == 0 or take == pile % 4:
        return 1.0
    return 0.3


class NimEnv(EnvironmentSingleTurn):
    def __init__(self, split="train"):
        piles = range(5, 21) if split == "train" else range(21, 29)
        self.dataset = [
            {
                "input": move_prompt(pile, "A"),
                "output": f"Take: {pile % 4 or 1}",
                "metadata": {"pile": pile},
            }
            for pile in piles
        ]

    def build_prompt_messages(self, example: TaskExample, prompt_text: str):
        return [{"role": "user", "content": example.input}]

    def score_response(self, example: TaskExample, response_text: str) -> RewardResult:
        return RewardResult(
            score=move_score(response_text, example.metadata["pile"]), threshold=1.0
        )


def load_environment(split: str = "train", **_kwargs) -> NimEnv:
    return NimEnv(split=split)
