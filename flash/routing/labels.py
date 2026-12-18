"""Labels of a routing round: the pairwise judge prompt and verdict, and the scorer's P(Y).

Pure: no I/O. The judge compares a candidate's answer with the current model's logged answer to
the same request and labels the pair Y when the candidate's is at least as good.
"""

from __future__ import annotations

import json
import math
from typing import Any

from flash.routing.prompt import render_request

JUDGE_SYSTEM_PROMPT = (
    "You compare two answers to the same request. Answer A comes from the reference model the "
    "user relies on today; answer B comes from a candidate model. Decide whether B is at least "
    "as good as A for the user: correct, complete, following every instruction and format "
    "requirement, and calling the right tools with the right arguments where tools are used. "
    "Style differences that do not matter to the user are not a reason to prefer A. Respond with "
    'a JSON object only: {"verdict": "A"} when A is better, {"verdict": "B"} when B is better, '
    'or {"verdict": "tie"} when they are equally good.'
)
JUDGE_REQUEST_CHARS = 12_000
JUDGE_ANSWER_CHARS = 8_000
_VERDICTS = {"a": False, "b": True, "tie": True}


def judge_messages(request: dict[str, Any], reference: str, candidate: str) -> list[dict]:
    user = (
        f"Request:\n{render_request(request, limit=JUDGE_REQUEST_CHARS)}\n\n"
        f"Answer A (reference):\n{reference[-JUDGE_ANSWER_CHARS:]}\n\n"
        f"Answer B (candidate):\n{candidate[-JUDGE_ANSWER_CHARS:]}"
    )
    return [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def parse_verdict(content: str) -> bool:
    """True when the candidate is at least as good; ValueError on an unreadable verdict."""
    text = (content or "").strip()
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()
    try:
        verdict = json.loads(text).get("verdict")
    except (ValueError, AttributeError):
        raise ValueError("judge returned no JSON verdict") from None
    label = _VERDICTS.get(str(verdict).strip().lower())
    if label is None:
        raise ValueError(f"judge returned an unknown verdict {verdict!r}")
    return label


def yes_probability(response: Any) -> float:
    """P(Y) / (P(Y) + P(N)) from the top logprobs of a one-token scorer response.

    Read exactly as serving reads it (flash.serving.src.routing.decision): tokens compared after
    stripping whitespace, case kept. A response with neither Y nor N among its top tokens raises,
    as serving then routes to current; the candidate is not routed to on that request.
    """
    try:
        top = response["choices"][0]["logprobs"]["content"][0].get("top_logprobs") or []
    except (KeyError, IndexError, TypeError, AttributeError):
        raise ValueError("scorer response carries no logprobs") from None
    yes = no = 0.0
    for entry in top:
        if not isinstance(entry, dict) or not isinstance(entry.get("logprob"), (int, float)):
            continue
        token = str(entry.get("token") or "").strip()
        if token == "Y":
            yes += math.exp(entry["logprob"])
        elif token == "N":
            no += math.exp(entry["logprob"])
    if yes + no <= 0:
        raise ValueError("scorer put no probability on Y or N")
    return yes / (yes + no)
