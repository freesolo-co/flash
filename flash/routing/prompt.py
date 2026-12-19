"""The router scorer prompt, shared verbatim by serving (routing decisions) and training (scorer SFT).

The scorer is asked, for one candidate model and one request, whether the candidate can answer as
well as the reference (the router's ``current`` model). It replies with a single ``Y`` or ``N``;
serving reads P(Y) / (P(Y) + P(N)) from the top logprobs of that one token.
"""

from __future__ import annotations

import json
from typing import Any

SYSTEM_PROMPT = (
    "You decide whether a candidate model can answer a request as well as the reference model. "
    "Reply with only Y or N."
)
# The request is rendered as `role: content` lines and only its last MAX_REQUEST_CHARS characters
# are kept, so the most recent turns (the ones being answered) always survive truncation.
MAX_REQUEST_CHARS = 6000


def supports_text_routing(body: dict[str, Any]) -> bool:
    """Only route requests the scorer and pairwise judge can both see in full."""
    for message in body.get("messages") or []:
        if not isinstance(message, dict) or message.get("audio") is not None:
            return False
        content = message.get("content")
        if content is None or isinstance(content, str):  # tool calls can have null content
            continue
        if not isinstance(content, list):
            return False
        for part in content:
            if isinstance(part, str):
                continue
            if not (
                isinstance(part, dict)
                and part.get("type", "text") in ("text", "input_text", "output_text")
                and isinstance(part.get("text"), str)
            ):
                return False
    return True


def _content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict):
                if isinstance(part.get("text"), str):
                    parts.append(part["text"])
                else:
                    parts.append(f"[{part.get('type') or 'part'}]")
            elif isinstance(part, str):
                parts.append(part)
        return "\n".join(part for part in parts if part)
    return json.dumps(content, ensure_ascii=False, sort_keys=True)


def _function_name(item: Any) -> str:
    if not isinstance(item, dict):
        return ""
    function = item.get("function")
    name = function.get("name") if isinstance(function, dict) else item.get("name")
    return name if isinstance(name, str) else ""


def tool_names(tools: Any) -> list[str]:
    """The names of the request's tool schemas, in declaration order."""
    if not isinstance(tools, list):
        return []
    return [name for name in (_function_name(tool) for tool in tools) if name]


def render_request(body: dict[str, Any], *, limit: int = MAX_REQUEST_CHARS) -> str:
    """The request as `role: content` lines, tool schema names first, at most ``limit`` chars.

    The tools line is kept whole; the messages fill the rest of the budget from the end.
    """
    names = tool_names(body.get("tools"))
    header = f"tools: {', '.join(names)}" if names else ""
    lines = []
    for message in body.get("messages") or []:
        if not isinstance(message, dict):
            continue
        text = _content_text(message.get("content"))
        calls = [_function_name(call) for call in message.get("tool_calls") or []]
        calls = [name for name in calls if name]
        if calls:
            text = (text + "\n" if text else "") + f"tool calls: {', '.join(calls)}"
        lines.append(f"{message.get('role') or 'user'}: {text}")
    rendered = "\n".join(lines)
    if header:
        header = header[:limit]
        room = max(0, limit - len(header) - 1)
        tail = rendered[-room:] if room else ""
        return f"{header}\n{tail}" if tail else header
    return rendered[-limit:] if limit else ""


def scorer_user_prompt(candidate_model: str, current_model: str, body: dict[str, Any]) -> str:
    return (
        f"Candidate model: {candidate_model}\nReference model: {current_model}\n\n"
        f"Request:\n{render_request(body)}"
    )


def scorer_messages(
    candidate_model: str, current_model: str, body: dict[str, Any]
) -> list[dict[str, str]]:
    """The scorer chat messages for one (candidate, request) pair."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": scorer_user_prompt(candidate_model, current_model, body)},
    ]
