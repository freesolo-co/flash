"""openai custom tools: free-text `input` tools flash renders as one-string functions."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

TOOL_KIND_CUSTOM = "custom"


CUSTOM_TOOL_INPUT = "input"


_CUSTOM_TOOL_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {CUSTOM_TOOL_INPUT: {"type": "string"}},
    "required": [CUSTOM_TOOL_INPUT],
    "additionalProperties": False,
}


def _custom_format_note(format_: Mapping[str, Any] | None) -> str | None:
    """tell the model what a grammar-formatted custom tool input must match."""

    if not format_ or format_.get("type") != "grammar":
        return None
    grammar = format_["grammar"]
    return f"The input must match this {grammar['syntax']} grammar:\n{grammar['definition']}"


def _normalize_custom_format(
    value: object, path: str, error_type: type[Exception]
) -> dict[str, Any] | None:
    if value is None:
        return None
    if (
        type(value) is not dict
        or type(value.get("type")) is not str
        or value["type"]
        not in {
            "text",
            "grammar",
        }
    ):
        raise error_type(f"{path} must be a text or grammar format")
    if value["type"] == "text":
        return {"type": "text"}
    grammar = value.get("grammar")
    if (
        type(grammar) is not dict
        or type(grammar.get("syntax")) is not str
        or grammar["syntax"] not in {"lark", "regex"}
        or type(grammar.get("definition")) is not str
    ):
        raise error_type(f"{path}.grammar must have syntax lark or regex and a string definition")
    return {
        "type": "grammar",
        "grammar": {"syntax": grammar["syntax"], "definition": grammar["definition"]},
    }


def custom_tool_calls_as_functions(
    messages: list[Any], *, error_type: type[Exception] = ValueError
) -> list[Any]:
    """rewrite assistant history `custom` calls into the function form flash replays.

    a custom call's free-text input becomes the single `input` argument the template renders, so
    history and generation use the same grammar. any other message is returned unchanged.
    """

    rewritten: list[Any] = []
    for message in messages:
        calls = message.get("tool_calls") if type(message) is dict else None
        if type(calls) is not list or not any(
            type(call) is dict and call.get("type") == TOOL_KIND_CUSTOM for call in calls
        ):
            rewritten.append(message)
            continue
        converted = []
        for call in calls:
            if type(call) is dict and call.get("type") == TOOL_KIND_CUSTOM:
                custom = call.get(TOOL_KIND_CUSTOM)
                if (
                    set(call) != {"id", "type", TOOL_KIND_CUSTOM}
                    or type(custom) is not dict
                    or set(custom) != {"name", "input"}
                    or type(custom["input"]) is not str
                ):
                    raise error_type(
                        "custom tool calls must contain id, type, and custom name/input"
                    )
                call = {
                    "id": call["id"],
                    "type": "function",
                    "function": {
                        "name": custom["name"],
                        "arguments": json.dumps({CUSTOM_TOOL_INPUT: custom["input"]}),
                    },
                }
            converted.append(call)
        rewritten.append({**message, "tool_calls": converted})
    return rewritten
