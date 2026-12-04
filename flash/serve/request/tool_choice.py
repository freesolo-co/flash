"""openai `tool_choice` normalization and the decoding constraint that enforces it.

`auto` lets the model decide, `none` disables the declared tools, and `required` or a named
function force a call. forcing is enforced by generation rather than hoped for: the answer is
constrained with a structured-outputs regex that only fixes the opening of the model's own
qwen3-coder tool-call block. everything after the function name stays unconstrained, so the
model writes its trained xml format and the existing strict parser reads it exactly as it reads
an `auto` call.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from flash.serve.request.text_scan import FUNCTION_START, TOOL_CALL_START

ToolChoice = str | dict[str, Any]

TOOL_CHOICE_MODES = frozenset({"auto", "none", "required"})
_CHOICE_ERROR = (
    "tool_choice must be auto, none, required, or "
    '{"type": "function", "function": {"name": <declared tool name>}}'
)


def normalize_tool_choice(
    value: object,
    tool_names: Sequence[str] | None,
    *,
    error_type: type[Exception] = ValueError,
) -> ToolChoice:
    """return the canonical choice, rejecting a named function that is not declared."""

    if type(value) is str:
        if value in TOOL_CHOICE_MODES:
            return value
        raise error_type(_CHOICE_ERROR)
    if type(value) is not dict or set(value) != {"type", "function"}:
        raise error_type(_CHOICE_ERROR)
    function = value["function"]
    if value["type"] != "function" or type(function) is not dict or set(function) != {"name"}:
        raise error_type(_CHOICE_ERROR)
    name = function["name"]
    if type(name) is not str or not name:
        raise error_type(_CHOICE_ERROR)
    if tool_names is not None and name not in tool_names:
        raise error_type(f"tool_choice names function {name!r}, which is not a declared tool")
    return {"type": "function", "function": {"name": name}}


def tool_names(tools: Sequence[Any] | None) -> tuple[str, ...] | None:
    """declared names from normalized `FunctionTool`s or their openai wire dicts."""

    if tools is None:
        return None
    names: list[str] = []
    for tool in tools:
        if isinstance(tool, Mapping):
            names.append(tool["function"]["name"])
        else:
            names.append(tool.name)
    return tuple(names)


def forced_tool_names(tools: Sequence[Any] | None, tool_choice: object) -> tuple[str, ...] | None:
    """the functions one of which the answer must call, or none when calling is optional."""

    if tools is None:
        return None
    if tool_choice == "required":
        return tool_names(tools)
    if isinstance(tool_choice, Mapping):
        return (tool_choice["function"]["name"],)
    return None


def tool_choice_structured_outputs(
    tools: Sequence[Any] | None, tool_choice: object
) -> dict[str, Any] | None:
    """the structured-outputs spec that forces a tool call, or none when nothing is forced.

    declared names are `[A-Za-z0-9_-]` identifiers, none of which is a regex metacharacter outside
    a character class, so they join into the alternation verbatim. leading whitespace is allowed
    because a reasoning parser hands the grammar the answer from the token after `</think>`, and
    the model separates the two with newlines. `[\\s\\S]*` then accepts any remaining text,
    including further parallel calls and the end of the turn.
    """

    names = forced_tool_names(tools, tool_choice)
    if not names:
        return None
    alternatives = "|".join(names)
    return {"regex": rf"\s*{TOOL_CALL_START}\n{FUNCTION_START}({alternatives})>\n[\s\S]*"}
