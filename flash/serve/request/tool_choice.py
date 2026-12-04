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
    the model separates the two with newlines. For `required`, `[\\s\\S]*` then accepts any
    remaining text, including further parallel calls to any declared tool and the end of the turn;
    a named choice instead constrains the rest so every further call names the same function.
    """

    names = forced_tool_names(tools, tool_choice)
    if not names:
        return None
    alternatives = "|".join(names)
    opening = rf"\s*{TOOL_CALL_START}\n{FUNCTION_START}({alternatives})>\n"
    if isinstance(tool_choice, Mapping):
        # a named choice binds EVERY call, not just the first: after the forced opening, any
        # further `<function=` must name the same function, so a parallel call to another declared
        # tool cannot be generated (the parsers would otherwise return it as a real call).
        return {"regex": opening + _only_calls_to(names[0])}
    return {"regex": opening + r"[\s\S]*"}


def _only_calls_to(name: str) -> str:
    """Regex for any text in which every `<function=` occurrence is `<function={name}>`.

    The grammar backend has no lookahead, so "anything except `<function=` unless it names
    `name`" is spelled out as the matching automaton. Outside a `<` text is free. A `<` starts
    tracking `function=`: a partial match followed by another `<` restarts the tracking (`<` is
    only the marker's first character), a partial match followed by any other mismatching
    character returns to free text, and a completed `<function=` must continue with `{name}>`.
    Every other byte -- including `<` in argument values, as in `a < b` or `</parameter>` --
    stays allowed, and a trailing partial marker is accepted so the turn may end anywhere.
    """

    marker = FUNCTION_START[1:]  # "function="; FUNCTION_START begins with the only "<"
    if FUNCTION_START[0] != "<" or "<" in marker:
        raise AssertionError("tool-call marker must start with its only '<'")
    # a proper prefix of the marker (possibly empty), which a further "<" abandons.
    prefix = ""
    for char in reversed(marker[:-1]):
        prefix = f"({char}{prefix})?"
    # the character that resolves the match: a mismatch, or the completed marker plus the name.
    resolve = f"{name}>"
    for char in reversed(marker):
        resolve = f"([^<{char}]|{char}{resolve})"
    restarts = f"({prefix}<)*"
    return f"([^<]|<{restarts}{resolve})*(<{restarts}{prefix})?"
