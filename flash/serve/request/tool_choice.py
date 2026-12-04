"""openai `tool_choice` normalization and the decoding constraint that enforces it.

`auto` lets the model decide, `none` disables the declared tools, and `required` or a named
function force a call. forcing is enforced by generation rather than hoped for: the answer is
constrained with a structured-outputs regex that admits only complete calls in the model's own
qwen3-coder tool-call format -- to any declared tool for `required`, to the named one otherwise --
so the strict parser reads them exactly as it reads an `auto` call, and the turn cannot end
before a call does.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from flash.serve.request.text_scan import (
    FUNCTION_END,
    FUNCTION_START,
    PARAMETER_END,
    PARAMETER_START,
    TOOL_CALL_END,
    TOOL_CALL_START,
)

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


def parse_tools(tools: Sequence[Any] | None, tool_choice: object) -> Sequence[Any] | None:
    """the declarations the answer is parsed against: only the named one under a named choice.

    the prompt still shows every declared tool, but a named choice must never return a call to
    another one. the decoding constraint steers generation toward that, and parsing against the
    chosen declaration alone is what guarantees it: whatever the text, the parser cannot emit a
    call to a name it was not given.
    """

    if tools is None or not isinstance(tool_choice, Mapping):
        return tools
    chosen = tool_choice["function"]["name"]
    names = tool_names(tools) or ()
    return [tool for tool, name in zip(tools, names, strict=True) if name == chosen]


def tool_choice_structured_outputs(
    tools: Sequence[Any] | None, tool_choice: object
) -> dict[str, Any] | None:
    """the structured-outputs spec that forces a tool call, or none when nothing is forced.

    declared names are `[A-Za-z0-9_-]` identifiers, none of which is a regex metacharacter outside
    a character class, so they join into the alternation verbatim. leading whitespace is allowed
    because a reasoning parser hands the grammar the answer from the token after `</think>`, and
    the model separates the two with newlines.
    """

    names = forced_tool_names(tools, tool_choice)
    if not names:
        return None
    return {"regex": _complete_calls_only(names)}


def _complete_calls_only(names: Sequence[str]) -> str:
    """Regex for an answer made only of one or more complete calls to the given functions.

    The answer is spelled out structurally -- ``<tool_call>\\n<function=NAME>\\n`` blocks of
    ``<parameter=P>\\nVALUE\\n</parameter>\\n`` entries closed by ``</function>\\n</tool_call>``
    -- rather than fixing only the opening. A bare opening followed by prose would otherwise satisfy
    the constraint, end the turn, and parse as no call at all. Every call names one of ``names``,
    which binds a named choice at each call boundary. A parameter value stays free text, so a
    ``write_file`` call whose content quotes ``<function=weather>`` is still generable and parses as
    one ``write_file`` call, except that it cannot contain ``</parameter>``: the parser treats any
    such closer followed by the next opener as a real boundary, newline or not, so the only closers
    in a constrained answer are the structural ones and the two read the same calls. Parameter
    names are left to the parser's declaration check, and ``parse_tools`` keeps the parser to the
    chosen declaration under a named choice regardless.
    """
    alternatives = "|".join(names)
    value = _text_without(PARAMETER_END)
    parameter = rf"{PARAMETER_START}[^>\n]+>\n{value}\n{PARAMETER_END}\n"
    call = (
        rf"{TOOL_CALL_START}\n{FUNCTION_START}({alternatives})>\n({parameter})*"
        rf"{FUNCTION_END}\n{TOOL_CALL_END}"
    )
    return rf"\s*({call}\s*)+"


def _text_without(marker: str) -> str:
    """Regex for any text that does not contain ``marker``, without lookahead.

    The grammar backend has none, so this is the matching automaton spelled out: outside the
    marker's first character text is free; that character starts tracking the rest, a repeat of it
    restarts the tracking (it occurs only first in the marker), any other mismatch returns to free
    text, and completing the marker is the one thing not allowed. A trailing partial match is fine.
    """

    first, rest = marker[0], marker[1:]
    if first in rest or not rest:
        raise AssertionError("marker must be longer than one character and start uniquely")

    def literal(char: str) -> str:
        if char in "]^\\-[":
            raise AssertionError(f"unsupported marker character {char!r}")
        return r"\n" if char == "\n" else char

    head = literal(first)
    prefix = ""
    for char in reversed(rest[:-1]):
        prefix = f"({literal(char)}{prefix})?"
    resolve = f"[^{head}{literal(rest[-1])}]"
    for char in reversed(rest[:-1]):
        resolve = f"([^{head}{literal(char)}]|{literal(char)}{resolve})"
    restarts = f"({prefix}{head})*"
    return f"([^{head}]|{head}{restarts}{resolve})*({head}{restarts}{prefix})?"
