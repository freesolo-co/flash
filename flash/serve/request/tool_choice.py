"""openai `tool_choice` normalization and the decoding constraint that enforces it.

`auto` lets the model decide and `none` disables the declared tools. `required` and a named
function force a call: generation is constrained to complete qwen3-coder calls (to any declared
tool, or only the named one), the parser reads them like an `auto` call, and an answer that still
ends without a valid call fails instead of returning as text.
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

_CHOICE_ERROR = (
    "tool_choice must be auto, none, required, "
    '{"type": "function", "function": {"name": <declared tool name>}}, '
    '{"type": "custom", "custom": {"name": <declared tool name>}}, or '
    '{"type": "allowed_tools", "allowed_tools": {"mode": "auto" | "required", "tools": [...]}}'
)


def tool_reference_name(value: object) -> str | None:
    """the name in an openai tool reference: a named function or custom tool, else None."""

    if type(value) is not dict:
        return None
    kind = value.get("type")
    if type(kind) is not str or kind not in {"function", "custom"}:
        return None
    if set(value) == {"type", "name"}:  # the flat form some openai clients send
        name = value["name"]
    elif (
        set(value) == {"type", kind} and type(value[kind]) is dict and set(value[kind]) == {"name"}
    ):
        name = value[kind]["name"]
    else:
        return None
    return name if type(name) is str and name else None


def allowed_tool_names(
    value: object, *, error_type: type[Exception] = ValueError
) -> tuple[str, tuple[str, ...]] | None:
    """the mode and names of an `allowed_tools` choice, or None for any other choice."""

    if type(value) is not dict or value.get("type") != "allowed_tools":
        return None
    allowed = value.get("allowed_tools")
    if (
        set(value) != {"type", "allowed_tools"}
        or type(allowed) is not dict
        or set(allowed) != {"mode", "tools"}
        or type(allowed["mode"]) is not str
        or allowed["mode"] not in {"auto", "required"}
        or type(allowed["tools"]) is not list
        or not allowed["tools"]
    ):
        raise error_type(_CHOICE_ERROR)
    names = tuple(tool_reference_name(item) for item in allowed["tools"])
    if any(name is None for name in names):
        raise error_type(_CHOICE_ERROR)
    return allowed["mode"], tuple(dict.fromkeys(name for name in names if name is not None))


def normalize_tool_choice(
    value: object, tool_names: Sequence[str] | None, *, error_type: type[Exception] = ValueError
) -> ToolChoice:
    """return the canonical choice, rejecting a named function that is not declared.

    a named custom tool is forced exactly like a named function, so both canonicalize to the
    function form. `allowed_tools` is resolved by the caller before this point, because it also
    narrows the declared tools.
    """

    if type(value) is str and value in {"auto", "none", "required"}:
        return value
    name = tool_reference_name(value)
    if name is None:
        raise error_type(_CHOICE_ERROR)
    if tool_names is not None and name not in tool_names:
        raise error_type(f"tool_choice names function {name!r}, which is not a declared tool")
    return {"type": "function", "function": {"name": name}}


def tool_names(tools: Sequence[Any] | None) -> tuple[str, ...] | None:
    """declared names from normalized `FunctionTool`s or their openai wire dicts."""

    if tools is None:
        return None
    return tuple(t[t["type"]]["name"] if isinstance(t, Mapping) else t.name for t in tools)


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
    """the declarations to parse the answer against: only the chosen one under a named choice.

    the prompt still shows every tool, but the parser cannot return a call to a name it was not
    given, so a named choice never yields another tool's call whatever the model wrote.
    """

    if tools is None or not isinstance(tool_choice, Mapping):
        return tools
    chosen = tool_choice["function"]["name"]
    return [t for t, name in zip(tools, tool_names(tools) or (), strict=True) if name == chosen]


def require_tool_call(
    forced: bool, finish_reason: str, *, error_type: type[Exception] = RuntimeError
) -> None:
    """fail a forced choice that stopped without a valid call.

    the grammar forces complete calls but not valid ones (a required argument may be missing, a
    value may not coerce), and the parser reads those as text. a `length` finish already says the
    answer was cut short, so only `stop` is checked.
    """

    if forced and finish_reason == "stop":
        raise error_type(
            "the model ended a required or named tool_choice without a valid tool call"
        )


def tool_choice_structured_outputs(
    tools: Sequence[Any] | None, tool_choice: object, *, parallel: bool | None = True
) -> dict[str, Any] | None:
    """the structured-outputs regex that forces a call, or none when nothing is forced.

    the answer must be one or more complete `<tool_call>` blocks naming a forced function, with any
    leading whitespace (the reasoning parser hands over the text after `</think>`). declared names
    are `[A-Za-z0-9_-]`, so they join into the alternation verbatim. the parser reads a closer
    followed (after whitespace) by the next opener as a boundary, so a value may only contain one
    that is followed by text that cannot open anything (`</parameter> b`), which keeps the grammar's
    boundaries and the parser's identical.
    """

    names = forced_tool_names(tools, tool_choice)
    if not names:
        return None
    text = _text_without(PARAMETER_END)
    value = rf"{text}({PARAMETER_END}\s*[^\s<]{text})*"
    parameter = rf"{PARAMETER_START}[^>\n]+>\n{value}\n{PARAMETER_END}\n"
    call = (
        rf"{TOOL_CALL_START}\n{FUNCTION_START}({'|'.join(names)})>\n({parameter})*"
        rf"{FUNCTION_END}\n{TOOL_CALL_END}"
    )
    # `parallel_tool_calls=false` forces exactly one call rather than one or more.
    repeat = "+" if parallel is not False else ""
    return {"regex": rf"\s*({call}\s*){repeat}"}


def _text_without(marker: str) -> str:
    """regex for text that never contains ``marker``, spelled as an automaton (no lookahead).

    ``marker``'s first character must not recur in it, so seeing it again simply restarts the
    match; any other mismatch returns to free text, and only completing the marker is refused.
    """

    head, rest = marker[0], marker[1:]
    prefix = ""
    for char in reversed(rest[:-1]):
        prefix = f"({char}{prefix})?"
    resolve = f"[^{head}{rest[-1]}]"
    for char in reversed(rest[:-1]):
        resolve = f"([^{head}{char}]|{char}{resolve})"
    restarts = f"({prefix}{head})*"
    return f"([^{head}]|{head}{restarts}{resolve})*({head}{restarts}{prefix})?"
