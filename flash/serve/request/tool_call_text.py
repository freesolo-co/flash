"""OpenAI wire tool calls rendered back into the qwen3-coder text the serving parser reads."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from flash.serve.request.text_scan import (
    FUNCTION_END,
    FUNCTION_START,
    PARAMETER_END,
    PARAMETER_START,
    TOOL_CALL_END,
    TOOL_CALL_START,
)
from flash.serve.request.tool_calls import (
    _decode_json_object,
    _render_template_argument,
    _template_json_object,
)


def tool_call_block(name: str, decoded: Mapping[str, Any], rendered: Mapping[str, Any]) -> str:
    """One call in the template's call grammar; the replay check parses exactly this text."""
    return (
        f"{TOOL_CALL_START}{FUNCTION_START}{name}>"
        + "".join(
            f"{PARAMETER_START}{field}>\n{_render_template_argument(rendered[field])}\n"
            f"{PARAMETER_END}"
            for field in decoded
        )
        + f"{FUNCTION_END}{TOOL_CALL_END}"
    )


def render_tool_call_text(call: Mapping[str, Any]) -> str:
    """One OpenAI wire tool call as the text the serving parser reads back to the same call.

    Lets a structured call recovered from serving be handed back to code that, like training,
    works on the model's raw turn text.
    """
    function = call["function"]
    arguments = function["arguments"]
    return tool_call_block(
        function["name"], _decode_json_object(arguments), _template_json_object(arguments)
    )
