"""tool declarations an SFT row trains against.

A tool-calling agent is served with ``tools=``, and the chat template renders those declarations
into the prompt (Qwen3.5 prepends a ``# Tools`` block to the system turn). A row rendered without
them trains on a prompt the deployed adapter never sees. A row may therefore carry ``tools`` -- the
same per-example field as OpenAI fine-tuning data -- which is validated and normalized exactly as a
chat request's ``tools`` are (``text_tokenizer`` renders ``tools_wire(normalize_tools(...))``), then
rendered into every training view of the row -- text and image rows alike (an image row passes them
to the processor's render too). A row without ``tools`` renders as before.
"""

from __future__ import annotations

from typing import Any

from flash.content.training_template import training_template_kwargs as sft_template_kwargs
from flash.serve.request.tool_calls import normalize_tools, tools_wire

__all__ = ["decode_inkling_arguments", "sft_row_tools", "sft_template_kwargs"]


def decode_inkling_arguments(messages: list[dict], *, row_id: Any = None) -> list[dict]:
    """Inkling uses tojson for every argument, so preserve JSON types even for scalars.

    The Qwen renderer needs pre-stringified booleans and nulls, but that would teach Inkling
    to pass strings ("true", "null") in place of the authored JSON values.
    """
    from flash.serve.request.exact_json import _decode_json_object, _native_json_value

    decoded = []
    for index, message in enumerate(messages):
        calls = message.get("tool_calls")
        if calls is not None:
            path = f"sft row id {row_id!r} messages[{index}].tool_calls"
            if not isinstance(calls, list):
                raise ValueError(f"{path} must be a list")
            converted = []
            for position, call in enumerate(calls):
                function = call.get("function") if isinstance(call, dict) else None
                if not isinstance(function, dict):
                    raise ValueError(f"{path}[{position}].function must be an object")
                arguments = function.get("arguments", {})
                try:
                    if isinstance(arguments, str):
                        arguments = _native_json_value(_decode_json_object(arguments))
                    if not isinstance(arguments, dict):
                        raise ValueError("arguments are not an object")
                except ValueError as exc:
                    raise ValueError(
                        f"{path}[{position}].function.arguments must be a JSON object "
                        f"representable by Inkling: {exc}"
                    ) from exc
                converted.append({**call, "function": {**function, "arguments": arguments}})
            message = {**message, "tool_calls": converted}
        decoded.append(message)
    return decoded


def sft_row_tools(example) -> list[dict[str, Any]] | None:
    """The row's tools in the form serving renders them, or None when it declares none."""
    if not isinstance(example, dict) or example.get("tools") is None:
        return None
    try:
        tools = normalize_tools(example["tools"])
    except ValueError as exc:
        raise ValueError(f"sft tools: {exc}") from exc
    if any(tool.custom for tool in tools):
        # serving renders a custom tool as a one-string function; a training render of the raw
        # custom declaration would teach a prompt serving never shows.
        raise ValueError(
            "sft tools: custom tools are supported for serving only; to train, declare the tool as a function with one string parameter, which is how serving shows a custom tool to the model"
        )
    return tools_wire(tools)
