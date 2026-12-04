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

__all__ = ["sft_row_tools", "sft_template_kwargs"]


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
