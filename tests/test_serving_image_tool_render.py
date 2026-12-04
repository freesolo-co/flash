"""image-bearing tool requests render the text path's prompt plus image placeholders, in both stacks.

the real qwen3.5 chat template renders both paths offline: the multimodal path through
transformers' own `ProcessorMixin.apply_chat_template`, and the text path through a tokenizer
whose ids are characters, so both renderings are compared as text.
"""

from __future__ import annotations

import asyncio
import base64
import io
from pathlib import Path
from types import MethodType, SimpleNamespace
from typing import Any

import pytest
from PIL import Image

pytest.importorskip("transformers")

from transformers.processing_utils import ProcessorMixin
from transformers.utils.chat_template_utils import render_jinja_template

TEMPLATE = (Path(__file__).parent / "fixtures/qwen3_5_9b_chat_template.jinja").read_text()
PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "weather",
            "description": "look up the weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
                "additionalProperties": False,
            },
        },
    }
]


def _data_uri() -> str:
    buffer = io.BytesIO()
    Image.new("RGB", (2, 2), (10, 20, 30)).save(buffer, format="PNG")
    return f"data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode()}"


def _messages(*, with_image: bool, block_history: bool = False) -> list[dict[str, Any]]:
    """``block_history`` spells every turn as content blocks, as `flash env eval` sends image cases."""
    question = "what is the weather in the city shown?"
    user: Any = question
    if with_image:
        user = [
            {"type": "image_url", "image_url": {"url": _data_uri()}},
            {"type": "text", "text": question},
        ]
    history = [
        {"role": "user", "content": user},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "weather", "arguments": '{"city":"Paris"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
    ]
    if block_history:
        history[1]["content"] = [{"type": "text", "text": ""}]
        history[2]["content"] = [{"type": "text", "text": "sunny"}]
    return history


def _text_equivalent(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """the same conversation with the image replaced by the placeholder the template emits."""

    first = dict(messages[0])
    first["content"] = PLACEHOLDER + first["content"][1]["text"]
    return [first, *_messages(with_image=False)[1:]]


def _processor() -> Any:
    processor = SimpleNamespace(
        chat_template=TEMPLATE,
        tokenizer=SimpleNamespace(special_tokens_map={}),
    )
    processor.apply_chat_template = MethodType(ProcessorMixin.apply_chat_template, processor)
    return processor


class _CharTokenizer:
    """renders the real template on the text path and encodes each character as one id."""

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **kwargs):
        kwargs.pop("return_dict", None)
        tools = kwargs.pop("tools", None)
        rendered = render_jinja_template(
            conversations=[messages],
            tools=tools,
            chat_template=TEMPLATE,
            add_generation_prompt=add_generation_prompt,
            **kwargs,
        )
        text = rendered[0][0] if isinstance(rendered, tuple) else rendered
        text = text[0] if isinstance(text, list) else text
        return [ord(character) for character in text] if tokenize else text


def _decode(token_ids: list[int]) -> str:
    return "".join(chr(token_id) for token_id in token_ids)


def _assert_tool_image_prompt(image_prompt: str, text_prompt: str) -> None:
    assert image_prompt == text_prompt
    assert "<tools>" in image_prompt
    assert '"name": "weather"' in image_prompt
    assert "look up the weather" in image_prompt
    assert PLACEHOLDER in image_prompt
    # the historical call's string arguments were converted to the object the template renders.
    assert "<function=weather>\n<parameter=city>\nParis\n</parameter>" in image_prompt
    assert "<tool_response>\nsunny\n</tool_response>" in image_prompt


@pytest.mark.parametrize("block_history", [False, True], ids=["plain-history", "block-history"])
@pytest.mark.parametrize("thinking", [False, True])
def test_packaged_image_tool_prompt_equals_text_prompt_with_placeholders(
    thinking: bool, block_history: bool
) -> None:
    from flash.serve.runtime import EngineConfig, GenerationRequest
    from flash.serve.runtime.prompt import PromptPreparer

    preparer = PromptPreparer(
        EngineConfig(model="model", image_limit=4), _CharTokenizer(), _processor()
    )
    image_messages = _messages(with_image=True, block_history=block_history)
    choice = "required" if block_history else "auto"
    tool_controls = {"tools": TOOLS, "tool_choice": choice, "parallel_tool_calls": True}
    image_request = GenerationRequest(messages=image_messages, **tool_controls)
    text_request = GenerationRequest(messages=_text_equivalent(image_messages), **tool_controls)

    prepared = asyncio.run(preparer.prepare(image_request, thinking))
    try:
        image_prompt = prepared.value["prompt"]
        assert len(prepared.images) == 1
        assert prepared.value["multi_modal_data"]["image"] is prepared.images[0]
    finally:
        prepared.close()
    text_prompt = _decode(
        asyncio.run(preparer.prepare(text_request, thinking)).value["prompt_token_ids"]
    )
    _assert_tool_image_prompt(image_prompt, text_prompt)


@pytest.mark.parametrize("block_history", [False, True], ids=["plain-history", "block-history"])
@pytest.mark.parametrize("thinking", [False, True])
def test_hosted_image_tool_prompt_equals_text_prompt_with_placeholders(
    thinking: bool, block_history: bool
) -> None:
    from flash.serving.src.engine.lora_engine import _LoraEngineImpl
    from flash.serving.src.io.openai_request import OpenAIGenerateRequest

    engine = object.__new__(_LoraEngineImpl)
    engine.base_model = "Qwen/Qwen3.5-9B"
    engine.processor = _processor()
    engine.tokenizer = _CharTokenizer()
    engine._prompt_token_cache = None
    engine._prompt_cache_size = 0
    image_messages = _messages(with_image=True, block_history=block_history)
    choice = "required" if block_history else "auto"
    tool_controls = {"tools": TOOLS, "tool_choice": choice, "parallel_tool_calls": True}
    image_payload = OpenAIGenerateRequest.model_validate(
        {"model_id": "adapter", "messages": image_messages, **tool_controls}
    )
    text_payload = OpenAIGenerateRequest.model_validate(
        {"model_id": "adapter", "messages": _text_equivalent(image_messages), **tool_controls}
    )

    prompt_input = asyncio.run(engine._prepare_prompt_input(image_payload, thinking))
    try:
        image_prompt = prompt_input["prompt"]
        assert set(prompt_input) == {"prompt", "multi_modal_data"}
    finally:
        engine._close_prompt_images(prompt_input)
    text_prompt = _decode(engine._tokenize_prompt(text_payload, thinking))
    _assert_tool_image_prompt(image_prompt, text_prompt)
