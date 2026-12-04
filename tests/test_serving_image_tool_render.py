"""image tool requests render the text path's prompt plus image placeholders, in both stacks.

the real qwen3.5 template renders the image path through transformers' processor and the text
path through a tokenizer whose ids are characters, so the two compare as text.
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
WEATHER = {"type": "object", "properties": {"city": {"type": "string"}}}
CONTROLS = {
    "tools": [{"type": "function", "function": {"name": "weather", "parameters": WEATHER}}],
    "tool_choice": "required",
    "parallel_tool_calls": True,
}


def _messages(user: Any) -> list[dict[str, Any]]:
    call = {
        "id": "c1",
        "type": "function",
        "function": {"name": "weather", "arguments": '{"city":"Paris"}'},
    }
    return [
        {"role": "user", "content": user},
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
    ]


def _image_and_text_messages() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    buffer = io.BytesIO()
    Image.new("RGB", (2, 2), (10, 20, 30)).save(buffer, format="PNG")
    uri = f"data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode()}"
    image = [{"type": "image_url", "image_url": {"url": uri}}, {"type": "text", "text": "weather?"}]
    return _messages(image), _messages(PLACEHOLDER + "weather?")


def _processor() -> Any:
    processor = SimpleNamespace(
        chat_template=TEMPLATE, tokenizer=SimpleNamespace(special_tokens_map={})
    )
    processor.apply_chat_template = MethodType(ProcessorMixin.apply_chat_template, processor)
    return processor


class _CharTokenizer:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **kwargs):
        kwargs.pop("return_dict", None)
        rendered = render_jinja_template(
            conversations=[messages],
            chat_template=TEMPLATE,
            add_generation_prompt=add_generation_prompt,
            **kwargs,
        )
        text = rendered[0][0] if isinstance(rendered, tuple) else rendered
        text = text[0] if isinstance(text, list) else text
        return [ord(character) for character in text] if tokenize else text


def _decode(token_ids: list[int]) -> str:
    return "".join(chr(token_id) for token_id in token_ids)


def _packaged_prompts(image_messages, text_messages, thinking) -> tuple[str, str]:
    from flash.serve.runtime import EngineConfig, GenerationRequest
    from flash.serve.runtime.prompt import PromptPreparer

    preparer = PromptPreparer(
        EngineConfig(model="m", image_limit=4), _CharTokenizer(), _processor()
    )

    def prepare(messages):
        return asyncio.run(
            preparer.prepare(GenerationRequest(messages=messages, **CONTROLS), thinking)
        )

    prepared = prepare(image_messages)
    try:
        assert prepared.value["multi_modal_data"]["image"] is prepared.images[0]
        image_prompt = prepared.value["prompt"]
    finally:
        prepared.close()
    return image_prompt, _decode(prepare(text_messages).value["prompt_token_ids"])


def _hosted_prompts(image_messages, text_messages, thinking) -> tuple[str, str]:
    from flash.serving.src.engine.lora_engine import _LoraEngineImpl
    from flash.serving.src.io.openai_request import OpenAIGenerateRequest

    engine = object.__new__(_LoraEngineImpl)
    engine.base_model = "Qwen/Qwen3.5-9B"
    engine.processor, engine.tokenizer = _processor(), _CharTokenizer()
    engine._prompt_token_cache, engine._prompt_cache_size = None, 0

    def payload(messages):
        return OpenAIGenerateRequest.model_validate(
            {"model_id": "a", "messages": messages, **CONTROLS}
        )

    prompt_input = asyncio.run(engine._prepare_prompt_input(payload(image_messages), thinking))
    try:
        assert set(prompt_input) == {"prompt", "multi_modal_data"}
        image_prompt = prompt_input["prompt"]
    finally:
        engine._close_prompt_images(prompt_input)
    return image_prompt, _decode(engine._tokenize_prompt(payload(text_messages), thinking))


@pytest.mark.parametrize("stack", [_packaged_prompts, _hosted_prompts], ids=["packaged", "hosted"])
@pytest.mark.parametrize("thinking", [False, True])
def test_image_tool_prompt_equals_text_prompt_with_placeholders(stack: Any, thinking: bool) -> None:
    image_prompt, text_prompt = stack(*_image_and_text_messages(), thinking)
    assert image_prompt == text_prompt
    assert '"name": "weather"' in image_prompt
    assert PLACEHOLDER in image_prompt
    # the historical call's string arguments render as the template's xml parameters.
    assert "<function=weather>\n<parameter=city>\nParis\n</parameter>" in image_prompt
    assert "<tool_response>\nsunny\n</tool_response>" in image_prompt
