"""Image-bearing rows and rollouts render an environment's tools exactly as text ones do.

A text row with ``tools`` trains on the serving prompt: the chat template's ``# Tools`` block, the
assistant's calls in the template's call grammar, and tool results in its native response format.
An image row with the same tools must render that same text plus the image placeholders, and keep
the loss on the assistant turns. These tests drive the real SFT workload, the GRPO prompt builder,
and the parent and child environment-reply glue through the real Qwen3.5 chat template (rendered by
transformers' own jinja renderer), with a character-level tokenizer and a processor that expands
each image into the pad run its geometry gives it, so they stay offline.
"""

from __future__ import annotations

import asyncio
import base64
import io
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
from PIL import Image
from transformers.utils.chat_template_utils import render_jinja_template

from flash.content import multimodal as mm
from flash.core.spec import EnvironmentSpec, JobSpec, TrainSpec
from flash.engine.profiling import image_tokens
from flash.engine.profiling.sft_workload import prepare_sft_workload
from flash.engine.profiling.workload_profile import sft_profile_input_digest
from flash.serve.request.tool_calls import normalize_tools, tools_wire

TEMPLATE = (Path(__file__).parent / "fixtures/qwen3_5_9b_chat_template.jinja").read_text()
IM_START, IM_END, IMAGE_PAD, VISION_START, VISION_END = range(0x110000, 0x110005)
_SPECIALS = {
    "<|im_start|>": IM_START,
    "<|im_end|>": IM_END,
    mm.IMAGE_PAD_TOKEN: IMAGE_PAD,
    "<|vision_start|>": VISION_START,
    "<|vision_end|>": VISION_END,
}
_NAMES = {value: key for key, value in _SPECIALS.items()}
PLACEHOLDER = f"<|vision_start|>{mm.IMAGE_PAD_TOKEN}<|vision_end|>"
_GEOMETRY = image_tokens.ImageGeometry(
    patch_size=16, merge_size=2, min_pixels=1024, max_pixels=1 << 20
)
_ABSENT = "<absent>"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_order",
            "description": "Look up one order by id.",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
                "additionalProperties": False,
            },
        },
    }
]
WIRE = tools_wire(normalize_tools(TOOLS))
QUESTION = "Which order is on this receipt?"
CALL_TEXT = (
    "<tool_call>\n<function=get_order>\n<parameter=order_id>\nA1\n</parameter>\n</function>\n"
    "</tool_call>"
)
ANSWER = "Order A1 has shipped."


def _image_uri(size: int = 64, color: str = "red") -> str:
    buffer = io.BytesIO()
    Image.new("RGB", (size, size), color).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _pads(image) -> int:
    return image_tokens.image_pad_tokens(image.width, image.height, _GEOMETRY)


def _render(messages, *, add_generation_prompt: bool, **kwargs) -> str:
    for key in ("return_dict", "return_tensors"):
        kwargs.pop(key, None)
    tools = kwargs.pop("tools", None)
    rendered, _ = render_jinja_template(
        conversations=[messages],
        tools=tools,
        chat_template=TEMPLATE,
        add_generation_prompt=add_generation_prompt,
        **kwargs,
    )
    return rendered[0]


def _encode(text: str) -> list[int]:
    ids = []
    index = 0
    while index < len(text):
        special = next((name for name in _SPECIALS if text.startswith(name, index)), None)
        if special is not None:
            ids.append(_SPECIALS[special])
            index += len(special)
        else:
            ids.append(ord(text[index]))
            index += 1
    return ids


def _expand(ids: list[int], images) -> list[int]:
    runs = iter(images)
    out: list[int] = []
    for token_id in ids:
        out.extend([IMAGE_PAD] * _pads(next(runs)) if token_id == IMAGE_PAD else [token_id])
    return out


def _decode(ids) -> str:
    return "".join(_NAMES[token_id] if token_id in _NAMES else chr(token_id) for token_id in ids)


def _collapse_pads(ids: list[int]) -> list[int]:
    return [
        token_id
        for index, token_id in enumerate(ids)
        if not (token_id == IMAGE_PAD and index and ids[index - 1] == IMAGE_PAD)
    ]


def _pad_runs(ids: list[int]) -> list[int]:
    runs: list[int] = []
    for index, token_id in enumerate(ids):
        if token_id == IMAGE_PAD:
            if index and ids[index - 1] == IMAGE_PAD:
                runs[-1] += 1
            else:
                runs.append(1)
    return runs


class _Encoding(dict):
    """a tokenizer batch encoding: ``out["input_ids"]`` and ``out.input_ids`` alike."""

    @property
    def input_ids(self):
        return self["input_ids"]


class _QwenTokenizer:
    """the real Qwen3.5 template; one id per character, chatml and vision controls registered."""

    eos_token = "!"
    eos_token_id = ord("!")
    pad_token = None
    unk_token_id = -1
    all_special_ids: ClassVar[list[int]] = [0, ord("!"), *_SPECIALS.values()]
    chat_template = TEMPLATE

    def __init__(self):
        self.tool_args: list[object] = []

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **kwargs):
        self.tool_args.append(kwargs.get("tools", _ABSENT))
        text = _render(messages, add_generation_prompt=add_generation_prompt, **kwargs)
        return {"input_ids": _encode(text)} if tokenize else text

    def __call__(self, texts, *, add_special_tokens=False, truncation=False, max_length=None):
        if isinstance(texts, str):
            return _Encoding(input_ids=_encode(texts))
        rows = [_encode(text) for text in texts]
        return _Encoding(input_ids=[row[:max_length] for row in rows] if truncation else rows)

    def convert_tokens_to_ids(self, token):
        return _SPECIALS.get(token, self.unk_token_id)

    def convert_ids_to_tokens(self, token_id):
        return _NAMES.get(token_id)

    def get_vocab(self):
        return dict(_SPECIALS)

    def decode(self, ids, skip_special_tokens=False):
        return _decode(ids)


class _ImageProcessor:
    def __call__(self, *, images, return_tensors):
        assert return_tensors == "np"
        (image,) = images
        side = _GEOMETRY.patch_size
        return {
            "pixel_values": np.asarray(image, dtype=np.float32).reshape(-1, 3),
            "image_grid_thw": np.array([[1, image.height // side, image.width // side]]),
        }


class _QwenProcessor:
    """renders the same template as the tokenizer and expands each bound image's pad run."""

    def __init__(self):
        self.tokenizer = _QwenTokenizer()
        self.chat_template = TEMPLATE
        self.image_processor = _ImageProcessor()
        self.tool_args: list[object] = []

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **kwargs):
        self.tool_args.append(kwargs.get("tools", _ABSENT))
        text = _render(messages, add_generation_prompt=add_generation_prompt, **kwargs)
        if not tokenize:
            return text
        images = [
            block["image"]
            for message in messages
            if isinstance(message.get("content"), list)
            for block in message["content"]
            if isinstance(block, dict) and block.get("type") == "image"
        ]
        ids = _expand(_encode(text), images)
        grid = np.array(
            [[1, image.height // 16, image.width // 16] for image in images], dtype=np.int64
        ).reshape(-1, 3)
        return {"input_ids": [ids], "attention_mask": [[1] * len(ids)], "image_grid_thw": grid}

    def __call__(self, *, text, images=None, videos=None, return_tensors=None, **_kwargs):
        (rendered,) = text
        return {"input_ids": [_expand(_encode(rendered), list(images or ()))]}


# ---------------------------------------------------------------------------------------------- sft


def _prompt(*, image: bool) -> list[dict]:
    user: object = (
        [
            {"type": "text", "text": QUESTION},
            {"type": "image_url", "image_url": {"url": _image_uri()}},
        ]
        if image
        else QUESTION
    )
    return [
        {"role": "system", "content": "You are a support agent."},
        {"role": "user", "content": user},
    ]


COMPLETION = [
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                # the OpenAI wire form: a JSON string, decoded for the template like a text row's
                "function": {"name": "get_order", "arguments": '{"order_id": "A1"}'},
            }
        ],
    },
    {"role": "tool", "tool_call_id": "call_1", "name": "get_order", "content": "shipped"},
    {"role": "assistant", "content": ANSWER},
]


class _ToolRowEnvironment:
    multi_turn = True
    package_root = None

    def __init__(self, *, image: bool):
        self._image = image

    def dataset(self):
        return [{"input": "unused", "tools": TOOLS}]

    def prompt_messages(self, _row):
        return _prompt(image=self._image)

    def sft_completion(self, _row):
        return [dict(message) for message in COMPLETION]


def _spec() -> JobSpec:
    spec = JobSpec(
        model="Qwen/Qwen3.5-9B",
        model_revision="a" * 40,
        algorithm="sft",
        environment=EnvironmentSpec(id="team/support", resolved_sha="b" * 40),
        train=TrainSpec(epochs=1, batch_size=1, max_context_tokens=8192, max_examples=1),
        seed=7,
    )
    return replace(
        spec,
        workload_profile_input_digest=sft_profile_input_digest(
            spec, tokenizer_revision=spec.model_revision, producer_version="1.2.3"
        ),
        workload_profile_producer_version="1.2.3",
    )


def _prepare_sft(*, image: bool, processor=None, estimate: bool = False, monkeypatch=None):
    tokenizer = processor.tokenizer if processor is not None else _QwenTokenizer()
    common = {
        "tokenizer_loader": lambda _model, _revision: tokenizer,
        "producer_version": "1.2.3",
        "packing_support": lambda _model, _revision: ("multimodal", False),
    }
    if estimate:
        monkeypatch.setattr(image_tokens, "load_image_geometry", lambda *_args: _GEOMETRY)
        return prepare_sft_workload(
            _spec(), _ToolRowEnvironment(image=image), require_processor=False, **common
        ), tokenizer
    if processor is not None:
        common["processor_loader"] = lambda _model, _revision: processor
    return prepare_sft_workload(_spec(), _ToolRowEnvironment(image=image), **common), tokenizer


def _supervised(row) -> str:
    return _decode(
        [token for token, keep in zip(row["input_ids"], row["loss_mask"], strict=True) if keep]
    )


def test_sft_image_row_renders_the_text_rows_tools_plus_the_image_placeholder():
    text, _ = _prepare_sft(image=False)
    processor = _QwenProcessor()
    image, _ = _prepare_sft(image=True, processor=processor)

    # the transcript is the text row's, byte for byte, with the placeholder after the question
    (text_sample,) = text.sampled_texts
    (image_sample,) = image.sampled_texts
    assert "# Tools" in text_sample
    assert '"name": "get_order"' in text_sample
    assert CALL_TEXT in text_sample
    assert "<tool_response>\nshipped\n</tool_response>" in text_sample
    assert image_sample == text_sample.replace(QUESTION, QUESTION + PLACEHOLDER, 1)

    # the processor tokenized that same transcript, with the image expanded to its pad run
    (row,) = image.rows
    assert _pad_runs(row["input_ids"]) == [_pads(Image.new("RGB", (64, 64)))]
    assert _decode(_collapse_pads(row["input_ids"])) == image_sample
    # every processor render of the row, the mask probes included, carried the declarations
    assert processor.tool_args
    assert all(call == WIRE for call in processor.tool_args)
    assert processor.tokenizer.tool_args
    assert all(call == WIRE for call in processor.tokenizer.tool_args)


def test_sft_image_row_supervises_the_call_and_answer_but_not_tools_tool_results_or_image():
    processor = _QwenProcessor()
    image, _ = _prepare_sft(image=True, processor=processor)
    text, _ = _prepare_sft(image=False)

    (row,) = image.rows
    supervised = _supervised(row)
    assert CALL_TEXT in supervised
    assert ANSWER in supervised
    assert "# Tools" not in supervised
    assert "<tool_response>" not in supervised
    assert "shipped\n" not in supervised
    assert mm.IMAGE_PAD_TOKEN not in supervised
    assert image.role_aware_multiturn_targets == 1
    # the image changes the prompt, never the supervised tokens (the text packer alone appends
    # an EOS after the transcript, with or without tools)
    assert supervised == _supervised(text.rows[0]).removesuffix(_QwenTokenizer.eos_token)


def test_sft_image_tools_quote_matches_the_processor_row(monkeypatch):
    worker, _ = _prepare_sft(image=True, processor=_QwenProcessor())
    quote, tokenizer = _prepare_sft(image=True, estimate=True, monkeypatch=monkeypatch)

    assert quote.rows[0]["input_ids"] == worker.rows[0]["input_ids"]
    assert quote.rows[0]["loss_mask"] == worker.rows[0]["loss_mask"]
    assert all(call == WIRE for call in tokenizer.tool_args)


# --------------------------------------------------------------------------------------------- grpo


def _grpo_context():
    return SimpleNamespace(config=SimpleNamespace(thinking=False))


def test_grpo_image_prompt_freezes_the_tool_bearing_ids_the_child_renders():
    from flash.engine.worker.train.rl.launch.inputs import _build_grpo_prompts

    processor = _QwenProcessor()
    example = {"input": QUESTION}
    (image_prompt,) = _build_grpo_prompts(
        [example],
        [_prompt(image=True)],
        True,
        processor,
        processor.tokenizer,
        None,
        100_000,
        context=_grpo_context(),
        tools=WIRE,
    )
    (text_prompt,) = _build_grpo_prompts(
        [example],
        [_prompt(image=False)],
        False,
        None,
        _QwenTokenizer(),
        None,
        100_000,
        context=_grpo_context(),
        tools=WIRE,
    )

    assert "# Tools" in text_prompt["rendered"]
    assert image_prompt["rendered"] == text_prompt["rendered"].replace(
        QUESTION, QUESTION + PLACEHOLDER, 1
    )
    assert processor.tool_args == [WIRE]
    # the ids verl's VL continuous-token builder renders for the child's first prompt: the
    # processor template with tools=, then the processor's image expansion.
    images = mm.decode_image_descriptors(image_prompt["images"], None)
    child_text = processor.apply_chat_template(
        mm.messages_with_decoded_images(image_prompt["prompt"], images),
        tokenize=False,
        add_generation_prompt=True,
        tools=WIRE,
        enable_thinking=False,
        preserve_thinking=False,
    )
    child_ids = processor(text=[child_text], images=images)["input_ids"][0]
    assert image_prompt["prompt_ids"] == child_ids
    assert _pad_runs(child_ids) == [_pads(images[0])]


def _tool_reply_with_screenshot():
    return mm.normalize_environment_reply(
        [
            {"role": "tool", "tool_call_id": "call_1", "name": "get_order", "content": "shipped"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "The order page now shows:"},
                    {"type": "image_url", "image_url": {"url": _image_uri(48, "blue")}},
                ],
            },
        ],
        None,
        [],
    )


def test_grpo_image_reply_glue_renders_the_tools_and_matches_parent_and_child():
    from flash.engine.worker.train.core.child.glue import (
        EnvGlueProcessor,
        EnvGlueTokenizer,
        parent_environment_glue,
    )

    reply = _tool_reply_with_screenshot()
    parent_processor = _QwenProcessor()
    parent_ids, parent_digests = parent_environment_glue(
        parent_processor,
        parent_processor.tokenizer,
        reply.messages,
        reply.descriptors,
        None,
        thinking=False,
        tools=WIRE,
    )
    assert parent_processor.tool_args == [WIRE]
    assert _pad_runs(parent_ids) == [_pads(Image.new("RGB", (48, 48)))]

    child_processor = _QwenProcessor()
    loop_self = SimpleNamespace(
        tokenizer=child_processor.tokenizer,
        processor=child_processor,
        apply_chat_template_kwargs={},
        _get_mm_processor_kwargs=lambda _audios: {},
    )
    glue = asyncio.run(
        EnvGlueProcessor(loop_self, thinking=False, tools=WIRE)(
            reply.messages, list(reply.data_uris)
        )
    )
    assert child_processor.tool_args == [WIRE]
    assert glue.token_ids == parent_ids
    assert glue.image_digests == parent_digests

    # the image reply glues exactly like its text-only twin plus the placeholder
    text_glue = EnvGlueTokenizer(_QwenTokenizer(), thinking=False, tools=WIRE)(
        [
            {"role": "tool", "tool_call_id": "call_1", "name": "get_order", "content": "shipped"},
            {"role": "user", "content": "The order page now shows:"},
        ]
    )
    text = _decode(text_glue)
    assert "<tool_response>\nshipped\n</tool_response>" in text
    assert _decode(_collapse_pads(parent_ids)) == text.replace(
        "The order page now shows:", "The order page now shows:" + PLACEHOLDER, 1
    )
