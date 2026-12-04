"""tool_choice required/named, tools with images, and openai bookkeeping fields at the request edge."""

from __future__ import annotations

import base64
import io
import json
import random
import re
from typing import Any

import pytest

from flash.serve.request.openai import OpenAIRequestError, parse_chat_request
from flash.serve.request.tool_calls import tools_active
from flash.serve.request.tool_choice import (
    _text_without,
    parse_tools,
    require_tool_call,
    tool_choice_structured_outputs,
)
from flash.serve.runtime import GenerationRequest, RuntimeConfigurationError
from flash.serve.runtime.tool_calls import parse_qwen3_coder_output

NAMED = {"type": "function", "function": {"name": "search-web"}}


def _tool(name: str, parameter: str, kind: str = "string") -> dict[str, Any]:
    schema = {"type": "object", "properties": {parameter: {"type": kind}}, "required": [parameter]}
    return {"type": "function", "function": {"name": name, "parameters": schema}}


TOOLS = [_tool("weather", "city"), _tool("search-web", "query")]


def _call(name: str, value: str, parameter: str = "query") -> str:
    return (
        f"<tool_call>\n<function={name}>\n<parameter={parameter}>\n{value}\n</parameter>\n"
        "</function>\n</tool_call>"
    )


def _parse(**fields: Any):
    fields.setdefault("messages", [{"role": "user", "content": "hi"}])
    return parse_chat_request(
        {"model": "m", **fields}, require_model=True, allow_managed_selectors=False
    )


def _regex(choice: Any, tools: list[dict[str, Any]] = TOOLS) -> re.Pattern[str]:
    return re.compile(tool_choice_structured_outputs(_parse(tools=tools).tools, choice)["regex"])


def _image_message() -> dict[str, Any]:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (2, 2), (1, 2, 3)).save(buffer, format="PNG")
    uri = f"data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode()}"
    image = {"type": "image_url", "image_url": {"url": uri}}
    return {"role": "user", "content": [image, {"type": "text", "text": "weather here?"}]}


@pytest.mark.parametrize("choice", ["auto", "none", "required", NAMED])
def test_every_openai_tool_choice_is_accepted_with_images_in_every_layer(choice: Any) -> None:
    from flash.serving.src.io.openai_request import OpenAIGenerateRequest

    controls = {"tools": TOOLS, "tool_choice": choice, "parallel_tool_calls": True}
    request = _parse(messages=[_image_message()], **controls)
    assert request.tool_choice == choice
    assert tools_active(request.tools, request.tool_choice) is (choice != "none")
    assert GenerationRequest(messages=[_image_message()], **controls).tool_choice == choice
    hosted = {"model_id": "m", "messages": [_image_message()], **controls}
    assert OpenAIGenerateRequest.model_validate(hosted).tool_choice == choice


@pytest.mark.parametrize(
    ("choice", "match"),
    [
        ({"type": "function", "function": {"name": "lookup"}}, "'lookup', which is not a declared"),
        ("any", "tool_choice must be auto, none, required"),
        (None, "tool_choice must be auto, none, required"),
        ({"type": "function", "function": {}}, "tool_choice must be auto, none, required"),
        ({"type": "custom", "function": {"name": "weather"}}, "tool_choice must be auto, none"),
        ({**NAMED, "extra": 1}, "tool_choice must be auto, none, required"),
    ],
)
def test_malformed_or_undeclared_tool_choice_is_rejected(choice: Any, match: str) -> None:
    with pytest.raises(OpenAIRequestError, match=match):
        _parse(tools=TOOLS, tool_choice=choice)
    with pytest.raises(RuntimeConfigurationError, match=match):
        GenerationRequest(
            messages=[{"role": "user", "content": "hi"}],
            tools=TOOLS,
            tool_choice=choice,
            parallel_tool_calls=True,
        )


@pytest.mark.parametrize("choice", ["required", NAMED])
def test_forced_tool_choice_keeps_the_active_tool_exclusions(choice: Any) -> None:
    with pytest.raises(OpenAIRequestError, match="require tools"):
        _parse(tool_choice=choice)
    with pytest.raises(OpenAIRequestError, match="structured outputs"):
        _parse(tools=TOOLS, tool_choice=choice, structured_outputs={"regex": "a+"})
    with pytest.raises(OpenAIRequestError, match=r"grammar markers.*while tools are active"):
        _parse(tools=TOOLS, tool_choice=choice, stop=["</tool_call>"])


def test_only_forced_choices_add_a_constraint() -> None:
    tools = _parse(tools=TOOLS).tools
    for choice in ("auto", "none"):
        assert tool_choice_structured_outputs(tools, choice) is None
    # wire dicts, as the hosted envelope carries them, resolve the same grammar.
    assert tool_choice_structured_outputs(TOOLS, "required") == tool_choice_structured_outputs(
        tools, "required"
    )


@pytest.mark.parametrize(
    ("text", "required", "named"),
    [
        (_call("search-web", "a"), True, True),
        ("\n\n" + _call("search-web", "a") + "\n" + _call("search-web", "b"), True, True),
        (_call("search-web", "a") + "\n" + _call("weather", "b", "city"), True, False),
        (_call("weather", "b", "city"), True, False),
        ("Sure. " + _call("search-web", "a"), False, False),
        # an opening alone, or one that turns to prose, is not a call (it would parse as none).
        ("<tool_call>\n<function=search-web>\n", False, False),
        ("<tool_call>\n<function=search-web>\nI cannot.", False, False),
        (_call("undeclared", "a"), False, False),
        # a value may quote markup and inert closers, but not a closer that could be a boundary.
        (_call("search-web", "<tool_call>\n<function=weather> a < b </p"), True, True),
        (_call("search-web", "a</parameter> b"), True, True),
        (_call("search-web", "a\n</parameter>\n\tb"), True, True),
        (_call("search-web", "a</parameter>\n<parameter=query>\nb"), False, False),
        (_call("search-web", "a</parameter></function>"), False, False),
    ],
)
def test_forcing_grammar_admits_only_complete_calls(text: str, required: bool, named: bool) -> None:
    assert bool(_regex("required").fullmatch(text)) is required
    assert bool(_regex(NAMED).fullmatch(text)) is named


@pytest.mark.parametrize("quoted", ["<tool_call>\n<function=weather> a < b </p", "a</parameter> b"])
def test_quoted_markup_stays_the_chosen_calls_value(quoted: str) -> None:
    calls = parse_qwen3_coder_output(_call("search-web", quoted), _parse(tools=TOOLS).tools).calls
    assert [(call.name, json.loads(call.arguments)) for call in calls] == [
        ("search-web", {"query": quoted})
    ]


def test_named_choice_never_parses_another_tools_call() -> None:
    """an inline closer is a boundary to the parser, so the grammar refuses it; and parsing against
    the chosen declaration alone means no text can become a call to another tool anyway."""
    choice = {"type": "function", "function": {"name": "chosen"}}
    wire = [_tool("chosen", "n", "integer"), _tool("other", "s")]
    tools = _parse(tools=wire).tools
    text = (
        "<tool_call>\n<function=chosen>\n<parameter=n>\n1</parameter>\n</function>\n</tool_call>\n"
        + _call("other", "x", "s")
    )
    assert not _regex(choice, wire).fullmatch(text)
    assert [call.name for call in parse_qwen3_coder_output(text, tools).calls] == [
        "chosen",
        "other",
    ]
    narrowed = parse_tools(tools, choice)
    assert [tool.name for tool in narrowed] == ["chosen"]
    assert parse_qwen3_coder_output(text, narrowed).calls == ()
    assert parse_tools(tools, "required") is tools
    assert [tool["function"]["name"] for tool in parse_tools(wire, choice)] == ["chosen"]


def test_a_forced_choice_that_stops_without_a_valid_call_fails() -> None:
    """the grammar admits a call missing its required argument; the parser rejects it as text."""
    missing = "<tool_call>\n<function=weather>\n</function>\n</tool_call>"
    assert _regex("required").fullmatch(missing)
    assert parse_qwen3_coder_output(missing, _parse(tools=TOOLS).tools).calls == ()
    with pytest.raises(RuntimeError, match="without a valid tool call"):
        require_tool_call(True, "stop")
    require_tool_call(True, "tool_calls")
    require_tool_call(True, "length")
    require_tool_call(False, "stop")


def test_text_without_matches_its_rule_on_random_text() -> None:
    marker = "</parameter>"
    body = re.compile(_text_without(marker))
    pieces = [*"\n</parametrx", marker, "<</parameter", "</par", "</parameter<"]
    rng = random.Random(0)
    for _ in range(20_000):
        text = "".join(rng.choice(pieces) for _ in range(rng.randint(0, 12)))
        assert bool(body.fullmatch(text)) == (marker not in text), text


@pytest.mark.parametrize(
    ("fields", "match"),
    [
        ({"store": True, "metadata": {"user": "u-1"}}, None),
        ({"store": False}, None),
        ({"store": "yes"}, "store must be a boolean"),
        ({"metadata": ["a"]}, "metadata must be an object of string values"),
        ({"metadata": {"a": 1}}, "metadata must be an object of string values"),
    ],
)
def test_openai_bookkeeping_fields_are_validated_then_ignored(fields: Any, match: Any) -> None:
    if match is None:
        assert _parse(**fields) == _parse()
        return
    with pytest.raises(OpenAIRequestError, match=match):
        _parse(**fields)


def test_block_form_tool_history_with_images_validates_in_every_layer() -> None:
    """`flash env eval` image cases send every turn as content blocks (companion: #1984)."""
    from flash.serving.src.io.openai_request import OpenAIGenerateRequest

    call = {
        "id": "c1",
        "type": "function",
        "function": {"name": "weather", "arguments": '{"city":"P"}'},
    }
    messages = [
        _image_message(),
        {"role": "assistant", "content": [{"type": "text", "text": ""}], "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "sunny"}]},
    ]
    controls = {"tools": TOOLS, "tool_choice": "required", "parallel_tool_calls": True}
    assert _parse(messages=messages, **controls).tool_choice == "required"
    assert GenerationRequest(messages=messages, **controls).tool_choice == "required"
    hosted = {"model_id": "m", "messages": messages, **controls}
    assert OpenAIGenerateRequest.model_validate(hosted).tool_choice == "required"
