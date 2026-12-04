"""tool_choice required/named, tools with images, and openai bookkeeping fields at the request edge."""

from __future__ import annotations

import base64
import io
import re
from typing import Any

import pytest

from flash.serve.request.openai import OpenAIRequestError, parse_chat_request
from flash.serve.request.tool_calls import tools_active
from flash.serve.request.tool_choice import (
    forced_tool_names,
    normalize_tool_choice,
    tool_choice_structured_outputs,
)
from flash.serve.runtime import GenerationRequest, RuntimeConfigurationError

NAMED = {"type": "function", "function": {"name": "search-web"}}


def _tools() -> list[dict[str, Any]]:
    def tool(name: str, parameter: str) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": name,
                "parameters": {
                    "type": "object",
                    "properties": {parameter: {"type": "string"}},
                    "required": [parameter],
                    "additionalProperties": False,
                },
            },
        }

    return [tool("weather", "city"), tool("search-web", "query")]


def _parse(**fields: Any):
    return parse_chat_request(
        {"model": "m", "messages": [{"role": "user", "content": "hi"}], **fields},
        require_model=True,
        allow_managed_selectors=False,
    )


def _image_message() -> dict[str, Any]:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (2, 2), (1, 2, 3)).save(buffer, format="PNG")
    uri = f"data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode()}"
    return {
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": uri}},
            {"type": "text", "text": "what city is this? check its weather"},
        ],
    }


@pytest.mark.parametrize("choice", ["auto", "none", "required", NAMED])
def test_parser_accepts_every_openai_tool_choice(choice: Any) -> None:
    request = _parse(tools=_tools(), tool_choice=choice)
    assert request.tool_choice == choice
    assert tools_active(request.tools, request.tool_choice) is (choice != "none")


def test_named_tool_choice_must_name_a_declared_tool() -> None:
    with pytest.raises(OpenAIRequestError, match="'lookup', which is not a declared tool"):
        _parse(tools=_tools(), tool_choice={"type": "function", "function": {"name": "lookup"}})


@pytest.mark.parametrize(
    "choice",
    [
        "any",
        "",
        None,
        1,
        [],
        {"type": "function"},
        {"type": "function", "function": {}},
        {"type": "function", "function": {"name": 1}},
        {"type": "function", "function": {"name": "weather", "strict": True}},
        {"type": "custom", "function": {"name": "weather"}},
        {"type": "function", "function": {"name": "weather"}, "extra": 1},
    ],
)
def test_malformed_tool_choice_is_a_request_error(choice: Any) -> None:
    with pytest.raises(OpenAIRequestError, match="tool_choice must be auto, none, required"):
        _parse(tools=_tools(), tool_choice=choice)


def test_tool_choice_still_requires_tools() -> None:
    for choice in ("required", NAMED):
        with pytest.raises(OpenAIRequestError, match="require tools"):
            _parse(tool_choice=choice)


@pytest.mark.parametrize("choice", ["required", NAMED])
def test_forced_tool_choice_keeps_the_active_tool_exclusions(choice: Any) -> None:
    with pytest.raises(OpenAIRequestError, match="structured outputs"):
        _parse(tools=_tools(), tool_choice=choice, structured_outputs={"regex": "a+"})
    with pytest.raises(OpenAIRequestError, match="logprobs"):
        _parse(tools=_tools(), tool_choice=choice, logprobs=True)
    with pytest.raises(OpenAIRequestError, match=r"grammar markers.*while tools are active"):
        _parse(tools=_tools(), tool_choice=choice, stop=["</tool_call>"])


def test_tool_choice_none_still_disables_tools_entirely() -> None:
    request = _parse(
        tools=_tools(),
        tool_choice="none",
        structured_outputs={"regex": "a+"},
        stop=["</tool_call>"],
    )
    assert not tools_active(request.tools, request.tool_choice)
    assert forced_tool_names(request.tools, request.tool_choice) is None
    assert tool_choice_structured_outputs(request.tools, request.tool_choice) is None


def test_forcing_regex_opens_a_declared_call_and_then_allows_anything() -> None:
    tools = _parse(tools=_tools()).tools
    assert tool_choice_structured_outputs(tools, "auto") is None
    required = tool_choice_structured_outputs(tools, "required")
    named = tool_choice_structured_outputs(tools, NAMED)
    assert required == {"regex": r"\s*<tool_call>\n<function=(weather|search-web)>\n[\s\S]*"}
    assert named == {"regex": r"\s*<tool_call>\n<function=(search-web)>\n[\s\S]*"}
    call = "<tool_call>\n<function=search-web>\n<parameter=query>\nq\n</parameter>\n</function>\n"
    assert re.fullmatch(required["regex"], "\n\n" + call + "</tool_call>")
    assert re.fullmatch(named["regex"], call + "</tool_call>\n" + call)
    assert not re.fullmatch(named["regex"], call.replace("search-web", "weather"))
    assert not re.fullmatch(required["regex"], "I will search. " + call)
    # wire dicts, as the hosted envelope carries them, resolve the same names.
    assert tool_choice_structured_outputs(_tools(), "required") == required


def test_normalize_tool_choice_canonicalizes_the_named_form() -> None:
    value = {"function": {"name": "weather"}, "type": "function"}
    normalized = normalize_tool_choice(value, ("weather",))
    assert normalized == {"type": "function", "function": {"name": "weather"}}
    assert normalized is not value


def test_tools_with_images_are_accepted_at_the_request_edge() -> None:
    for choice in ("auto", "required", NAMED):
        request = parse_chat_request(
            {
                "model": "m",
                "messages": [_image_message()],
                "tools": _tools(),
                "tool_choice": choice,
            },
            require_model=True,
            allow_managed_selectors=False,
        )
        assert request.tool_choice == choice


def test_runtime_request_validates_and_canonicalizes_tool_choice() -> None:
    controls = {"tools": _tools(), "parallel_tool_calls": True}
    messages = [_image_message()]
    for choice in ("required", NAMED):
        request = GenerationRequest(messages=messages, tool_choice=choice, **controls)
        assert request.tool_choice == choice
    with pytest.raises(RuntimeConfigurationError, match="'nope', which is not a declared tool"):
        GenerationRequest(
            messages=messages,
            tool_choice={"type": "function", "function": {"name": "nope"}},
            **controls,
        )
    with pytest.raises(RuntimeConfigurationError, match="tool_choice must be auto, none"):
        GenerationRequest(messages=messages, tool_choice="any", **controls)


@pytest.mark.parametrize("store", [True, False, None])
def test_store_is_accepted_and_ignored(store: Any) -> None:
    request = _parse(store=store)
    baseline = _parse()
    assert request == baseline


def test_metadata_is_accepted_and_ignored() -> None:
    assert _parse(metadata={"user": "u-1", "trace": "t"}) == _parse()


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("store", "yes", "store must be a boolean"),
        ("store", 1, "store must be a boolean"),
        ("metadata", ["a"], "metadata must be an object of string values"),
        ("metadata", {"a": 1}, "metadata must be an object of string values"),
    ],
)
def test_bookkeeping_fields_keep_their_openai_shapes(field: str, value: Any, match: str) -> None:
    with pytest.raises(OpenAIRequestError, match=match):
        _parse(**{field: value})


def test_block_form_tool_history_with_images_validates_in_every_layer() -> None:
    """`flash env eval` image cases send every turn as content blocks (companion: #1984)."""
    from flash.serving.src.io.openai_request import OpenAIGenerateRequest

    messages = [
        _image_message(),
        {
            "role": "assistant",
            "content": [{"type": "text", "text": ""}],
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "weather", "arguments": '{"city":"Paris"}'},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": [{"type": "text", "text": "sunny"}],
        },
    ]
    controls = {"tools": _tools(), "tool_choice": "required", "parallel_tool_calls": True}
    request = parse_chat_request(
        {"model": "m", "messages": messages, **controls},
        require_model=True,
        allow_managed_selectors=False,
    )
    assert request.tool_choice == "required"
    assert GenerationRequest(messages=messages, **controls).tool_choice == "required"
    hosted = OpenAIGenerateRequest.model_validate(
        {"model_id": "m", "messages": messages, **controls}
    )
    assert hosted.tool_choice == "required"
