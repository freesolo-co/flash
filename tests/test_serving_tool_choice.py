"""tool_choice required/named, tools with images, and openai bookkeeping fields at the request edge."""

from __future__ import annotations

import base64
import io
import json
import re
from typing import Any

import pytest

from flash.serve.request.openai import OpenAIRequestError, parse_chat_request
from flash.serve.request.tool_calls import tools_active
from flash.serve.request.tool_choice import (
    forced_tool_names,
    normalize_tool_choice,
    parse_tools,
    tool_choice_structured_outputs,
)
from flash.serve.runtime import GenerationRequest, RuntimeConfigurationError
from flash.serve.runtime.tool_calls import parse_qwen3_coder_output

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


def test_forcing_regex_admits_only_complete_declared_calls() -> None:
    tools = _parse(tools=_tools()).tools
    assert tool_choice_structured_outputs(tools, "auto") is None
    required = tool_choice_structured_outputs(tools, "required")
    named = tool_choice_structured_outputs(tools, NAMED)
    assert "<function=(weather|search-web)>" in required["regex"]
    call = "<tool_call>\n<function=search-web>\n<parameter=query>\nq\n</parameter>\n</function>\n"
    assert re.fullmatch(required["regex"], "\n\n" + call + "</tool_call>")
    assert re.fullmatch(named["regex"], call + "</tool_call>\n" + call + "</tool_call>")
    assert not re.fullmatch(named["regex"], call.replace("search-web", "weather") + "</tool_call>")
    assert not re.fullmatch(required["regex"], "I will search. " + call)
    # an opening alone is not a call: ending the turn there, or turning to prose, would satisfy a
    # prefix-only constraint and then parse as no call at all, bypassing the requirement.
    for choice in (required, named):
        assert not re.fullmatch(choice["regex"], "<tool_call>\n<function=search-web>\nI cannot.")
        assert not re.fullmatch(choice["regex"], "<tool_call>\n<function=search-web>\n")
        assert not re.fullmatch(choice["regex"], call)
    # wire dicts, as the hosted envelope carries them, resolve the same names.
    assert tool_choice_structured_outputs(_tools(), "required") == required


def _call(name: str, value: str, parameter: str = "query") -> str:
    return (
        f"<tool_call>\n<function={name}>\n<parameter={parameter}>\n{value}\n</parameter>\n"
        "</function>\n</tool_call>"
    )


def test_named_choice_binds_every_call_at_its_boundary() -> None:
    """A named choice must not let a later parallel call reach another declared tool.

    `required` may call any declared tool, any number of times; a named choice may only emit
    whole calls to the named one, so a trailing `<function=weather>` call is ungenerable.
    """
    tools = _parse(tools=_tools()).tools
    named = re.compile(tool_choice_structured_outputs(tools, NAMED)["regex"])
    required = re.compile(tool_choice_structured_outputs(tools, "required")["regex"])
    chosen, other = _call("search-web", "a"), _call("weather", "b", "city")

    assert named.fullmatch(chosen)
    assert named.fullmatch("\n\n" + chosen + "\n" + _call("search-web", "c"))
    assert not named.fullmatch(chosen + "\n" + other)
    assert not named.fullmatch(other)
    assert not named.fullmatch("Sure. " + chosen)
    assert required.fullmatch(chosen + "\n" + other)


def test_named_choice_leaves_argument_values_free() -> None:
    """Only call boundaries are bound: a value may quote tool-call markup, `<`, or a lone `</p`."""
    tools = _parse(tools=_tools()).tools
    named = re.compile(tool_choice_structured_outputs(tools, NAMED)["regex"])
    quoted = "see <function=weather> and <tool_call>\n<function=weather>\n x < y </p z"
    text = _call("search-web", quoted)
    assert named.fullmatch(text)
    calls = parse_qwen3_coder_output(text, tools).calls
    assert [call.name for call in calls] == ["search-web"]
    assert json.loads(calls[0].wire()["function"]["arguments"]) == {"query": quoted}
    # a closer is the one thing a value cannot contain, with or without a newline before it: the
    # parser reads either as a boundary, so allowing one would let the two disagree on the calls.
    assert not named.fullmatch(_call("search-web", "a\n</parameter> b"))
    assert not named.fullmatch(_call("search-web", "a</parameter> b"))


def _typed_tools() -> list[dict[str, Any]]:
    def tool(name: str, parameter: str, kind: str) -> dict[str, Any]:
        schema = {"type": "object", "properties": {parameter: {"type": kind}}}
        return {"type": "function", "function": {"name": name, "parameters": schema}}

    return [tool("chosen", "n", "integer"), tool("other", "s", "string")]


def test_named_choice_never_returns_another_tools_call() -> None:
    """The grammar and the parser agree on boundaries, and the parser only sees the chosen tool.

    An inline closer (`\\n1</parameter>`) is a boundary to the parser, so the grammar may not
    treat it as value text; and a value that spells out a call boundary cannot become a call to
    another tool because that tool is not among the declarations the answer is parsed against.
    """
    tools = _parse(tools=_typed_tools()).tools
    chosen = {"type": "function", "function": {"name": "chosen"}}
    named = re.compile(tool_choice_structured_outputs(tools, chosen)["regex"])
    other = (
        "<tool_call>\n<function=other>\n<parameter=s>\nx\n</parameter>\n</function>\n</tool_call>"
    )
    inline = (
        "<tool_call>\n<function=chosen>\n<parameter=n>\n1</parameter>\n</function>\n</tool_call>"
    )
    codex = inline + "\n" + other
    assert not named.fullmatch(codex)
    assert [call.name for call in parse_qwen3_coder_output(codex, tools).calls] == [
        "chosen",
        "other",
    ]
    narrowed = parse_tools(tools, chosen)
    assert [tool.name for tool in narrowed] == ["chosen"]
    assert all(call.name == "chosen" for call in parse_qwen3_coder_output(codex, narrowed).calls)

    # boundary markup inside a string value of the chosen tool is generable but stays its value.
    smuggled = "<tool_call>\n<function=chosen>\n<parameter=n>\n1</function>\n</tool_call>\n"
    smuggled += "<tool_call>\n<function=other>\n<parameter=s>\nx\n</parameter>\n</function>\n"
    smuggled += "</tool_call>"
    calls = parse_qwen3_coder_output(smuggled, narrowed).calls
    assert all(call.name == "chosen" for call in calls)
    # outside a named choice nothing is narrowed, and wire dicts narrow the same way.
    assert parse_tools(tools, "required") is tools
    assert parse_tools(None, chosen) is None
    assert [t["function"]["name"] for t in parse_tools(_typed_tools(), chosen)] == ["chosen"]


def test_text_without_matches_its_rule_on_random_text() -> None:
    """The lookahead-free automaton accepts exactly the text that does not contain the marker."""
    import random

    from flash.serve.request.tool_choice import _text_without

    marker = "</parameter>"
    body = re.compile(_text_without(marker))
    pieces = [*"\n</parametrx", marker, "<</parameter", "</par", "</parameter<"]
    rng = random.Random(0)
    for _ in range(20_000):
        text = "".join(rng.choice(pieces) for _ in range(rng.randint(0, 12)))
        assert bool(body.fullmatch(text)) == (marker not in text), text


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
