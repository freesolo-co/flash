"""the current openai chat-completions tool-calling surface, end to end through flash's parser.

covers function and custom tools, every tool_choice form, parallel_tool_calls, strict schemas,
reasoning_effort, max_completion_tokens, openai-only bookkeeping fields, and the deprecated
functions/function_call interface, which flash rejects with a pointer to tools.
"""

from __future__ import annotations

import json
import re
from typing import Any

import pytest

from flash.serve.request.openai import OpenAIRequestError, parse_chat_request
from flash.serve.request.tool_calls import normalize_tools, tools_template_wire, tools_wire
from flash.serve.request.tool_choice import tool_choice_structured_outputs
from flash.serve.runtime.reasoning_tools import parse_tool_output
from flash.serve.runtime.tool_calls import ToolCallStreamParser, parse_qwen3_coder_output
from flash.serving.src.io.openai_request import OpenAIGenerateRequest

SEARCH = {
    "type": "function",
    "function": {
        "name": "search",
        "description": "Run up to eight repository actions.",
        "strict": True,
        "parameters": {
            "type": "object",
            "$defs": {
                "action": {
                    "anyOf": [
                        {
                            "type": "object",
                            "properties": {
                                "type": {"const": "grep"},
                                "pattern": {"type": "string", "maxLength": 200},
                                "path": {"type": ["string", "null"]},
                            },
                            "required": ["type", "pattern", "path"],
                            "additionalProperties": False,
                        },
                        {
                            "type": "object",
                            "properties": {
                                "type": {"const": "read"},
                                "path": {"type": "string"},
                                "start": {"type": "integer", "minimum": 1},
                            },
                            "required": ["type", "path", "start"],
                            "additionalProperties": False,
                        },
                    ]
                }
            },
            "properties": {
                "actions": {
                    "type": "array",
                    "items": {"$ref": "#/$defs/action"},
                    "minItems": 1,
                    "maxItems": 8,
                }
            },
            "required": ["actions"],
            "additionalProperties": False,
        },
    },
}
SUBMIT = {"type": "function", "function": {"name": "submit"}}
PATCH = {
    "type": "custom",
    "custom": {
        "name": "apply_patch",
        "description": "Apply a unified diff.",
        "format": {
            "type": "grammar",
            "grammar": {"syntax": "lark", "definition": "start: /.+/s"},
        },
    },
}
NOTES = {"type": "custom", "custom": {"name": "notes", "format": {"type": "text"}}}
TOOLS = [SEARCH, SUBMIT, PATCH, NOTES]

HISTORY = [
    {"role": "developer", "content": "Find the QAOA class."},
    {"role": "user", "content": [{"type": "text", "text": "Where is QAOA defined?"}]},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "search",
                    "arguments": '{"actions":[{"type":"grep","pattern":"class QAOA","path":null}]}',
                },
            },
            {"id": "call_2", "type": "custom", "custom": {"name": "notes", "input": "in qibo"}},
        ],
    },
    {"role": "tool", "tool_call_id": "call_1", "content": [{"type": "text", "text": "a.py:12"}]},
    {"role": "tool", "tool_call_id": "call_2", "content": "noted"},
]


def _call(name: str, **parameters: str) -> str:
    body = "".join(
        f"<parameter={key}>\n{value}\n</parameter>\n" for key, value in parameters.items()
    )
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


def _parse(**fields: Any):
    payload = {"model": "m", "messages": HISTORY, "tools": TOOLS, **fields}
    return parse_chat_request(payload, require_model=True, allow_managed_selectors=False)


@pytest.mark.parametrize(
    ("choice", "expected"),
    [
        ("auto", "auto"),
        ("none", "none"),
        ("required", "required"),
        (
            {"type": "function", "function": {"name": "search"}},
            {"type": "function", "function": {"name": "search"}},
        ),
        (
            {"type": "custom", "custom": {"name": "apply_patch"}},
            {"type": "function", "function": {"name": "apply_patch"}},
        ),
    ],
)
def test_every_tool_choice_form_is_accepted(choice: object, expected: object) -> None:
    request = _parse(tool_choice=choice)
    assert request.tool_choice == expected
    assert [tool.name for tool in request.tools] == ["search", "submit", "apply_patch", "notes"]


@pytest.mark.parametrize("mode", ["auto", "required"])
def test_allowed_tools_narrows_the_declared_tools(mode: str) -> None:
    request = _parse(
        tool_choice={
            "type": "allowed_tools",
            "allowed_tools": {
                "mode": mode,
                "tools": [
                    {"type": "function", "function": {"name": "search"}},
                    {"type": "custom", "name": "notes"},
                ],
            },
        }
    )
    assert request.tool_choice == mode
    assert [tool.name for tool in request.tools] == ["search", "notes"]


@pytest.mark.parametrize(
    ("choice", "match"),
    [
        (
            {
                "type": "allowed_tools",
                "allowed_tools": {
                    "mode": "auto",
                    "tools": [{"type": "function", "function": {"name": "missing"}}],
                },
            },
            "undeclared tool",
        ),
        (
            {"type": "allowed_tools", "allowed_tools": {"mode": "none", "tools": []}},
            "tool_choice must be",
        ),
        ({"type": "custom", "custom": {"name": "missing"}}, "not a declared tool"),
    ],
)
def test_invalid_tool_choices_are_rejected(choice: object, match: str) -> None:
    with pytest.raises(OpenAIRequestError, match=match):
        _parse(tool_choice=choice)


def test_function_without_parameters_and_strict_schema_features_are_accepted() -> None:
    request = _parse()
    search, submit, _, _ = request.tools
    assert submit.parameters["properties"] == {}
    assert search.declared["properties"]["actions"]["maxItems"] == 8
    text = _call(
        "search",
        actions=json.dumps([{"type": "grep", "pattern": "QAOA", "path": None}]),
    )
    (call,) = parse_qwen3_coder_output(text, request.tools).calls
    assert json.loads(call.arguments) == {
        "actions": [{"type": "grep", "pattern": "QAOA", "path": None}]
    }


def test_custom_tools_render_as_one_input_and_return_custom_calls() -> None:
    request = _parse()
    rendered = {tool["function"]["name"]: tool for tool in tools_template_wire(request.tools)}
    properties = rendered["apply_patch"]["function"]["parameters"]["properties"]
    assert list(properties) == ["input"]
    assert "lark grammar" in properties["input"]["description"]
    # the public wire keeps the openai custom shape.
    assert tools_wire(request.tools)[2] == PATCH

    text = _call("apply_patch", input="--- a/x\n+++ b/x")
    (call,) = parse_qwen3_coder_output(text, request.tools).calls
    assert call.wire() == {
        "id": call.id,
        "type": "custom",
        "custom": {"name": "apply_patch", "input": "--- a/x\n+++ b/x"},
    }
    assert call.wire(index=0)["index"] == 0


def test_custom_call_history_is_replayed_as_its_input() -> None:
    request = _parse()
    replayed = request.messages[2]["tool_calls"][1]
    assert replayed["type"] == "function"
    assert json.loads(replayed["function"]["arguments"]) == {"input": "in qibo"}


@pytest.mark.parametrize("parallel", [True, False])
def test_parallel_tool_calls_false_returns_one_call(parallel: bool) -> None:
    request = _parse(parallel_tool_calls=parallel)
    assert request.parallel_tool_calls is parallel
    text = _call("submit") + "\n" + _call("notes", input="done")
    parsed = parse_tool_output(text, request.tools, thinking=False, parallel=parallel)
    assert [call.name for call in parsed.calls] == (["submit", "notes"] if parallel else ["submit"])

    stream = ToolCallStreamParser(request.tools, parallel=parallel)
    stream.feed(text)
    assert len(stream.finish().calls) == (2 if parallel else 1)


@pytest.mark.parametrize("parallel", [True, False])
def test_forced_tool_grammar_repeats_only_when_parallel(parallel: bool) -> None:
    request = _parse(tool_choice="required", parallel_tool_calls=parallel)
    spec = tool_choice_structured_outputs(request.tools, request.tool_choice, parallel=parallel)
    regex = spec["regex"]
    one = _call("submit")
    two = one + "\n" + _call("submit")
    assert re.fullmatch(regex, one)
    assert (re.fullmatch(regex, two) is not None) is parallel


def test_parallel_tool_calls_must_be_a_boolean() -> None:
    with pytest.raises(OpenAIRequestError, match="parallel_tool_calls must be a boolean"):
        _parse(parallel_tool_calls="false")


@pytest.mark.parametrize(
    ("effort", "thinking"),
    [
        ("none", False),
        ("minimal", False),
        ("low", True),
        ("medium", True),
        ("high", True),
        ("xhigh", True),
    ],
)
def test_reasoning_effort_turns_thinking_on_or_off(effort: str, thinking: bool) -> None:
    assert _parse(reasoning_effort=effort).chat_template_kwargs["enable_thinking"] is thinking


def test_explicit_enable_thinking_wins_over_reasoning_effort() -> None:
    request = _parse(reasoning_effort="high", chat_template_kwargs={"enable_thinking": False})
    assert request.chat_template_kwargs["enable_thinking"] is False


def test_unknown_reasoning_effort_is_rejected() -> None:
    with pytest.raises(OpenAIRequestError, match="reasoning_effort must be one of"):
        _parse(reasoning_effort="max")


def test_max_completion_tokens_is_max_tokens() -> None:
    assert _parse(max_completion_tokens=321).max_tokens == 321
    assert _parse(max_completion_tokens=321, max_tokens=321).max_tokens == 321
    with pytest.raises(OpenAIRequestError, match="disagree"):
        _parse(max_completion_tokens=321, max_tokens=322)


def test_openai_platform_fields_are_accepted_and_ignored() -> None:
    request = _parse(
        user="u",
        service_tier="auto",
        prompt_cache_key="k",
        safety_identifier="s",
        verbosity="low",
        modalities=["text"],
        store=False,
        metadata={"job": "x"},
        max_tokens=None,
        tool_choice=None,
    )
    assert request.tool_choice == "auto"
    with pytest.raises(OpenAIRequestError, match="user must be a string"):
        _parse(user=7)


def test_strict_false_response_format_is_accepted() -> None:
    request = parse_chat_request(
        {
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "x", "strict": False, "schema": {"type": "object"}},
            },
        },
        require_model=True,
        allow_managed_selectors=False,
    )
    assert request.structured_outputs == {"json": {"type": "object"}}


@pytest.mark.parametrize(
    "fields",
    [
        {"functions": [{"name": "f", "parameters": {"type": "object"}}]},
        {"function_call": "auto"},
    ],
)
def test_deprecated_functions_interface_points_to_tools(fields: dict[str, Any]) -> None:
    payload = {"model": "m", "messages": [{"role": "user", "content": "hi"}], **fields}
    with pytest.raises(
        OpenAIRequestError, match=r"deprecated by openai.*send tools and tool_choice"
    ):
        parse_chat_request(payload, require_model=True, allow_managed_selectors=False)


def test_hosted_serving_accepts_custom_tools_and_single_calls() -> None:
    hosted = OpenAIGenerateRequest(
        model_id="base",
        generation_id="g",
        messages=[{"role": "user", "content": "patch it"}],
        tools=[SUBMIT, PATCH],
        tool_choice="required",
        parallel_tool_calls=False,
    )
    assert hosted.parallel_tool_calls is False
    assert hosted.tools[1] == PATCH
    assert normalize_tools(hosted.tools)[1].custom


def _nullable_tools(schema: dict[str, Any]):
    return normalize_tools(
        [
            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "parameters": {
                        "type": "object",
                        "properties": {"x": schema},
                        "required": ["x"],
                        "additionalProperties": False,
                    },
                },
            }
        ]
    )


@pytest.mark.parametrize(
    "schema",
    [{"type": ["string", "null"]}, {"anyOf": [{"type": "string"}, {"type": "null"}]}],
    ids=["type-list", "any-of"],
)
def test_nullable_string_keeps_digit_text_a_string(schema: dict[str, Any]) -> None:
    """openai strict mode spells an optional string `["string", "null"]`; text that happens to
    be json of another type (a number) must stay the string the model wrote."""

    tools = _nullable_tools(schema)
    decoded = {}
    for raw in ("123", "null", "plain text", "true"):
        (call,) = parse_qwen3_coder_output(_call("lookup", x=raw), tools).calls
        decoded[raw] = json.loads(call.arguments)["x"]
    assert decoded == {"123": "123", "null": None, "plain text": "plain text", "true": "true"}

    history = [
        {"role": "user", "content": "go"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": '{"x":"123"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
    ]
    request = parse_chat_request(
        {"model": "m", "messages": history, "tools": tools_wire(tools)},
        require_model=True,
        allow_managed_selectors=False,
    )
    assert request.tools[0].name == "lookup"


def test_any_of_with_a_type_list_branch_is_a_union_not_a_crash() -> None:
    tools = _nullable_tools({"anyOf": [{"type": ["integer", "boolean"]}, {"type": "null"}]})
    for raw, expected in (("5", 5), ("true", True), ("null", None)):
        (call,) = parse_qwen3_coder_output(_call("lookup", x=raw), tools).calls
        assert json.loads(call.arguments)["x"] == expected
    assert not parse_qwen3_coder_output(_call("lookup", x='"text"'), tools).calls


def test_training_refuses_custom_tools_rather_than_render_a_prompt_serving_never_shows() -> None:
    from types import SimpleNamespace

    from flash.engine.profiling.sft_tools import sft_row_tools
    from flash.envs.loading.adapter import _declared_tool_schemas

    with pytest.raises(ValueError, match="sft tools: custom tools are supported for serving only"):
        sft_row_tools({"tools": [SUBMIT, PATCH]})
    assert sft_row_tools({"tools": [SUBMIT]}) == tools_wire(normalize_tools([SUBMIT]))
    with pytest.raises(ValueError, match="environment tool_schemas: custom tools"):
        _declared_tool_schemas(SimpleNamespace(tool_schemas=[PATCH]))


@pytest.mark.parametrize("effort", [[], {}, 1, None])
def test_non_string_reasoning_effort_is_a_request_error(effort: object) -> None:
    if effort is None:
        assert "enable_thinking" not in _parse(reasoning_effort=None).chat_template_kwargs
        return
    with pytest.raises(OpenAIRequestError, match="reasoning_effort must be one of"):
        _parse(reasoning_effort=effort)


def test_a_root_ref_keeps_the_referenced_fields() -> None:
    tools = normalize_tools(
        [
            {
                "type": "function",
                "function": {
                    "name": "find",
                    "parameters": {
                        "type": "object",
                        "$ref": "#/$defs/Args",
                        "$defs": {
                            "Args": {
                                "type": "object",
                                "properties": {"query": {"type": "string"}},
                                "required": ["query"],
                                "additionalProperties": False,
                            }
                        },
                    },
                },
            }
        ]
    )
    assert tools[0].parameters["required"] == ["query"]
    (call,) = parse_qwen3_coder_output(_call("find", query="QAOA"), tools).calls
    assert json.loads(call.arguments) == {"query": "QAOA"}


def test_a_declaration_nested_past_the_bound_is_a_request_error() -> None:
    deep: dict[str, Any] = {"type": "string"}
    for _ in range(70):
        deep = {"type": "array", "items": deep}
    with pytest.raises(OpenAIRequestError, match="nests deeper than 64 levels"):
        _parse(
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "deep",
                        "parameters": {"type": "object", "properties": {"x": deep}},
                    },
                }
            ]
        )


def test_quoted_text_under_a_nullable_string_keeps_its_quotes() -> None:
    tools = _nullable_tools({"type": ["string", "null"]})
    (call,) = parse_qwen3_coder_output(_call("lookup", x='"hello"'), tools).calls
    assert json.loads(call.arguments)["x"] == '"hello"'

    history = [
        {"role": "user", "content": "go"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": json.dumps({"x": '"hello"'})},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
    ]
    request = parse_chat_request(
        {"model": "m", "messages": history, "tools": tools_wire(tools)},
        require_model=True,
        allow_managed_selectors=False,
    )
    assert request.tools[0].name == "lookup"


@pytest.mark.parametrize(
    "choice",
    [
        {"type": "allowed_tools", "allowed_tools": {"mode": [], "tools": [SUBMIT]}},
        {"type": "allowed_tools", "allowed_tools": {"mode": {}, "tools": [SUBMIT]}},
        {
            "type": "allowed_tools",
            "allowed_tools": {"mode": "auto", "tools": [{"type": [], "name": "submit"}]},
        },
    ],
)
def test_malformed_allowed_tools_is_a_request_error(choice: dict[str, Any]) -> None:
    with pytest.raises(OpenAIRequestError, match="tool_choice must be"):
        _parse(tool_choice=choice)


@pytest.mark.parametrize(
    "tool",
    [
        {"type": [], "function": {"name": "f"}},
        {"type": "custom", "custom": {"name": "c", "format": {"type": []}}},
        {
            "type": "custom",
            "custom": {
                "name": "c",
                "format": {"type": "grammar", "grammar": {"syntax": {}, "definition": "x"}},
            },
        },
    ],
    ids=["tool-type", "format-type", "grammar-syntax"],
)
def test_unhashable_tool_fields_are_request_errors(tool: dict[str, Any]) -> None:
    with pytest.raises(OpenAIRequestError):
        _parse(tools=[tool])


@pytest.mark.parametrize("outer_type", [True, False], ids=["typed-object", "untyped"])
def test_all_of_fields_survive_next_to_an_explicit_object_type(outer_type: bool) -> None:
    parameters: dict[str, Any] = {
        "allOf": [
            {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
            {"properties": {"limit": {"type": "integer"}}},
        ]
    }
    if outer_type:
        parameters["type"] = "object"
    tools = normalize_tools(
        [{"type": "function", "function": {"name": "find", "parameters": parameters}}]
    )
    assert tools[0].parameters["required"] == ["query"]
    assert "properties" not in tools[0].declared or tools[0].declared["properties"] == {}
    (call,) = parse_qwen3_coder_output(_call("find", limit="3", query="QAOA"), tools).calls
    assert json.loads(call.arguments) == {"query": "QAOA", "limit": 3}


def test_object_fields_declared_in_any_of_are_accepted() -> None:
    payload = {
        "type": "object",
        "anyOf": [
            {"properties": {"query": {"type": "string"}}, "required": ["query"]},
            {"properties": {"id": {"type": "integer"}}, "required": ["id"]},
        ],
    }
    tools = _nullable_tools(payload)
    for value in ({"query": "hello"}, {"id": 7}):
        (call,) = parse_qwen3_coder_output(_call("lookup", x=json.dumps(value)), tools).calls
        assert json.loads(call.arguments)["x"] == value


def test_a_surrogate_in_a_custom_grammar_is_a_request_error() -> None:
    bad = {
        "type": "custom",
        "custom": {
            "name": "c",
            "format": {"type": "grammar", "grammar": {"syntax": "lark", "definition": "a\ud800"}},
        },
    }
    with pytest.raises(OpenAIRequestError, match="unpaired surrogate"):
        _parse(tools=[bad])


def test_a_union_with_an_enum_branch_keeps_digit_text_a_string() -> None:
    tools = _nullable_tools({"anyOf": [{"type": "string", "enum": ["123"]}, {"type": "boolean"}]})
    (call,) = parse_qwen3_coder_output(_call("lookup", x="123"), tools).calls
    assert json.loads(call.arguments)["x"] == "123"


@pytest.mark.parametrize("extra", [{"required": 1}, {"properties": 1}])
def test_malformed_fields_beside_all_of_do_not_crash(extra: dict[str, Any]) -> None:
    """a malformed keyword is shown to the model like any other, never a server error."""

    parameters = {"type": "object", "allOf": [{"type": "object"}], **extra}
    request = _parse(
        tools=[{"type": "function", "function": {"name": "f", "parameters": parameters}}]
    )
    assert request.tools[0].name == "f"


@pytest.mark.parametrize(
    ("fields", "match"),
    [
        ({"logit_bias": {"50256": -100}}, "unsupported chat request field"),
        ({"audio": {"voice": "alloy", "format": "wav"}}, "unsupported chat request field"),
        ({"web_search_options": {}}, "unsupported chat request field"),
        ({"modalities": ["text", "audio"]}, "flash returns text only"),
    ],
)
def test_fields_that_would_change_the_output_are_not_silently_ignored(
    fields: dict[str, Any], match: str
) -> None:
    with pytest.raises(OpenAIRequestError, match=match):
        _parse(**fields)


def _object_tool(parameters: dict[str, Any]) -> Any:
    return _parse(
        tools=[{"type": "function", "function": {"name": "lookup", "parameters": parameters}}]
    ).tools


def test_typed_additional_properties_keep_the_declared_type() -> None:
    tools = _object_tool({"type": "object", "additionalProperties": {"type": "string"}})
    (call,) = parse_qwen3_coder_output(_call("lookup", x="123"), tools).calls
    assert json.loads(call.arguments) == {"x": "123"}


@pytest.mark.parametrize(
    "parameters",
    [
        {
            "type": "object",
            "properties": {"common": {"type": "string"}},
            "anyOf": [
                {"properties": {"query": {"type": "string"}}, "required": ["query"]},
                {"properties": {"id": {"type": "integer"}}, "required": ["id"]},
            ],
        },
        {
            "type": "object",
            "allOf": [
                {
                    "allOf": [
                        {
                            "type": "object",
                            "properties": {"query": {"type": "string"}},
                            "required": ["query"],
                        }
                    ]
                }
            ],
        },
    ],
)
def test_branch_owned_fields_are_accepted(parameters: dict[str, Any]) -> None:
    tools = _object_tool(parameters)
    (call,) = parse_qwen3_coder_output(_call("lookup", query="hello"), tools).calls
    assert json.loads(call.arguments)["query"] == "hello"
