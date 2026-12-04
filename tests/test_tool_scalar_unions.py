import json
from decimal import Decimal

import pytest

from flash.serve.request.openai import parse_chat_request
from flash.serve.request.tool_calls import normalize_tools, validate_tool_history_replay
from flash.serve.runtime.tool_calls import ToolCallStreamParser, parse_qwen3_coder_output


def declaration(cell_type=None):
    return [
        {
            "type": "function",
            "function": {
                "name": "store",
                "parameters": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["values"],
                    "properties": {
                        "values": {
                            "type": "array",
                            "items": {
                                "type": "array",
                                "items": {
                                    "type": cell_type
                                    if cell_type is not None
                                    else ["string", "number", "boolean", "null"],
                                },
                            },
                        }
                    },
                },
            },
        }
    ]


def call(payload):
    return (
        f"<tool_call><function=store><parameter=values>{payload}</parameter></function></tool_call>"
    )


def test_mixed_cells_survive_request_streaming_and_history():
    raw = declaration()
    tools = normalize_tools(raw)
    parse_chat_request(
        {"messages": [{"role": "user", "content": "write cells"}], "tools": raw},
        require_model=False,
        allow_managed_selectors=True,
    )
    payload = '[["12","=SUM(A1:A2)",true,false,null,9007199254740993.0,1e-400,1.25]]'
    text = call(payload)
    result = parse_qwen3_coder_output(text, tools, id_factory=lambda: "call_fixed")
    parser = ToolCallStreamParser(tools, id_factory=lambda: "call_fixed")
    assert all(parser.feed(character) == "" for character in text)
    assert parser.finish() == result
    arguments = result.calls[0].arguments
    assert json.loads(arguments, parse_float=Decimal)["values"] == json.loads(
        payload, parse_float=Decimal
    )
    messages = [
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_fixed",
                    "type": "function",
                    "function": {"name": "store", "arguments": arguments},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_fixed", "content": "ok"},
    ]
    validate_tool_history_replay(messages, tools)


@pytest.mark.parametrize("payload", ["[[{}]]", "[[[]]]", '[["\\ud800"]]', "[[NaN]]"])
def test_invalid_cells_are_not_executable(payload):
    assert not parse_qwen3_coder_output(call(payload), normalize_tools(declaration())).calls


@pytest.mark.parametrize(
    "types",
    [[], ["unknown"], [None], [["string"]]],
)
def test_unusable_type_lists_leave_the_value_untyped(types):
    """openai accepts any json schema, so a type flash cannot use constrains nothing."""

    tools = normalize_tools(declaration(types))
    assert parse_qwen3_coder_output(call('[["text", 1, null]]'), tools).calls


@pytest.mark.parametrize(
    ("types", "payload"), [(["object", "null"], "[[null, {}]]"), (["array"], "[[[1]]]")]
)
def test_container_type_lists_are_accepted(types, payload):
    tools = normalize_tools(declaration(types))
    assert parse_qwen3_coder_output(call(payload), tools).calls


def test_direct_union_parses_each_member_type():
    raw = declaration()
    raw[0]["function"]["parameters"]["properties"]["values"] = {"type": ["string", "number"]}
    tools = normalize_tools(raw)
    name = tools[0].name
    decoded = {}
    for value in ("abc", "12", "1.5"):
        text = (
            f"<tool_call>\n<function={name}>\n<parameter=values>\n{value}\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        (parsed,) = parse_qwen3_coder_output(text, tools).calls
        decoded[value] = parsed.arguments
    assert decoded == {
        "abc": '{"values":"abc"}',
        "12": '{"values":12}',
        "1.5": '{"values":1.5}',
    }


def test_nested_object_union_and_enum():
    raw = declaration()
    raw[0]["function"]["parameters"]["properties"]["values"] = {
        "type": "object",
        "additionalProperties": False,
        "required": ["cell"],
        "properties": {"cell": {"type": ["boolean", "integer"], "enum": [True, 2]}},
    }
    tools = normalize_tools(raw)
    for payload in ['{"cell":true}', '{"cell":2.0}']:
        assert parse_qwen3_coder_output(call(payload), tools).calls
    for payload in ['{"cell":1}', '{"cell":false}', '{"cell":2.5}']:
        assert not parse_qwen3_coder_output(call(payload), tools).calls


def test_integer_union_preserves_number_semantics_and_copies_definition():
    raw = declaration(["integer", "null"])
    tools = normalize_tools(raw)
    raw[0]["function"]["parameters"]["properties"]["values"]["items"]["items"]["type"].append(
        "number"
    )
    assert not parse_qwen3_coder_output(call("[[1.5]]"), tools).calls
    assert not parse_qwen3_coder_output(call("[[true]]"), tools).calls
    result = parse_qwen3_coder_output(call("[[2.0,null]]"), tools)
    assert json.loads(result.calls[0].arguments)["values"] == [[2, None]]
    result = parse_qwen3_coder_output(call("[[1.5]]"), normalize_tools(raw))
    assert json.loads(result.calls[0].arguments)["values"] == [[1.5]]
