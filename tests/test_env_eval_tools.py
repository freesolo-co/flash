"""`flash env eval` on a native tool-calling environment grades it the way GRPO trains it.

Every request carries the environment's `tool_schemas` as `tools`, each served tool call is
executed through the environment's own `step_episode`, the `role: "tool"` replies go back on the
next request, and the episode ends on the env's done signal or its turn budget. The serving client
is mocked with the real serving parser, so the responses have exactly the shape serving returns.
"""

from __future__ import annotations

import argparse
import json
from typing import ClassVar

import pytest

from flash.cli.commands.env.testing import episode as episode_module
from flash.cli.commands.env.testing import eval as env_eval
from flash.envs.meta.evaluations import EvalCase, EvalResult
from flash.serve.request.tool_call_text import render_tool_call_text
from flash.serve.request.tool_calls import normalize_tools, tools_wire
from flash.serve.runtime.reasoning_tools import parse_tool_output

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
CALL = "<tool_call>\n<function=get_order>\n<parameter=order_id>\nA1\n</parameter>\n</function>\n</tool_call>"
ANSWER = "Order A1 has shipped."


def _png_data_uri() -> str:
    import base64
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), (10, 120, 200)).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def _env_class(*, schemas, steps, turns=4, image_uri=None):
    from freesolo.environments import (
        EnvironmentEpisode,
        EnvironmentMultiTurn,
        EnvironmentStepResult,
        RewardResult,
    )

    class _SupportEnv(EnvironmentMultiTurn):
        dataset: ClassVar[list] = [{"input": "Where is order A1?"}]
        tool_schemas = schemas

        def start_episode(self, example, prompt_text):
            user = (
                example.input
                if image_uri is None
                else [
                    {"type": "image_url", "image_url": {"url": image_uri}},
                    {"type": "text", "text": example.input},
                ]
            )
            return [
                {"role": "system", "content": "support"},
                {"role": "user", "content": user},
            ]

        def max_episode_turns(self, example) -> int:
            return turns

        def step_episode(self, example, messages, assistant_response):
            steps.append((json.loads(json.dumps(messages[-1])), assistant_response))
            replies = tuple(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "name": call["function"]["name"],
                    "content": json.dumps({"order_id": "A1", "status": "shipped"}),
                }
                for call in messages[-1].get("tool_calls") or []
            )
            return EnvironmentStepResult(done=not replies, messages=replies)

        def score_episode(self, example, episode: EnvironmentEpisode) -> RewardResult:
            return RewardResult(score=1.0, threshold=1.0)

    return _SupportEnv


def _adapter(*, schemas=TOOLS, steps=None, turns=4, image_uri=None):
    from flash.envs.loading.adapter import FreesoloEnvironment

    env_class = _env_class(
        schemas=schemas, steps=[] if steps is None else steps, turns=turns, image_uri=image_uri
    )
    return FreesoloEnvironment(env_class(), "support", source=None)


def _served(raw: str) -> dict:
    """A non-streaming chat response for raw model text, parsed the way serving parses it."""
    parsed = parse_tool_output(raw, normalize_tools(TOOLS))
    message: dict = {"role": "assistant", "content": parsed.content}
    if parsed.calls:
        message["tool_calls"] = [call.wire() for call in parsed.calls]
    return {"choices": [{"index": 0, "message": message, "finish_reason": "stop"}]}


class _ToolClient:
    def __init__(self, raws):
        self._raws = iter(raws)
        self.requests: list[dict] = []

    def chat(self, target, messages, temperature=0.0, max_tokens=512, **kwargs):
        self.requests.append({"messages": json.loads(json.dumps(messages)), **kwargs})
        return _served(next(self._raws))

    def chat_stream(self, *args, **kwargs):
        raise AssertionError("a tool environment must not use the tool-less stream")


class _TranscriptSuite:
    name = "episodes"
    grades_episodes = True

    def score(self, case, response, state=None):
        messages = (state or {}).get("messages") or []
        called = any(m.get("tool_calls") for m in messages if m.get("role") == "assistant")
        answered = messages[-1].get("role") == "assistant" and ANSWER in str(
            messages[-1].get("content")
        )
        return EvalResult(
            case_id=case.id or "c",
            passed=called and answered,
            score=float(called and answered),
            response=str(response),
        )


def _args():
    return argparse.Namespace(temperature=0.0, max_tokens=64, concurrency=1)


def test_tool_call_is_executed_and_the_episode_graded_on_the_final_answer() -> None:
    steps: list = []
    environment = _adapter(steps=steps)
    client = _ToolClient([CALL, ANSWER])
    case = EvalCase(id="a1", input="Where is order A1?")

    (result,) = episode_module._run_episode_cases(
        client, "flash-1/final", _TranscriptSuite(), [case], _args(), environment
    )

    assert result.error is None
    assert result.passed
    assert result.score == 1.0
    # every request carries the env's tools, exactly as GRPO renders them
    assert [request["tools"] for request in client.requests] == [WIRE, WIRE]
    # the env stepped on the parsed turn, with the raw text as assistant_response (training's shape)
    first_turn, raw = steps[0]
    function = first_turn["tool_calls"][0]["function"]
    assert function["name"] == "get_order"
    assert json.loads(function["arguments"]) == {"order_id": "A1"}
    assert "<tool_call>" in raw
    assert "get_order" in raw
    # the second request replays the call and its tool result
    second = client.requests[1]["messages"]
    assert second[-2]["role"] == "assistant"
    assert second[-2]["tool_calls"]
    assert second[-1]["role"] == "tool"
    assert second[-1]["tool_call_id"] == second[-2]["tool_calls"][0]["id"]
    assert json.loads(second[-1]["content"])["status"] == "shipped"

    # the uploaded case records the whole trajectory in the panel's transcript form
    payload = env_eval._case_payload(case, result)
    transcript = json.loads(payload["input"])
    assert [m["role"] for m in transcript] == ["system", "user", "assistant", "tool", "assistant"]
    assert "get_order" in transcript[2]["content"]
    assert transcript[2]["tool_calls"]
    assert "shipped" in transcript[3]["content"]
    assert transcript[4]["content"] == ANSWER
    assert payload["actual"] == ANSWER


def test_malformed_tool_call_is_plain_content_the_env_sees_as_a_bad_action() -> None:
    steps: list = []
    environment = _adapter(steps=steps)
    # an undeclared tool: serving leaves the text as content with no tool_calls
    malformed = "<tool_call>\n<function=delete_order>\n</function>\n</tool_call>"
    client = _ToolClient([malformed])

    (result,) = episode_module._run_episode_cases(
        client,
        "flash-1/final",
        _TranscriptSuite(),
        [EvalCase(id="m", input="x")],
        _args(),
        environment,
    )

    assert result.error is None
    assert not result.passed
    assert result.score == 0.0
    assert len(client.requests) == 1
    turn, raw = steps[0]
    assert "tool_calls" not in turn
    assert raw == malformed


def test_episode_stops_at_the_env_turn_budget() -> None:
    environment = _adapter(turns=2)
    client = _ToolClient([CALL] * 10)

    (result,) = episode_module._run_episode_cases(
        client,
        "flash-1/final",
        _TranscriptSuite(),
        [EvalCase(id="t", input="x")],
        _args(),
        environment,
    )

    assert len(client.requests) == 2
    assert result.error is None
    assert not result.passed


def test_tool_env_image_case_sends_the_image_with_the_tools() -> None:
    # an image case on a tool environment is generated like a text one: the request carries the
    # image block AND the declarations, and the served call comes back as the raw turn text.
    client = _ToolClient([CALL])
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    prompt = [{"role": "user", "content": [image, {"type": "text", "text": "Where is A1?"}]}]
    outcome = env_eval._generate_case(client, "flash-1/final", prompt, _args(), WIRE)
    assert not isinstance(outcome, env_eval._GenerationFailure)
    assert "<function=get_order>" in outcome
    assert "A1" in outcome
    (request,) = client.requests
    assert request["tools"] == WIRE
    assert request["messages"] == prompt


def test_image_tool_episode_replays_the_image_the_call_and_the_result() -> None:
    steps: list = []
    environment = _adapter(steps=steps, image_uri=_png_data_uri())
    client = _ToolClient([CALL, ANSWER])

    (result,) = episode_module._run_episode_cases(
        client,
        "flash-1/final",
        _TranscriptSuite(),
        [EvalCase(id="img", input="Where is order A1?")],
        _args(),
        environment,
    )

    assert result.error is None
    assert result.passed
    assert [request["tools"] for request in client.requests] == [WIRE, WIRE]
    assert json.loads(steps[0][0]["tool_calls"][0]["function"]["arguments"]) == {"order_id": "A1"}
    for request in client.requests:
        user = request["messages"][1]
        assert user["role"] == "user"
        (image,) = [block for block in user["content"] if block["type"] == "image_url"]
        assert image["image_url"]["url"].startswith("data:image/png;base64,")
    # the image normalization keeps the openai tool fields the second turn replays
    second = client.requests[1]["messages"]
    assert second[-2]["role"] == "assistant"
    assert second[-2]["tool_calls"][0]["function"]["name"] == "get_order"
    assert second[-1]["role"] == "tool"
    assert second[-1]["tool_call_id"] == second[-2]["tool_calls"][0]["id"]


def test_single_reply_suite_on_a_tool_env_sees_the_call_in_the_raw_text() -> None:
    environment = _adapter()
    client = _ToolClient([CALL])

    class FirstAction:
        name = "first"

        def score(self, case, response):
            return "get_order" in response and "A1" in response

    (result,) = env_eval._run_cases(
        client,
        "flash-1/final",
        FirstAction(),
        [EvalCase(id="f", input="Where is A1?")],
        _args(),
        environment,
    )
    assert result.passed
    assert client.requests[0]["tools"] == WIRE
    assert result.transcript is None


def test_reasoning_is_rejoined_ahead_of_the_rendered_call() -> None:
    call = parse_tool_output(CALL, normalize_tools(TOOLS)).calls[0].wire()
    payload = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "reasoning_content": "look it up",
                    "tool_calls": [call],
                }
            }
        ]
    }
    text = env_eval._served_tool_turn(payload, WIRE)
    assert text.startswith("<think>look it up</think><tool_call>")
    reparsed = parse_tool_output(text, normalize_tools(TOOLS), thinking=True)
    assert [c.arguments for c in reparsed.calls] == [call["function"]["arguments"]]


@pytest.mark.parametrize(
    "arguments", [{"order_id": "A1"}, {"order_id": "multi\nline"}, {"order_id": ""}]
)
def test_rendered_call_round_trips_through_the_serving_parser(arguments) -> None:
    call = {"function": {"name": "get_order", "arguments": json.dumps(arguments)}}
    parsed = parse_tool_output(render_tool_call_text(call), normalize_tools(TOOLS))
    assert [json.loads(c.arguments) for c in parsed.calls] == [arguments]


def test_tool_free_environment_keeps_the_stream_and_sends_no_tools() -> None:
    environment = _adapter(schemas=None)
    calls: list = []

    class StreamClient:
        def chat(self, *args, **kwargs):
            raise AssertionError("a tool-free environment keeps the streaming path")

        def chat_stream(self, target, messages, **kwargs):
            calls.append(kwargs)
            yield ANSWER

    assert env_eval._environment_tools(environment) is None
    (result,) = episode_module._run_episode_cases(
        StreamClient(),
        "flash-1/final",
        _TranscriptSuite(),
        [EvalCase(id="n", input="x")],
        _args(),
        environment,
    )
    assert calls
    assert all("tools" not in kwargs for kwargs in calls)
    assert result.error is None
