"""focused hosted sampling parity regressions."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from flash.serving.src.engine.lora_engine import _LoraEngineImpl
from flash.serving.src.engine.model_config import reasoning_parser_for, tool_parser_for
from flash.serving.src.http.routing import AdapterRouter
from flash.serving.src.io.openai_request import OpenAIGenerateRequest
from flash.serving.src.io.openai_stream import openai_chat_stream
from flash.serving.src.io.schemas import AdapterRecord, GenerateRequest, internal_adapter_payload
from flash.serving.src.store.registry import AdapterRegistry

QWEN = "Qwen/Qwen3.5-9B"


class _Tokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [ord(character) for character in text]

    def apply_chat_template(self, messages: Any, **kwargs: Any) -> list[int]:
        del messages, kwargs
        return [1, 2, 3]


class _Logprob:
    def __init__(self, value: float, token: str) -> None:
        self.logprob = value
        self.decoded_token = token


class _BufferedChoiceEngine:
    def __init__(self) -> None:
        self.sampling_params: Any = None

    async def generate(self, _prompt: Any, sampling: Any, _request_id: str, **_kwargs: Any):
        self.sampling_params = sampling
        outputs = []
        for index in range(sampling.n):
            token_id = 10 + index
            token = chr(ord("a") + index)
            outputs.append(
                SimpleNamespace(
                    index=index,
                    text=f"answer-{index}",
                    finish_reason="stop" if index != 3 else "length",
                    token_ids=[token_id],
                    logprobs=[
                        {
                            token_id: _Logprob(-0.1 - index, token),
                            100 + index: _Logprob(-1.0, f"alt-{index}"),
                        }
                    ],
                )
            )
        yield SimpleNamespace(
            outputs=outputs,
            prompt_token_ids=[1, 2],
            num_cached_tokens=1,
        )


class _ToolChoiceEngine:
    async def generate(self, _prompt: Any, _sampling: Any, _request_id: str, **_kwargs: Any):
        yield SimpleNamespace(
            outputs=[
                SimpleNamespace(
                    index=0,
                    text=(
                        "<tool_call>\n<function=weather>\n"
                        "<parameter=city>\nParis\n</parameter>\n"
                        "</function>\n</tool_call>  \n\t"
                    ),
                    finish_reason="stop",
                    token_ids=[10, 11],
                    logprobs=None,
                )
            ],
            prompt_token_ids=[1, 2],
            num_cached_tokens=0,
        )


class _StreamingToolChoiceEngine:
    async def generate(self, _prompt: Any, _sampling: Any, _request_id: str, **_kwargs: Any):
        for text, token_id, finish_reason in (
            ("<tool_call>\n<function=weather>\n", 10, None),
            (
                "<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>  \n",
                11,
                "stop",
            ),
        ):
            yield SimpleNamespace(
                outputs=[
                    SimpleNamespace(
                        index=0,
                        text=text,
                        finish_reason=finish_reason,
                        token_ids=[token_id],
                        logprobs=None,
                    )
                ],
                prompt_token_ids=[1, 2],
                num_cached_tokens=0,
            )


class _InterleavedToolChoiceEngine:
    async def generate(self, _prompt: Any, _sampling: Any, _request_id: str, **_kwargs: Any):
        fragments = (
            (1, "<tool_call><function=weather><parameter=city>To", 31, None),
            (0, "<tool_call><function=weather><parameter=city>Par", 30, None),
            (1, "kyo</parameter></function></tool_call>", 33, "stop"),
            (0, "is</parameter></function></tool_call>", 32, "stop"),
        )
        for index, text, token_id, finish_reason in fragments:
            yield SimpleNamespace(
                outputs=[
                    SimpleNamespace(
                        index=index,
                        text=text,
                        finish_reason=finish_reason,
                        token_ids=[token_id],
                        logprobs=None,
                    )
                ],
                prompt_token_ids=[1, 2, 3],
                num_cached_tokens=0,
            )


class _InterleavedChoiceEngine:
    def __init__(self) -> None:
        self.sampling_params: Any = None

    async def generate(self, _prompt: Any, sampling: Any, _request_id: str, **_kwargs: Any):
        self.sampling_params = sampling
        for outputs in (
            [self._output(1, "b1", 21, None)],
            [self._output(0, "a0", 20, None)],
            [self._output(1, "b2", 22, "length")],
            [self._output(0, "a1", 23, "stop")],
        ):
            yield SimpleNamespace(
                outputs=outputs,
                prompt_token_ids=[1, 2, 3],
                num_cached_tokens=1,
            )

    @staticmethod
    def _output(index: int, text: str, token_id: int, finish_reason: str | None) -> Any:
        return SimpleNamespace(
            index=index,
            text=text,
            finish_reason=finish_reason,
            token_ids=[token_id],
            logprobs=[{token_id: _Logprob(-0.25, text)}],
        )


def _tool_payload() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                    "additionalProperties": False,
                },
            },
        }
    ]


def _historical_tool_messages(argument: str, call_id: str = "call_1") -> list[dict[str, Any]]:
    return [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": "weather", "arguments": argument},
                }
            ],
        },
        {"role": "tool", "tool_call_id": call_id, "content": "ok"},
    ]


def _engine(
    vllm_engine: Any,
    *,
    thinking: bool = False,
    structured_outputs: dict[str, Any] | None = None,
) -> _LoraEngineImpl:
    engine = object.__new__(_LoraEngineImpl)
    engine.base_model = QWEN
    engine.reasoning_parser = reasoning_parser_for(QWEN)
    engine.tool_parser = tool_parser_for(QWEN)
    engine.tokenizer = _Tokenizer()
    engine.registry = AdapterRegistry()
    engine.registry.hydrate(
        [
            AdapterRecord(
                model_id="adapter",
                repo_id=QWEN,
                base_model=QWEN,
                serve_base_model=True,
                thinking=thinking,
                status="ready",
                structured_outputs=structured_outputs,
            )
        ]
    )
    engine._adapter_locks = {}
    engine._adapter_locks_guard = asyncio.Lock()
    engine.engine = vllm_engine
    return engine


def _forwarded_base_record(engine: _LoraEngineImpl) -> dict[str, Any]:
    record = engine.registry.get(None, "adapter")
    assert record is not None
    return internal_adapter_payload(record)


def test_hosted_base_model_engine_honors_boolean_thinking_override() -> None:
    engine = _engine(_BufferedChoiceEngine(), thinking=True)
    result = asyncio.run(
        engine._generate(
            {
                "model_id": "adapter",
                "messages": [{"role": "user", "content": "hi"}],
                "logprobs": True,
                "top_logprobs": 1,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            _forwarded_base_record(engine),
        )
    )
    assert result["thinking"] is False


def test_hosted_buffered_generation_parses_qualified_tool_calls() -> None:
    engine = _engine(_ToolChoiceEngine())
    result = asyncio.run(
        engine._generate(
            {
                "model_id": "adapter",
                "messages": [{"role": "user", "content": "weather"}],
                "tools": _tool_payload(),
                "tool_choice": "auto",
                "parallel_tool_calls": True,
            },
            _forwarded_base_record(engine),
        )
    )
    choice = result["choices"][0]
    assert choice["text"] == ""
    assert choice["finish_reason"] == "tool_calls"
    assert choice["tool_calls"][0]["function"] == {
        "name": "weather",
        "arguments": '{"city":"Paris"}',
    }
    assert result["completion_tokens"] == 2


def test_hosted_stream_reports_hidden_tool_usage_before_structured_delta() -> None:
    engine = _engine(_StreamingToolChoiceEngine())

    async def collect() -> list[dict[str, Any]]:
        return [
            event
            async for event in engine._stream_generate(
                {
                    "model_id": "adapter",
                    "messages": [{"role": "user", "content": "weather"}],
                    "tools": _tool_payload(),
                    "tool_choice": "auto",
                    "parallel_tool_calls": True,
                },
                _forwarded_base_record(engine),
            )
        ]

    events = asyncio.run(collect())
    progress = [event for event in events if event["type"] == "usage_progress"]
    tool_delta = next(event for event in events if event.get("tool_calls"))
    assert [event["completion_tokens"] for event in progress] == [1, 2]
    assert tool_delta["completion_tokens"] == 2
    assert tool_delta["tool_calls"][0]["function"]["arguments"] == '{"city":"Paris"}'
    assert events[-1]["completion_tokens"] == 2
    assert events[-1]["choices"][0]["text"] == ""
    assert events[-1]["choices"][0]["tool_calls"] == tool_delta["tool_calls"]


@pytest.mark.parametrize("streaming", [False, True], ids=["buffered", "streaming"])
def test_hosted_tools_reject_effective_persisted_structured_default_after_resolution(
    streaming: bool,
) -> None:
    vllm_engine = _BufferedChoiceEngine()
    engine = _engine(vllm_engine, structured_outputs={"choice": ["sunny", "rainy"]})
    resolved: list[str] = []
    original_resolve = engine._lora_request

    async def resolve(model_id: str, record_dict: dict[str, Any] | None = None):
        result = await original_resolve(model_id, record_dict)
        resolved.append(result[1].model_id)
        return result

    engine._lora_request = resolve
    payload = {
        "model_id": "adapter",
        "messages": [{"role": "user", "content": "weather"}],
        "tools": _tool_payload(),
        "tool_choice": "auto",
        "parallel_tool_calls": True,
    }

    record = _forwarded_base_record(engine)

    async def exercise() -> None:
        if streaming:
            async for _event in engine._stream_generate(payload, record):
                pass
        else:
            await engine._generate(payload, record)

    with pytest.raises(ValueError, match=r"tools cannot be combined.*structured outputs"):
        asyncio.run(exercise())

    assert resolved == ["adapter"]
    assert vllm_engine.sampling_params is None


@pytest.mark.parametrize("streaming", [False, True], ids=["buffered", "streaming"])
def test_hosted_tool_choice_none_allows_effective_structured_default(streaming: bool) -> None:
    vllm_engine = _BufferedChoiceEngine()
    engine = _engine(vllm_engine, structured_outputs={"choice": ["sunny", "rainy"]})
    payload = {
        "model_id": "adapter",
        "messages": [{"role": "user", "content": "weather"}],
        "tools": _tool_payload(),
        "tool_choice": "none",
        "parallel_tool_calls": True,
    }

    record = _forwarded_base_record(engine)

    async def exercise() -> None:
        if streaming:
            async for _event in engine._stream_generate(payload, record):
                pass
        else:
            await engine._generate(payload, record)

    asyncio.run(exercise())

    assert vllm_engine.sampling_params.structured_outputs is not None


def _buffered_result(
    choice_count: int, *, top_logprobs: int = 3
) -> tuple[_BufferedChoiceEngine, dict[str, Any]]:
    vllm_engine = _BufferedChoiceEngine()
    engine = _engine(vllm_engine)
    result = asyncio.run(
        engine._generate(
            {
                "model_id": "adapter",
                "prompt": "hi",
                "temperature": 0.7,
                "n": choice_count,
                "seed": 42,
                "frequency_penalty": -0.5,
                "presence_penalty": 0.75,
                "logprobs": True,
                "top_logprobs": top_logprobs,
            },
            _forwarded_base_record(engine),
        )
    )
    return vllm_engine, result


@pytest.mark.parametrize("choice_count", [1, 2, 4])
def test_hosted_buffered_sampling_params_and_choices_are_json_safe(choice_count: int) -> None:
    vllm_engine, result = _buffered_result(choice_count)
    sampling = vllm_engine.sampling_params
    assert (
        sampling.temperature,
        sampling.n,
        sampling.seed,
        sampling.frequency_penalty,
        sampling.presence_penalty,
        sampling.logprobs,
    ) == (0.7, choice_count, 42, -0.5, 0.75, 3)
    assert [choice["index"] for choice in result["choices"]] == list(range(choice_count))
    assert result["prompt_tokens"] == 2
    assert result["completion_tokens"] == choice_count
    assert result["cached_tokens"] == 1
    assert result["choices"][0]["logprobs"][0]["token"] == "a"
    assert [record["token"] for record in result["choices"][0]["logprobs"][0]["top_logprobs"]] == [
        "a",
        "alt-0",
    ]
    json.dumps(result, allow_nan=False)


class _CandidateLogprobEngine:
    """vllm double that answers `logprob_token_ids` like vllm 0.23: sampled token + every id."""

    def __init__(self) -> None:
        self.sampling_params: Any = None

    async def generate(self, _prompt: Any, sampling: Any, _request_id: str, **_kwargs: Any):
        self.sampling_params = sampling
        candidates = {7: _Logprob(-0.01, "The")}
        for offset, token_id in enumerate(sampling.logprob_token_ids):
            candidates[token_id] = _Logprob(-1.0 - offset, f"opt-{offset}")
        yield SimpleNamespace(
            outputs=[
                SimpleNamespace(
                    index=0,
                    text="The",
                    finish_reason="length",
                    token_ids=[7],
                    logprobs=[candidates],
                )
            ],
            prompt_token_ids=[1, 2],
            num_cached_tokens=0,
        )


@pytest.mark.parametrize("streaming", [False, True], ids=["buffered", "streaming"])
def test_hosted_logprob_token_ids_reach_vllm_and_return_every_candidate(streaming: bool) -> None:
    option_ids = list(range(200, 236))
    vllm_engine = _CandidateLogprobEngine()
    engine = _engine(vllm_engine)
    payload = {
        "model_id": "adapter",
        "messages": [{"role": "user", "content": "pick"}],
        "max_tokens": 1,
        "logprobs": True,
        "logprob_token_ids": option_ids,
    }
    record = _forwarded_base_record(engine)

    async def exercise() -> list[dict[str, Any]]:
        if streaming:
            events = [event async for event in engine._stream_generate(payload, record)]
            return next(event for event in events if event.get("logprobs"))["logprobs"]
        result = await engine._generate(payload, record)
        return result["choices"][0]["logprobs"]

    logprobs = asyncio.run(exercise())

    assert vllm_engine.sampling_params.logprobs is None
    assert vllm_engine.sampling_params.logprob_token_ids == option_ids
    tokens = [record["token"] for record in logprobs[0]["top_logprobs"]]
    assert tokens == ["The", *[f"opt-{offset}" for offset in range(36)]]


def test_hosted_tool_stream_keeps_interleaved_choice_parsers_isolated() -> None:
    engine = _engine(_InterleavedToolChoiceEngine())

    async def collect() -> list[dict[str, Any]]:
        return [
            event
            async for event in engine._stream_generate(
                {
                    "model_id": "adapter",
                    "messages": [{"role": "user", "content": "weather"}],
                    "n": 2,
                    "temperature": 0.5,
                    "tools": _tool_payload(),
                    "tool_choice": "auto",
                    "parallel_tool_calls": True,
                },
                _forwarded_base_record(engine),
            )
        ]

    events = asyncio.run(collect())
    tool_deltas = [event for event in events if event.get("tool_calls")]
    final = events[-1]

    assert [
        (event["index"], event["tool_calls"][0]["function"]["arguments"]) for event in tool_deltas
    ] == [
        (1, '{"city":"Tokyo"}'),
        (0, '{"city":"Paris"}'),
    ]
    assert [choice["tool_calls"][0]["function"]["arguments"] for choice in final["choices"]] == [
        '{"city":"Paris"}',
        '{"city":"Tokyo"}',
    ]
    assert all("<tool_call>" not in event.get("text", "") for event in events)


def test_hosted_buffered_top_logprobs_zero_keeps_selected_record_only() -> None:
    _, result = _buffered_result(1, top_logprobs=0)
    token = result["choices"][0]["logprobs"][0]
    assert token["token"] == "a"
    assert token["top_logprobs"] == []


def test_hosted_engine_streams_interleaved_indexes_and_aggregate_usage() -> None:
    vllm_engine = _InterleavedChoiceEngine()
    engine = _engine(vllm_engine)

    async def collect() -> list[dict[str, Any]]:
        return [
            event
            async for event in engine._stream_generate(
                {
                    "model_id": "adapter",
                    "prompt": "hi",
                    "temperature": 0.5,
                    "n": 2,
                    "logprobs": True,
                    "top_logprobs": 2,
                },
                _forwarded_base_record(engine),
            )
        ]

    events = asyncio.run(collect())
    deltas = [event for event in events if event["type"] == "delta"]
    terminals = [event for event in events if event["type"] == "choice_finished"]
    final = events[-1]
    assert [event["index"] for event in deltas] == [1, 0, 1, 0]
    assert [(event["index"], event["finish_reason"]) for event in terminals] == [
        (1, "length"),
        (0, "stop"),
    ]
    assert final["completion_tokens"] == 4
    assert final["prompt_tokens"] == 3
    assert final["choices"] == [
        {"index": 0, "text": "a0a1", "token_ids": [20, 23], "finish_reason": "stop"},
        {"index": 1, "text": "b1b2", "token_ids": [21, 22], "finish_reason": "length"},
    ]
    assert vllm_engine.sampling_params.n == 2
    assert vllm_engine.sampling_params.logprobs == 2
    json.dumps(events, allow_nan=False)


class _UsageSession:
    def __init__(self) -> None:
        self.finalized: list[dict[str, Any]] = []
        self.failed: list[tuple[dict[str, Any], str]] = []

    async def finalize(self, event: dict[str, Any]) -> None:
        self.finalized.append(event)

    async def fail(self, event: dict[str, Any], reason: str) -> None:
        self.failed.append((event, reason))

    async def capture(self, _event: dict[str, Any]) -> None:
        return None

    def relinquish(self) -> None:
        return None


def test_hosted_tool_history_accepts_valid_non_bmp_pair_and_serializes() -> None:
    messages = _historical_tool_messages('{"text":"\\ud83d\\ude00"}')

    request = OpenAIGenerateRequest.model_validate({"model_id": "adapter", "messages": messages})

    request.model_dump_json()


@pytest.mark.parametrize("field", ["call", "result"])
def test_hosted_tool_history_rejects_surrogate_call_ids_before_cache(field: str) -> None:
    messages = _historical_tool_messages("{}")
    if field == "call":
        messages[0]["tool_calls"][0]["id"] = "call_\ud800"
    else:
        messages[1]["tool_call_id"] = "call_\ud800"

    with pytest.raises(ValidationError, match="cannot contain an unpaired surrogate"):
        OpenAIGenerateRequest.model_validate({"model_id": "adapter", "messages": messages})


@pytest.mark.parametrize(
    "content",
    ["bad\ud800", [{"type": "text", "text": "bad\ud800"}]],
    ids=["string", "text-block"],
)
def test_hosted_tool_result_surrogates_are_rejected_before_cache(content) -> None:
    messages = _historical_tool_messages("{}")
    messages[1]["content"] = content

    with pytest.raises(ValidationError, match="tool result content cannot contain"):
        OpenAIGenerateRequest.model_validate({"model_id": "adapter", "messages": messages})


def test_hosted_tool_result_non_bmp_text_reaches_prompt_cache() -> None:
    messages = _historical_tool_messages("{}")
    messages[1]["content"] = [{"type": "text", "text": "sunny ☀"}]
    request = OpenAIGenerateRequest.model_validate({"model_id": "adapter", "messages": messages})
    engine = _engine(_BufferedChoiceEngine())
    engine._prompt_cache_size = 1

    assert engine._prompt_cache_key(request, thinking_default=False) is not None


def test_hosted_tool_history_accepts_non_bmp_call_ids_and_serializes() -> None:
    messages = _historical_tool_messages("{}", call_id="call_🌦")

    request = OpenAIGenerateRequest.model_validate({"model_id": "adapter", "messages": messages})

    assert request.messages == messages
    request.model_dump_json().encode("utf-8")
    engine = _engine(_BufferedChoiceEngine())
    engine._prompt_cache_size = 1
    assert engine._prompt_cache_key(request, thinking_default=False) is not None


def test_hosted_raw_json_rejects_numeric_enum_1_0() -> None:
    number = "1.0"
    raw = (
        '{"model_id":"adapter","messages":[{"role":"user","content":"weather"}],'
        '"tool_choice":"auto","parallel_tool_calls":true,"tools":[{"type":"function",'
        '"function":{"name":"weather","parameters":{"type":"object","properties":'
        '{"value":{"type":"number","enum":['
        + number
        + ']}},"required":["value"],"additionalProperties":false}}}]}'
    )

    with pytest.raises(ValidationError, match="numeric enum members must be JSON integers"):
        OpenAIGenerateRequest.model_validate_json(raw)


@pytest.mark.parametrize("stop", ["</tool_call>", " "])
def test_hosted_private_tool_envelope_rejects_active_stop_grammar_collision(stop) -> None:
    with pytest.raises(ValueError, match=r"grammar markers.*while tools are active"):
        OpenAIGenerateRequest.model_validate(
            {
                "model_id": "adapter",
                "messages": [{"role": "user", "content": "weather"}],
                "tools": _tool_payload(),
                "tool_choice": "auto",
                "parallel_tool_calls": True,
                "stop": stop,
            }
        )
    request = OpenAIGenerateRequest.model_validate(
        {
            "model_id": "adapter",
            "messages": [{"role": "user", "content": "weather"}],
            "tools": _tool_payload(),
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "stop": "</tool_call>",
        }
    )
    assert request.stop == "</tool_call>"


@pytest.mark.parametrize("streaming", [False, True], ids=["buffered", "streaming"])
def test_hosted_generation_rejects_active_stop_marker_collision_before_dispatch(
    streaming: bool,
) -> None:
    vllm_engine = _BufferedChoiceEngine()
    engine = _engine(vllm_engine)
    payload = {
        "model_id": "adapter",
        "messages": [{"role": "user", "content": "weather"}],
        "tools": _tool_payload(),
        "tool_choice": "auto",
        "parallel_tool_calls": True,
        "stop": "<parameter=city>",
    }

    record = _forwarded_base_record(engine)

    async def exercise() -> None:
        if streaming:
            async for _event in engine._stream_generate(payload, record):
                pass
        else:
            await engine._generate(payload, record)

    with pytest.raises(ValueError, match=r"grammar markers.*while tools are active"):
        asyncio.run(exercise())
    assert vllm_engine.sampling_params is None


def test_hosted_private_tool_envelope_requires_chat_messages_and_accepts_images() -> None:
    controls = {
        "model_id": "adapter",
        "tools": _tool_payload(),
        "tool_choice": "auto",
        "parallel_tool_calls": True,
    }
    with pytest.raises(ValueError, match="tools require chat messages"):
        OpenAIGenerateRequest.model_validate({**controls, "prompt": "weather"})
    image_request = OpenAIGenerateRequest.model_validate(
        {
            **controls,
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "image", "image": "data:image/png;base64,AA=="}],
                }
            ],
        }
    )
    assert image_request.tool_choice == "auto"


def test_raw_generate_schema_forbids_openai_sampling_fields() -> None:
    base = {"model_id": "adapter", "prompt": "hi"}
    for field, value in (
        ("n", 2),
        ("seed", 7),
        ("frequency_penalty", 0.5),
        ("presence_penalty", -0.5),
        ("logprobs", True),
        ("top_logprobs", 2),
    ):
        with pytest.raises(ValueError, match="extra_forbidden"):
            GenerateRequest.model_validate({**base, field: value})

    request = OpenAIGenerateRequest.model_validate(
        {
            **base,
            "temperature": 0.5,
            "n": 2,
            "seed": 7,
            "frequency_penalty": 0.5,
            "presence_penalty": -0.5,
            "logprobs": True,
            "top_logprobs": 2,
        }
    )
    assert (
        request.n,
        request.seed,
        request.frequency_penalty,
        request.presence_penalty,
        request.logprobs,
        request.top_logprobs,
    ) == (2, 7, 0.5, -0.5, True, 2)


def _record() -> AdapterRecord:
    return AdapterRecord(
        model_id="adapter",
        repo_id=QWEN,
        base_model=QWEN,
        serve_base_model=True,
        thinking=True,
        status="ready",
    )


def test_hosted_sse_emits_empty_content_with_logprobs() -> None:
    session = _UsageSession()
    record = _record()
    token_logprobs = [{"token": "a", "logprob": -0.1, "bytes": [97], "top_logprobs": []}]

    async def events():
        usage = {"prompt_tokens": 1, "completion_tokens": 1, "cached_tokens": 0}
        yield {"type": "ready", "thinking": False, **usage}
        yield {
            "type": "delta",
            "index": 0,
            "text": "",
            "logprobs": token_logprobs,
            **usage,
        }
        yield {"type": "choice_finished", "index": 0, "finish_reason": "stop", **usage}
        yield {"type": "final", **usage}

    async def collect() -> list[bytes]:
        return [
            chunk
            async for chunk in openai_chat_stream(
                AdapterRouter([record]),
                record=record,
                events=events(),
                model_id="adapter",
                completion_id="chatcmpl-test",
                created=123,
                include_usage=False,
                usage_session=session,  # type: ignore[arg-type]
                thinking=False,
            )
        ]

    payloads = [json.loads(chunk[6:-2]) for chunk in asyncio.run(collect())[:-1]]
    choice = next(
        payload["choices"][0] for payload in payloads if "logprobs" in payload["choices"][0]
    )
    assert choice["delta"] == {"content": ""}
    assert choice["logprobs"] == {"content": token_logprobs}


def test_hosted_sse_uses_hidden_usage_progress_without_serializing_it() -> None:
    session = _UsageSession()
    record = _record()

    async def events():
        yield {"type": "ready", "thinking": False, "prompt_tokens": 2, "completion_tokens": 0}
        yield {"type": "usage_progress", "prompt_tokens": 2, "completion_tokens": 2}
        yield {"type": "error", "message": "engine failed", "code": 502}

    async def collect() -> list[bytes]:
        return [
            chunk
            async for chunk in openai_chat_stream(
                AdapterRouter([record]),
                record=record,
                events=events(),
                model_id="adapter",
                completion_id="chatcmpl-test",
                created=123,
                include_usage=False,
                usage_session=session,  # type: ignore[arg-type]
                thinking=False,
            )
        ]

    chunks = asyncio.run(collect())
    assert session.failed[0][0]["completion_tokens"] == 2
    assert session.failed[0][1] == "engine_failed"
    assert all(b"usage_progress" not in chunk for chunk in chunks)


def test_hosted_sse_has_independent_reasoning_and_post_settlement_terminals() -> None:
    session = _UsageSession()
    record = _record()

    async def events():
        usage = {
            "prompt_tokens": 3,
            "completion_tokens": 3,
            "cached_tokens": 1,
        }
        yield {"type": "ready", "thinking": True, **usage}
        yield {"type": "delta", "index": 0, "text": "reason-0</think>answer-0", **usage}
        yield {"type": "delta", "index": 1, "text": "reason-1", **usage}
        yield {"type": "choice_finished", "index": 0, "finish_reason": "stop", **usage}
        yield {"type": "delta", "index": 1, "text": "</think>answer-1", **usage}
        yield {"type": "choice_finished", "index": 1, "finish_reason": "length", **usage}
        yield {"type": "final", **usage}

    async def collect() -> list[bytes]:
        return [
            chunk
            async for chunk in openai_chat_stream(
                AdapterRouter([record]),
                record=record,
                events=events(),
                model_id="adapter",
                completion_id="chatcmpl-test",
                created=123,
                include_usage=True,
                usage_session=session,  # type: ignore[arg-type]
                thinking=True,
                choice_count=2,
            )
        ]

    chunks = asyncio.run(collect())
    payloads = [json.loads(chunk[6:-2]) for chunk in chunks[:-1]]
    terminals = [
        choice
        for payload in payloads
        for choice in payload.get("choices", [])
        if choice.get("finish_reason") is not None
    ]
    assert session.finalized
    assert session.failed == []
    assert [(choice["index"], choice["finish_reason"]) for choice in terminals] == [
        (0, "stop"),
        (1, "length"),
    ]
    reasoning = "".join(
        choice.get("delta", {}).get("reasoning_content", "")
        for payload in payloads
        for choice in payload.get("choices", [])
        if choice["index"] == 1
    )
    assert reasoning == "reason-1"
    finish_payloads = [
        payload
        for payload in payloads
        if any(choice.get("finish_reason") is not None for choice in payload.get("choices", []))
    ]
    assert [payload["choices"][0]["index"] for payload in finish_payloads] == [0, 1]
    assert all("usage" not in payload for payload in finish_payloads)
    usage_payload = next(payload for payload in payloads if "usage" in payload)
    assert usage_payload["choices"] == []
    assert usage_payload["usage"]["completion_tokens"] == 3
    assert payloads[-3:] == [*finish_payloads, usage_payload]
    assert chunks[-1] == b"data: [DONE]\n\n"


def test_disconnected_terminal_does_not_block_on_a_full_output_queue() -> None:
    """A disconnect must not wedge the producer once one terminal became many.

    The terminal frames are emitted with ``ignore_disconnect``, which drains the queue once and
    then pushes unconditionally while no consumer is reading. With one terminal chunk that fit the
    fixed queue; a per-choice terminal plus the usage frame plus ``[DONE]`` does not, so the queue
    has to admit every frame this stream can produce after its reader is gone.
    """
    session = _UsageSession()
    record = _record()
    choice_count = 8
    usage = {"prompt_tokens": 1, "completion_tokens": choice_count, "cached_tokens": 0}

    async def events():
        yield {"type": "ready", "thinking": False, **usage}
        for index in range(choice_count):
            yield {"type": "delta", "index": index, "text": f"answer-{index}", **usage}
        for index in range(choice_count):
            yield {"type": "choice_finished", "index": index, "finish_reason": "stop", **usage}
        yield {"type": "final", **usage}

    async def collect() -> None:
        stream = openai_chat_stream(
            AdapterRouter([record]),
            record=record,
            events=events(),
            model_id="adapter",
            completion_id="chatcmpl-test",
            created=123,
            include_usage=True,
            usage_session=session,  # type: ignore[arg-type]
            thinking=False,
            choice_count=choice_count,
        )
        # take one frame, then abandon the stream: aclose sets the disconnect and waits for the
        # producer to shut down. a producer parked on a full queue never returns from that wait.
        await stream.__anext__()
        await asyncio.wait_for(stream.aclose(), timeout=5)

    asyncio.run(collect())
    assert session.failed == []


def test_hosted_sse_treats_final_as_terminal_and_closes_a_stalled_source() -> None:
    session = _UsageSession()
    record = _record()

    class FinalThenStall:
        def __init__(self) -> None:
            self.index = 0
            self.closed = False
            self.stall = asyncio.Event()
            self.events = [
                {
                    "type": "ready",
                    "thinking": False,
                    "prompt_tokens": 2,
                    "completion_tokens": 0,
                },
                {
                    "type": "choice_finished",
                    "index": 0,
                    "finish_reason": "stop",
                    "prompt_tokens": 2,
                    "completion_tokens": 1,
                },
                {"type": "final", "prompt_tokens": 2, "completion_tokens": 1},
            ]

        def __aiter__(self):
            return self

        async def __anext__(self):
            if self.index < len(self.events):
                event = self.events[self.index]
                self.index += 1
                return event
            await self.stall.wait()
            raise StopAsyncIteration

        async def aclose(self) -> None:
            self.closed = True
            self.stall.set()

    async def collect():
        source = FinalThenStall()

        async def consume() -> list[bytes]:
            return [
                chunk
                async for chunk in openai_chat_stream(
                    AdapterRouter([record]),
                    record=record,
                    events=source,
                    model_id="adapter",
                    completion_id="chatcmpl-test",
                    created=123,
                    include_usage=True,
                    usage_session=session,  # type: ignore[arg-type]
                    thinking=False,
                )
            ]

        chunks = await asyncio.wait_for(consume(), timeout=1.0)
        return source, chunks

    source, chunks = asyncio.run(collect())

    assert source.closed
    assert session.finalized == [{"type": "final", "prompt_tokens": 2, "completion_tokens": 1}]
    assert session.failed == []
    assert chunks[-1] == b"data: [DONE]\n\n"
    terminal = json.loads(chunks[-3][6:-2])
    assert terminal["choices"] == [{"index": 0, "delta": {}, "finish_reason": "stop"}]
    assert "usage" not in terminal
    usage = json.loads(chunks[-2][6:-2])
    assert usage["choices"] == []
    assert usage["usage"]["completion_tokens"] == 1


class _RecordingToolEngine:
    """records the request, then answers with a call: whole when buffered, split when streamed."""

    def __init__(self) -> None:
        self.sampling_params: Any = None
        self.kwargs: dict[str, Any] = {}

    async def generate(self, prompt: Any, sampling: Any, request_id: str, **kwargs: Any):
        from vllm.sampling_params import RequestOutputKind

        self.sampling_params = sampling
        self.kwargs = kwargs
        if sampling.output_kind == RequestOutputKind.FINAL_ONLY:
            async for output in _ToolChoiceEngine().generate(prompt, sampling, request_id):
                yield output
            return
        async for output in _StreamingToolChoiceEngine().generate(prompt, sampling, request_id):
            yield output


def _forced_tool_payload() -> list[dict[str, Any]]:
    return [
        *_tool_payload(),
        {
            "type": "function",
            "function": {
                "name": "search-web",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                    "additionalProperties": False,
                },
            },
        },
    ]


async def _hosted_tool_result(
    engine: _LoraEngineImpl, payload: dict[str, Any], streaming: bool
) -> dict[str, Any]:
    record = _forwarded_base_record(engine)
    if not streaming:
        result = await engine._generate(payload, record)
        return result["choices"][0]
    events = [event async for event in engine._stream_generate(payload, record)]
    return events[-1]["choices"][0]


@pytest.mark.parametrize("streaming", [False, True], ids=["buffered", "streaming"])
@pytest.mark.parametrize(
    ("tool_choice", "alternatives"),
    [
        ("required", "weather|search-web"),
        ({"type": "function", "function": {"name": "weather"}}, "weather"),
    ],
    ids=["required", "named"],
)
@pytest.mark.parametrize("thinking", [False, True], ids=["plain", "thinking"])
def test_hosted_forced_tool_choice_constrains_the_answer_opening(
    streaming: bool, tool_choice: Any, alternatives: str, thinking: bool
) -> None:
    vllm_engine = _RecordingToolEngine()
    engine = _engine(vllm_engine, thinking=thinking)
    engine.tokenizer.convert_tokens_to_ids = {"<think>": 151667, "</think>": 151668}.get
    payload = {
        "model_id": "adapter",
        "messages": [{"role": "user", "content": "weather in paris?"}],
        "tools": _forced_tool_payload(),
        "tool_choice": tool_choice,
        "parallel_tool_calls": True,
    }

    choice = asyncio.run(_hosted_tool_result(engine, payload, streaming))

    structured = vllm_engine.sampling_params.structured_outputs
    # the engine attaches the forcing spec: required fixes the opening and leaves the rest free,
    # a named choice spells out whole calls to that function (tested in test_serving_tool_choice).
    if "|" in alternatives:
        assert structured.regex == rf"\s*<tool_call>\n<function=({alternatives})>\n[\s\S]*"
    else:
        assert f"<function={alternatives}>" in structured.regex
        assert not structured.regex.endswith(r"[\s\S]*")
    # with thinking on, the grammar waits for vllm's reasoning parser to see `</think>`.
    assert vllm_engine.kwargs["reasoning_ended"] is (not thinking)
    assert choice["finish_reason"] == "tool_calls"
    assert choice["tool_calls"][0]["function"] == {
        "name": "weather",
        "arguments": '{"city":"Paris"}',
    }


def test_hosted_named_tool_choice_parses_against_the_chosen_declaration_only() -> None:
    from flash.serving.src.engine.generation import _active_tools, _payload

    def parse_names(tool_choice: Any) -> list[str]:
        payload, _ = _payload(
            {
                "model_id": "adapter",
                "messages": [{"role": "user", "content": "weather in paris?"}],
                "tools": _forced_tool_payload(),
                "tool_choice": tool_choice,
                "parallel_tool_calls": True,
            }
        )
        return [tool.name for tool in _active_tools(payload)]

    assert parse_names("required") == ["weather", "search-web"]
    assert parse_names({"type": "function", "function": {"name": "search-web"}}) == ["search-web"]


@pytest.mark.parametrize("streaming", [False, True], ids=["buffered", "streaming"])
def test_hosted_forced_tool_choice_rejects_persisted_structured_default(streaming: bool) -> None:
    vllm_engine = _RecordingToolEngine()
    engine = _engine(vllm_engine, structured_outputs={"choice": ["sunny", "rainy"]})
    payload = {
        "model_id": "adapter",
        "messages": [{"role": "user", "content": "weather"}],
        "tools": _tool_payload(),
        "tool_choice": "required",
        "parallel_tool_calls": True,
    }
    with pytest.raises(ValueError, match=r"tools cannot be combined.*structured outputs"):
        asyncio.run(_hosted_tool_result(engine, payload, streaming))
    assert vllm_engine.sampling_params is None


def test_hosted_forced_tool_choice_with_thinking_requires_a_reasoning_parser() -> None:
    vllm_engine = _RecordingToolEngine()
    engine = _engine(vllm_engine, thinking=True)
    engine.reasoning_parser = None
    payload = {
        "model_id": "adapter",
        "messages": [{"role": "user", "content": "weather"}],
        "tools": _tool_payload(),
        "tool_choice": "required",
        "parallel_tool_calls": True,
    }
    with pytest.raises(ValueError, match="tool_choice with thinking enabled require"):
        asyncio.run(_hosted_tool_result(engine, payload, False))
    assert vllm_engine.sampling_params is None


def test_hosted_auto_tool_choice_adds_no_constraint() -> None:
    vllm_engine = _RecordingToolEngine()
    engine = _engine(vllm_engine)
    payload = {
        "model_id": "adapter",
        "messages": [{"role": "user", "content": "weather"}],
        "tools": _tool_payload(),
        "tool_choice": "auto",
        "parallel_tool_calls": True,
    }
    choice = asyncio.run(_hosted_tool_result(engine, payload, False))
    assert vllm_engine.sampling_params.structured_outputs is None
    assert choice["finish_reason"] == "tool_calls"


def test_hosted_envelope_canonicalizes_and_checks_named_tool_choice() -> None:
    controls = {
        "model_id": "adapter",
        "messages": [{"role": "user", "content": "weather"}],
        "tools": _forced_tool_payload(),
        "parallel_tool_calls": True,
    }
    named = {"type": "function", "function": {"name": "search-web"}}
    request = OpenAIGenerateRequest.model_validate({**controls, "tool_choice": named})
    assert request.tool_choice == named
    required = OpenAIGenerateRequest.model_validate({**controls, "tool_choice": "required"})
    assert required.tool_choice == "required"
    with pytest.raises(ValidationError, match="'missing', which is not a declared tool"):
        OpenAIGenerateRequest.model_validate(
            {**controls, "tool_choice": {"type": "function", "function": {"name": "missing"}}}
        )
