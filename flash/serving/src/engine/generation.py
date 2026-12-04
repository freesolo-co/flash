"""choice-aware buffered and streaming generation for the hosted engine."""

from __future__ import annotations

import inspect
import math
import sys
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any, NotRequired, TypedDict

from flash.content.stop_tokens import chat_stop_token_ids
from flash.serve.request.tool_calls import (
    normalize_tools,
    tools_active,
    validate_tool_request_contract,
)
from flash.serve.request.tool_choice import (
    forced_tool_names,
    parse_tools,
    require_tool_call,
    tool_choice_structured_outputs,
)
from flash.serve.runtime.sampling import (
    complete_indexed_outputs,
    indexed_outputs,
    normalize_token_logprobs,
    response_logprob_width,
    vllm_logprob_kwargs,
)
from flash.serve.runtime.tool_calls import (
    ParsedToolCall,
    ToolCallStreamParser,
    parse_qwen3_coder_output,
)
from flash.serving.src.engine.reasoning_usage import ReasoningTokenCounter
from flash.serving.src.engine.support import (
    _cached_tokens_reported,
    _num_cached_tokens,
    _num_prompt_tokens,
)
from flash.serving.src.io.openai_request import OpenAIGenerateRequest
from flash.serving.src.io.schemas import GenerateRequest


class _ChoiceState(TypedDict):
    text: str
    token_ids: list[int]
    finish_reason: str | None
    tool_calls: NotRequired[list[dict[str, Any]]]


_OPENAI_FIELDS = frozenset(
    {
        "n",
        "seed",
        "frequency_penalty",
        "presence_penalty",
        "logprobs",
        "top_logprobs",
        "logprob_token_ids",
        "tools",
        "tool_choice",
        "parallel_tool_calls",
    }
)


def _payload(payload_dict: dict[str, Any]) -> tuple[OpenAIGenerateRequest, bool]:
    from flash.serving.src.io.cache_namespace import split_cache_namespace

    data, namespace = split_cache_namespace(payload_dict)
    is_openai = bool(_OPENAI_FIELDS & data.keys())
    if not is_openai:
        data = GenerateRequest.model_validate(data).model_dump()
    payload = OpenAIGenerateRequest.model_validate(data)
    payload._cache_namespace = namespace
    return payload, is_openai


def _sampling_params(
    payload: OpenAIGenerateRequest, structured: Any, output_kind: Any, *, owner: Any
) -> Any:
    from vllm import SamplingParams

    return SamplingParams(
        temperature=payload.temperature,
        max_tokens=payload.max_tokens,
        top_p=payload.top_p,
        n=payload.n,
        seed=payload.seed,
        frequency_penalty=payload.frequency_penalty,
        presence_penalty=payload.presence_penalty,
        **vllm_logprob_kwargs(
            logprobs=payload.logprobs,
            top_logprobs=payload.top_logprobs,
            logprob_token_ids=payload.logprob_token_id_tuple,
        ),
        output_kind=output_kind,
        structured_outputs=structured,
        stop=payload.stop,
        stop_token_ids=chat_stop_token_ids(
            owner.base_model,
            getattr(owner, "tokenizer", None),
            is_chat=payload.messages is not None,
            constrained=structured is not None,
        ),
    )


def _choice(
    index: int,
    output: Any,
    *,
    top_logprobs: int,
    tools: Any = None,
    forced: bool = False,
    parallel: bool = True,
) -> dict[str, Any]:
    token_ids = [int(value) for value in (getattr(output, "token_ids", None) or [])]
    finish_reason = getattr(output, "finish_reason", None)
    if not isinstance(finish_reason, str) or not finish_reason:
        raise RuntimeError("vLLM generation ended without a finish reason")
    text = str(getattr(output, "text", "") or "")
    tool_calls: tuple[ParsedToolCall, ...] = ()
    if tools is not None:
        parsed = parse_qwen3_coder_output(text, tools, parallel=parallel)
        if parsed.tools_called:
            text = parsed.content or ""
            tool_calls = parsed.calls
            finish_reason = "tool_calls"
    require_tool_call(forced, finish_reason)
    return {
        "index": index,
        "text": text,
        "finish_reason": finish_reason,
        "token_ids": token_ids,
        "logprobs": normalize_token_logprobs(
            token_ids,
            getattr(output, "logprobs", None),
            top_logprobs=top_logprobs,
        ),
        "tool_calls": [call.wire() for call in tool_calls],
    }


def _validate_tool_request(owner: Any, payload: OpenAIGenerateRequest, thinking: bool) -> None:
    validate_tool_request_contract(
        tools=payload.tools,
        tool_choice=payload.tool_choice,
        thinking=thinking,
        tool_parser=getattr(owner, "tool_parser", None),
        error_type=ValueError,
    )


def _active_tools(payload: OpenAIGenerateRequest) -> Any:
    if not tools_active(payload.tools, payload.tool_choice):
        return None
    assert payload.tools is not None
    # a named choice parses against its own declaration only, so no other tool's call is returned.
    return parse_tools(normalize_tools(payload.tools), payload.tool_choice)


def _structured_state(
    owner: Any, payload: OpenAIGenerateRequest, record: Any, thinking: bool
) -> tuple[Any, bool | None, dict[str, Any] | None]:
    """resolve the caller or adapter grammar, else the grammar a forced tool_choice needs."""

    state = owner._structured_outputs_state(payload, record, thinking)
    if state[0] is not None:
        if tools_active(payload.tools, payload.tool_choice):
            raise ValueError("tools cannot be combined with logprobs or structured outputs")
        return state
    spec = tool_choice_structured_outputs(
        payload.tools, payload.tool_choice, parallel=payload.parallel_tool_calls
    )
    if spec is None:
        return state
    # the same grammar path as a caller spec, so with thinking on vllm's reasoning parser starts
    # enforcing it only after `</think>`.
    return owner._structured_outputs_state(payload, record, thinking, spec=spec)


def _optional_nonnegative_float(value: Any) -> float | None:
    try:
        normalized = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return normalized if math.isfinite(normalized) and normalized >= 0 else None


def _queue_wait_seconds(request_output: Any) -> float | None:
    """return vLLM's measured queue interval when the output exposes one."""

    try:
        metrics = getattr(request_output, "metrics", None)
        if metrics is None:
            return None
        direct = _optional_nonnegative_float(getattr(metrics, "time_in_queue", None))
        if direct is not None:
            return direct
        arrival = _optional_nonnegative_float(getattr(metrics, "arrival_time", None))
        scheduled = _optional_nonnegative_float(getattr(metrics, "first_scheduled_time", None))
        if arrival is None or scheduled is None or scheduled < arrival:
            return None
        return scheduled - arrival
    except Exception:
        # telemetry is observational; an engine-version-specific metric must never break inference.
        return None


def _usage_fields(
    request_output: Any,
    completion_token_ids: list[int],
    *,
    start: float,
    time_to_first_token_seconds: float | None,
    queue_wait_seconds: float | None,
    capacity: dict[str, Any],
    request_id: str,
    engine_replica_id: str,
    checkpoint: str,
    thinking: bool,
    reasoning_counter: ReasoningTokenCounter,
    include_token_ids: bool = True,
) -> dict[str, Any]:
    # Only boundaries carry full histories. Progress receipts settle from native
    # counters; copying growing histories per token makes transport quadratic.
    fields = {
        "prompt_tokens": _num_prompt_tokens(request_output),
        "completion_tokens": len(completion_token_ids),
        "cached_tokens": _num_cached_tokens(request_output),
        "cached_tokens_reported": _cached_tokens_reported(request_output),
        "inference_time_seconds": time.monotonic() - start,
        **(
            {"time_to_first_token_seconds": time_to_first_token_seconds}
            if time_to_first_token_seconds is not None
            else {}
        ),
        **({"queue_wait_seconds": queue_wait_seconds} if queue_wait_seconds is not None else {}),
        **capacity,
        "request_id": request_id,
        "engine_replica_id": engine_replica_id,
        "checkpoint": checkpoint,
        "thinking": thinking,
    }
    if include_token_ids:
        fields["prompt_token_ids"] = [
            int(value) for value in (getattr(request_output, "prompt_token_ids", []) or [])
        ]
        fields["completion_token_ids"] = list(completion_token_ids)
    fields["reasoning_tokens"] = reasoning_counter.total
    return fields


async def generate(
    owner: Any,
    payload_dict: dict[str, Any],
    record_dict: dict[str, Any] | None = None,
    expected_checkpoint: str | None = None,
    generation_id: str | None = None,
    capacity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from vllm.sampling_params import RequestOutputKind

    payload, is_openai = _payload(payload_dict)
    lora_request, record = await owner._lora_request(payload.model_id, record_dict)
    attestation = owner._lora_request_attestation(record, lora_request)
    active_checkpoint = owner._enforce_expected_checkpoint(record, expected_checkpoint)
    thinking = owner._thinking_default(record, payload)
    if thinking and payload.logprobs:
        raise ValueError("logprobs are not supported for thinking-enabled generation")
    _validate_tool_request(owner, payload, thinking)
    structured, reasoning_ended, parser_kwargs = _structured_state(owner, payload, record, thinking)
    reasoning_counter = ReasoningTokenCounter(
        owner._reasoning_usage_token_ids if thinking else None
    )
    sampling = _sampling_params(payload, structured, RequestOutputKind.FINAL_ONLY, owner=owner)
    request_id = generation_id or payload.generation_id or f"fsgen-{uuid.uuid4().hex}"
    start = time.monotonic()
    final_output = None
    prompt_input = await owner._prepare_prompt_input(payload, thinking)
    if payload._cache_namespace is not None:
        prompt_input["cache_salt"] = payload._cache_namespace
    try:
        async for output in owner.engine.generate(
            prompt_input,
            sampling,
            request_id,
            lora_request=lora_request,
            reasoning_ended=reasoning_ended,
            reasoning_parser_kwargs=parser_kwargs,
        ):
            final_output = output
    except Exception:
        owner._self_heal_if_dead("generate")
        raise
    finally:
        owner._close_prompt_images(prompt_input)
    if final_output is None:
        raise RuntimeError("vLLM returned no output")
    active_tools = _active_tools(payload)
    choices = [
        _choice(
            index,
            output,
            top_logprobs=response_logprob_width(
                payload.top_logprobs, payload.logprob_token_id_tuple
            ),
            tools=active_tools,
            forced=bool(forced_tool_names(payload.tools, payload.tool_choice)),
            parallel=payload.parallel_tool_calls is not False,
        )
        for index, output in sorted(complete_indexed_outputs(final_output, n=payload.n).items())
    ]
    completion_ids = [token for choice in choices for token in choice["token_ids"]]
    for choice in choices:
        reasoning_counter.consume(choice["index"], choice["token_ids"])
    first = choices[0]
    return {
        "ok": True,
        "model_id": payload.model_id,
        **({"lora_request_adapter": attestation} if attestation is not None else {}),
        "text": first["text"],
        "finish_reason": first["finish_reason"],
        "token_ids": first["token_ids"],
        **({"choices": choices} if is_openai else {}),
        **_usage_fields(
            final_output,
            completion_ids,
            # metering needs only the counts (usage_facts); the public completion ids are
            # already in token_ids/choices, and internal id lists never reach a client.
            include_token_ids=False,
            start=start,
            # under FINAL_ONLY the engine yields once, at completion, so there is no first-token
            # boundary to observe here. reporting the completion interval as a time-to-first-token
            # would be a second misleading duration next to inference_time_seconds. only the
            # streaming path, which genuinely runs DELTA, reports this field.
            time_to_first_token_seconds=None,
            queue_wait_seconds=_queue_wait_seconds(final_output),
            capacity=dict(capacity or {}),
            request_id=request_id,
            engine_replica_id=owner._replica_identifier(),
            checkpoint=active_checkpoint,
            thinking=thinking,
            reasoning_counter=reasoning_counter,
        ),
    }


def _record_stream_usage(
    current: Any,
    payload: OpenAIGenerateRequest,
    choice_state: dict[int, _ChoiceState],
    completion_ids: list[int],
    reasoning_counter: ReasoningTokenCounter,
) -> None:
    # Record the whole native batch before any event, including ready. Rendering
    # its choices must never regress counters or count this batch a second time.
    for index, output in sorted(indexed_outputs(current, n=payload.n).items()):
        if choice_state[index]["finish_reason"] is not None:
            raise RuntimeError("vLLM emitted data after a choice terminal")
        token_ids = [int(value) for value in (getattr(output, "token_ids", None) or [])]
        choice_state[index]["token_ids"].extend(token_ids)
        completion_ids.extend(token_ids)
        reasoning_counter.consume(index, token_ids)


def _consume_stream_output(
    current: Any,
    payload: OpenAIGenerateRequest,
    choice_state: dict[int, _ChoiceState],
    completion_ids: list[int],
    tool_parsers: dict[int, ToolCallStreamParser],
    usage_kwargs: dict[str, Any],
) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for index, output in sorted(indexed_outputs(current, n=payload.n).items()):
        state = choice_state[index]
        if state["finish_reason"] is not None:
            raise RuntimeError("vLLM emitted data after a choice terminal")
        token_ids = [int(value) for value in (getattr(output, "token_ids", None) or [])]
        logprobs = normalize_token_logprobs(
            token_ids,
            getattr(output, "logprobs", None),
            top_logprobs=response_logprob_width(
                payload.top_logprobs, payload.logprob_token_id_tuple
            ),
        )
        text = str(getattr(output, "text", "") or "")
        visible = tool_parsers[index].feed(text) if index in tool_parsers else text
        state["text"] += visible
        if visible or logprobs is not None:
            events.append(
                {
                    "type": "delta",
                    "index": index,
                    "text": visible,
                    "logprobs": logprobs,
                    "token_ids": token_ids,
                    **_usage_fields(
                        current, completion_ids, include_token_ids=False, **usage_kwargs
                    ),
                }
            )
        elif token_ids:
            events.append(
                {
                    "type": "usage_progress",
                    "index": index,
                    "token_ids": token_ids,
                    **_usage_fields(
                        current, completion_ids, include_token_ids=False, **usage_kwargs
                    ),
                }
            )
        finish_reason = getattr(output, "finish_reason", None)
        if finish_reason is not None:
            events.extend(
                _finish_stream_choice(
                    current,
                    index,
                    finish_reason,
                    state,
                    completion_ids,
                    tool_parsers,
                    usage_kwargs,
                )
            )
            forced = bool(forced_tool_names(payload.tools, payload.tool_choice))
            require_tool_call(forced, state["finish_reason"])
    return events


def _finish_stream_choice(
    current: Any,
    index: int,
    finish_reason: Any,
    state: _ChoiceState,
    completion_ids: list[int],
    tool_parsers: dict[int, ToolCallStreamParser],
    usage_kwargs: dict[str, Any],
) -> list[dict[str, Any]]:
    if not isinstance(finish_reason, str) or not finish_reason:
        raise RuntimeError("vLLM returned an invalid finish reason")
    events: list[dict[str, Any]] = []
    tool_calls: list[dict[str, Any]] = []
    if index in tool_parsers:
        parsed = tool_parsers[index].finish()
        if parsed.tools_called:
            tool_calls = [call.wire() for call in parsed.calls]
            finish_reason = "tool_calls"
            events.append(
                {
                    "type": "delta",
                    "index": index,
                    "text": "",
                    "tool_calls": tool_calls,
                    **_usage_fields(
                        current, completion_ids, include_token_ids=False, **usage_kwargs
                    ),
                }
            )
        elif parsed.content:
            state["text"] += parsed.content
            events.append(
                {
                    "type": "delta",
                    "index": index,
                    "text": parsed.content,
                    **_usage_fields(
                        current, completion_ids, include_token_ids=False, **usage_kwargs
                    ),
                }
            )
    state["finish_reason"] = finish_reason
    if tool_calls:
        state["tool_calls"] = tool_calls
    events.append(
        {
            "type": "choice_finished",
            "index": index,
            "finish_reason": finish_reason,
            **_usage_fields(current, completion_ids, include_token_ids=False, **usage_kwargs),
        }
    )
    return events


async def stream_generate(
    owner: Any,
    payload_dict: dict[str, Any],
    record_dict: dict[str, Any] | None = None,
    expected_checkpoint: str | None = None,
    generation_id: str | None = None,
    capacity: dict[str, Any] | None = None,
    *,
    pre_generate_check: Callable[[], Awaitable[None]] | None = None,
) -> AsyncIterator[dict[str, Any]]:
    from vllm.sampling_params import RequestOutputKind

    payload, _ = _payload(payload_dict)
    lora_request, record = await owner._lora_request(payload.model_id, record_dict)
    attestation = owner._lora_request_attestation(record, lora_request)
    active_checkpoint = owner._enforce_expected_checkpoint(record, expected_checkpoint)
    thinking = owner._thinking_default(record, payload)
    if thinking and payload.logprobs:
        raise ValueError("logprobs are not supported for thinking-enabled generation")
    _validate_tool_request(owner, payload, thinking)
    structured, reasoning_ended, parser_kwargs = _structured_state(owner, payload, record, thinking)
    reasoning_counter = ReasoningTokenCounter(
        owner._reasoning_usage_token_ids if thinking else None
    )
    sampling = _sampling_params(payload, structured, RequestOutputKind.DELTA, owner=owner)
    request_id = generation_id or payload.generation_id or f"fsgen-{uuid.uuid4().hex}"
    start = time.monotonic()
    prompt_input = await owner._prepare_prompt_input(payload, thinking)
    if payload._cache_namespace is not None:
        prompt_input["cache_salt"] = payload._cache_namespace
    # the new interval starts at engine submission, excluding prompt and image preparation.
    first_output_started = time.perf_counter()
    output_stream = None
    completion_ids: list[int] = []
    choice_state: dict[int, _ChoiceState] = {
        index: {"text": "", "token_ids": [], "finish_reason": None} for index in range(payload.n)
    }
    active_tools = _active_tools(payload)
    tool_parsers = (
        {
            index: ToolCallStreamParser(
                active_tools, parallel=payload.parallel_tool_calls is not False
            )
            for index in range(payload.n)
        }
        if active_tools is not None
        else {}
    )
    usage_kwargs = {
        "start": start,
        "time_to_first_token_seconds": None,
        "queue_wait_seconds": None,
        "capacity": dict(capacity or {}),
        "request_id": request_id,
        "engine_replica_id": owner._replica_identifier(),
        "checkpoint": active_checkpoint,
        "thinking": thinking,
        "reasoning_counter": reasoning_counter,
    }
    try:
        try:
            # Hydration and image preparation may outlive the caller. Recheck the
            # invocation lease immediately before admitting GPU work.
            if pre_generate_check is not None:
                await pre_generate_check()
            output_stream = owner.engine.generate(
                prompt_input,
                sampling,
                request_id,
                lora_request=lora_request,
                reasoning_ended=reasoning_ended,
                reasoning_parser_kwargs=parser_kwargs,
            )
            first_output = await anext(output_stream)
            time_to_first_token_seconds = max(0.0, time.perf_counter() - first_output_started)
        except StopAsyncIteration as exc:
            raise RuntimeError("vLLM returned no output") from exc
        except Exception:
            owner._self_heal_if_dead("stream_generate")
            raise
        usage_kwargs["time_to_first_token_seconds"] = time_to_first_token_seconds
        usage_kwargs["queue_wait_seconds"] = _queue_wait_seconds(first_output)
        _record_stream_usage(first_output, payload, choice_state, completion_ids, reasoning_counter)
        yield {
            "type": "ready",
            "thinking": thinking,
            **({"lora_request_adapter": attestation} if attestation is not None else {}),
            **_usage_fields(first_output, completion_ids, **usage_kwargs),
        }
        current = first_output
        last_output = first_output
        try:
            while True:
                last_output = current
                for event in _consume_stream_output(
                    current, payload, choice_state, completion_ids, tool_parsers, usage_kwargs
                ):
                    yield event
                try:
                    current = await anext(output_stream)
                except StopAsyncIteration:
                    break
                _record_stream_usage(
                    current, payload, choice_state, completion_ids, reasoning_counter
                )
        except Exception:
            owner._self_heal_if_dead("stream_generate")
            raise
        if any(state["finish_reason"] is None for state in choice_state.values()):
            raise RuntimeError("vLLM ended with unterminated output choices")
        yield {
            "type": "final",
            "ok": True,
            "model_id": payload.model_id,
            "choices": [{"index": index, **state} for index, state in sorted(choice_state.items())],
            **_usage_fields(last_output, completion_ids, **usage_kwargs),
        }
    finally:
        try:
            if output_stream is not None:
                close = getattr(output_stream, "aclose", None)
                if close is not None:
                    active_exception = sys.exc_info()[0] is not None
                    try:
                        result = close()
                        if inspect.isawaitable(result):
                            await result
                    except Exception:
                        if not active_exception:
                            raise
        finally:
            owner._close_prompt_images(prompt_input)
