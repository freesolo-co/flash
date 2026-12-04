"""names and assistant/tool history validation for chat tool calls."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from flash.serve.request.exact_json import (
    _contains_unpaired_surrogate,
    _decode_json_object,
    _template_json_object,
    _validate_tool_argument_complexity,
)

_NAME_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")


def validate_tool_history(
    messages: Sequence[Mapping[str, Any]], *, error_type: type[Exception] = ValueError
) -> None:
    pending: dict[str, str] = {}
    resolved: set[str] = set()
    all_ids: set[str] = set()
    for message_index, message in enumerate(messages):
        role = message.get("role")
        if "tool_calls" in message and role != "assistant":
            raise error_type(f"message {message_index} tool_calls require the assistant role")
        if "tool_call_id" in message and role != "tool":
            raise error_type(f"message {message_index} tool_call_id requires the tool role")
        if role == "assistant" and "tool_calls" in message:
            if pending:
                raise error_type(
                    f"message {message_index} starts a new turn before all tool calls were resolved"
                )
            calls = validate_tool_calls(
                message.get("tool_calls"),
                message_index=message_index,
                all_ids=all_ids,
                error_type=error_type,
            )
            pending = dict(calls)
            resolved.clear()
            continue
        if role == "tool":
            if not pending:
                raise error_type(
                    f"message {message_index} tool result has no preceding tool call turn"
                )
            _validate_tool_result(message, message_index, pending, resolved, error_type)
            if resolved == set(pending):
                pending = {}
                resolved.clear()
            continue
        if pending:
            raise error_type(
                f"message {message_index} begins before all preceding tool calls were resolved"
            )
    if pending:
        raise error_type("messages end before all tool calls were resolved")


def validate_tool_calls(
    value: object,
    *,
    message_index: int,
    all_ids: set[str] | None = None,
    error_type: type[Exception] = ValueError,
) -> list[tuple[str, str]]:
    """Validate one call turn; optionally track IDs across a complete serving history."""
    if all_ids is None:
        all_ids = set()
    if type(value) is not list or not value:
        raise error_type(f"message {message_index} tool_calls must be a nonempty list")
    calls: list[tuple[str, str]] = []
    for call_index, raw in enumerate(value):
        path = f"message {message_index} tool call {call_index}"
        if type(raw) is not dict or set(raw) != {"id", "type", "function"}:
            raise error_type(f"{path} must contain exactly id, type, and function")
        call_id = raw["id"]
        if type(call_id) is not str or not call_id or call_id != call_id.strip():
            raise error_type(f"{path} id must be a nonempty unpadded string")
        if _contains_unpaired_surrogate(call_id):
            raise error_type(f"{path} id cannot contain an unpaired surrogate")
        if call_id in all_ids:
            raise error_type(f"{path} id is duplicated")
        all_ids.add(call_id)
        if raw["type"] != "function":
            raise error_type(f"{path} type must be function")
        function = raw["function"]
        if type(function) is not dict or set(function) != {"name", "arguments"}:
            raise error_type(f"{path} function must contain exactly name and arguments")
        name = _identifier_name(function["name"], f"{path} function name", error_type)
        arguments = function["arguments"]
        if type(arguments) is not str:
            raise error_type(f"{path} function arguments must be a JSON string")
        try:
            decoded = _decode_json_object(arguments)
        except RecursionError as exc:
            raise error_type(f"{path} exceeds the supported tool argument complexity") from exc
        except ValueError as exc:
            if str(exc).startswith(("numeric literal exceeds", "numeric exponent exceeds")):
                raise error_type(f"{path} {exc}") from exc
            raise error_type(f"{path} function arguments must encode a JSON object") from exc
        _validate_tool_argument_complexity(decoded, path, error_type)
        try:
            # validate through the same rendering the template will perform, so history is
            # accepted exactly when flash can reproduce it faithfully.
            _template_json_object(arguments)
        except ValueError as exc:
            raise error_type(f"{path} {exc}") from exc
        calls.append((call_id, name))
    return calls


def _validate_tool_result(
    message: Mapping[str, Any],
    message_index: int,
    pending: Mapping[str, str],
    resolved: set[str],
    error_type: type[Exception],
) -> None:
    allowed = {"role", "content", "tool_call_id", "name"}
    if set(message) - allowed:
        raise error_type(f"message {message_index} tool result contains unsupported fields")
    call_id = message.get("tool_call_id")
    if type(call_id) is not str or not call_id:
        raise error_type(f"message {message_index} tool_call_id must be a nonempty string")
    if _contains_unpaired_surrogate(call_id):
        raise error_type(
            f"message {message_index} tool_call_id cannot contain an unpaired surrogate"
        )
    if call_id not in pending:
        raise error_type(f"message {message_index} references an unknown tool call id")
    if call_id in resolved:
        raise error_type(f"message {message_index} duplicates a tool result")
    name = message.get("name")
    if name is not None and name != pending[call_id]:
        raise error_type(f"message {message_index} tool result name does not match its call")
    content = message.get("content")
    if type(content) is not str and not (
        type(content) is list
        and all(
            type(block) is dict
            and set(block) == {"type", "text"}
            and block["type"] == "text"
            and type(block["text"]) is str
            for block in content
        )
    ):
        raise error_type(
            f"message {message_index} tool result content must be a string or text blocks"
        )
    texts = (content,) if type(content) is str else (block["text"] for block in content)
    if any(_contains_unpaired_surrogate(text) for text in texts):
        raise error_type("tool result content cannot contain an unpaired surrogate")
    resolved.add(call_id)


def _identifier_name(value: object, path: str, error_type: type[Exception]) -> str:
    if type(value) is str and _NAME_RE.fullmatch(value) is not None:
        return value
    raise error_type(f"{path} is invalid")
