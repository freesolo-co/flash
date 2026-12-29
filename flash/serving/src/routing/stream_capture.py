"""Relay an OpenAI chat-completion SSE stream while capturing the answer for the request log.

Each ``data:`` chunk may have its ``model`` rewritten (external upstreams name their own model; the
caller must see ``router/<slug>``). The capture is best-effort: a chunk it cannot parse is relayed
unchanged and simply not captured.
"""

import contextlib
import json
from collections.abc import AsyncIterator, Callable
from typing import Any


class StreamCapture:
    def __init__(
        self, *, model: str | None = None, record: bool = True, hide_usage: bool = False
    ) -> None:
        self._model = model
        self._record = record
        self._hide_usage = hide_usage
        self._done = False
        self._buffer = b""
        self._choices: dict[int, dict[str, Any]] = {}
        self.usage: dict[str, Any] | None = None
        self.error: Any = None

    def _absorb(self, chunk: dict[str, Any]) -> None:
        if isinstance(chunk.get("usage"), dict):
            self.usage = chunk["usage"]
        if chunk.get("error") is not None:
            self.error = chunk["error"]
        for choice in chunk.get("choices") or []:
            index = int(choice.get("index", 0))
            slot = self._choices.setdefault(index, {"content": "", "tool_calls": {}})
            delta = choice.get("delta") or {}
            if isinstance(delta.get("content"), str):
                slot["content"] += delta["content"]
            if isinstance(delta.get("reasoning_content"), str):
                slot["reasoning_content"] = (
                    slot.get("reasoning_content", "") + (delta["reasoning_content"])
                )
            for call in delta.get("tool_calls") or []:
                merged = slot["tool_calls"].setdefault(
                    int(call.get("index", 0)), {"function": {"name": "", "arguments": ""}}
                )
                for key in ("id", "type"):
                    if call.get(key):
                        merged[key] = call[key]
                function = call.get("function") or {}
                merged["function"]["name"] += function.get("name") or ""
                merged["function"]["arguments"] += function.get("arguments") or ""
            if choice.get("finish_reason"):
                slot["finish_reason"] = choice["finish_reason"]

    def _line(self, line: bytes) -> bytes:
        if not line.startswith(b"data:"):
            return line
        data = line[5:].strip()
        if data == b"[DONE]":
            self._done = True
            return line
        try:
            chunk = json.loads(data)
        except (ValueError, RecursionError):
            return line
        if not isinstance(chunk, dict):
            return line
        if self._record:
            with contextlib.suppress(Exception):
                self._absorb(chunk)
        hide_usage = self._hide_usage and "usage" in chunk
        if hide_usage:
            if chunk.get("choices") == [] and "error" not in chunk:
                return b""
            # OpenAI also adds usage:null on ordinary deltas when enabled.
            chunk.pop("usage")
        if self._model is not None and "model" in chunk:
            chunk["model"] = self._model
        elif not hide_usage:
            return line
        return b"data: " + json.dumps(chunk, separators=(",", ":")).encode()

    def feed(self, data: bytes) -> bytes:
        """Return the bytes to relay for ``data``, holding back an incomplete trailing line."""
        self._buffer += data
        *lines, self._buffer = self._buffer.split(b"\n")
        out = b"".join(self._line(line) + b"\n" for line in lines)
        # Local serving emits a usage-only event in its own chunk. Capture it for
        # the log but don't introduce an extra event for clients that didn't ask.
        return b"" if self._hide_usage and out == b"\n\n" else out

    @property
    def complete(self) -> bool:
        return bool(self._choices) and (
            self._done or all(slot.get("finish_reason") for slot in self._choices.values())
        )

    def tail(self) -> bytes:
        rest, self._buffer = self._buffer, b""
        return self._line(rest) if rest else b""

    def response_payload(self) -> dict[str, Any]:
        choices = []
        for index in sorted(self._choices):
            slot = self._choices[index]
            message: dict[str, Any] = {"role": "assistant", "content": slot["content"]}
            if slot.get("reasoning_content"):
                message["reasoning_content"] = slot["reasoning_content"]
            if slot["tool_calls"]:
                message["tool_calls"] = [slot["tool_calls"][i] for i in sorted(slot["tool_calls"])]
            choices.append(
                {"index": index, "message": message, "finish_reason": slot.get("finish_reason")}
            )
        payload: dict[str, Any] = {"object": "chat.completion", "choices": choices}
        if self.usage is not None:
            payload["usage"] = self.usage
        if self.error is not None:
            payload["error"] = self.error
        return payload


async def relay(
    source: AsyncIterator[bytes],
    capture: StreamCapture,
    on_done: Callable[[StreamCapture, BaseException | None], None],
) -> AsyncIterator[bytes]:
    """Yield ``source`` through ``capture``; ``on_done`` runs once when the stream ends or fails."""
    failure: BaseException | None = None
    try:
        async for data in source:
            out = capture.feed(data)
            if out:
                yield out
        tail = capture.tail()
        if tail:
            yield tail
    except BaseException as exc:
        failure = exc
        raise
    finally:
        with contextlib.suppress(Exception):
            on_done(capture, failure)
        close = getattr(source, "aclose", None)
        if close is not None:
            await close()
