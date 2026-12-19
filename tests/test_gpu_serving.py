"""Hosted generation must preserve exact text across delta and parser boundaries."""

import asyncio

from flash.serving.src.engine.generation import stream_generate
from tests.serving.test_inference_duration import _Owner, _revision
from tests.serving.test_stream_resume import _batch, _DecodingTok, _RecordingEngine


def test_interleaved_choices_retain_only_their_own_text():
    owner = _Owner(_revision())
    fragments = ("\U0001d11e", "", "\r", "\n", "e", "\u0301", "\x00") * 256
    batches = []
    for pos, fragment in enumerate(fragments):
        finish = "length" if pos == len(fragments) - 1 else None
        batch = _batch([21], fragment, finish, prompt=[11, 12])
        other = _batch([22], "z", finish).outputs[0]
        other.index = 1
        batch.outputs.insert(0, other)
        batches.append(batch)
    owner.engine = _RecordingEngine(batches)
    payload = {
        "model_id": owner.record.model_id,
        "prompt": "hi",
        "n": 2,
        "temperature": 0.7,
        "max_tokens": len(fragments),
    }

    async def collect():
        return [event async for event in stream_generate(owner, payload)]

    events = asyncio.run(collect())
    final = events[-1]
    assert final["completion_tokens"] == 2 * len(fragments)
    assert [c["text"] for c in final["choices"]] == ["".join(fragments), "z" * len(fragments)]
    assert [e["text"] for e in events if e["type"] == "delta" and e["index"] == 0] == [
        text for text in fragments if text
    ]


def test_resume_preserves_prefix_held_back_delta_and_unfinished_tool_marker():
    owner = _Owner(_revision())
    owner.tokenizer = _DecodingTok()
    owner.tool_parser = "qwen3_coder"
    sent = list(map(ord, "A\r\n"))
    owner.engine = _RecordingEngine([_batch([22], "B<tool_", "stop", prompt=[11, 12, *sent])])
    payload = {
        "model_id": owner.record.model_id,
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{"type": "function", "function": {"name": "lookup"}}],
        "tool_choice": "auto",
    }

    async def collect():
        resume = {"token_ids": sent, "text": "A"}
        return [event async for event in stream_generate(owner, payload, resume=resume)]

    events = asyncio.run(collect())
    assert [e["text"] for e in events if e["type"] == "delta"] == ["\r\n", "B", "<tool_"]
    assert events[-1]["choices"] == [
        {"index": 0, "text": "A\r\nB<tool_", "token_ids": [*sent, 22], "finish_reason": "stop"}
    ]
