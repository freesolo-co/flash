"""Routing round dataset parsing/splitting and the judge and scorer labels (pure helpers)."""

import json
import math

import pytest

from flash.routing import dataset, labels


def _line(index, *, content=None, **extra):
    row = {
        "id": f"r{index}",
        "created_at": f"2026-12-01T00:{index // 60:02d}:{index % 60:02d}Z",
        "routed_provider": "openai",
        "routed_model": "gpt-x",
        "request_payload": {
            "model": "router/acme",
            "stream": True,
            "user": "u",
            "messages": [{"role": "user", "content": content or f"question {index}"}],
            "max_tokens": 64,
        },
        "response_payload": {"choices": [{"message": {"content": f"answer {index}"}}]},
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "status_code": 200,
        "error": None,
    }
    row.update(extra)
    return json.dumps(row)


def test_parse_reads_the_backend_dataset_rows():
    # The exact row shape the backend's /rounds/{id}/dataset streams.
    def backend_row(index, model="gpt-x"):
        return json.dumps(
            {
                "id": f"b{index}",
                "created_at": f"2026-12-01T00:00:{index:02d}.123456+00:00",
                "request": {"model": "router/acme", "messages": [{"role": "user", "content": "q"}]},
                "response": {"choices": [{"message": {"content": f"a{index}"}}]},
                "model": model,
                "prompt_tokens": 12,
                "completion_tokens": 4,
            }
        )

    lines = [backend_row(0), backend_row(1, model="cheap/model")]
    total, rows = dataset.parse_dataset(lines, "gpt-x")
    assert total == 2
    [row] = rows
    assert row.id == "b0"
    assert row.request == {"messages": [{"role": "user", "content": "q"}]}
    assert row.answer == "a0"
    assert (row.prompt_tokens, row.completion_tokens) == (12, 4)


def test_parse_keeps_replayable_fields_and_skips_unusable_rows():
    lines = [
        _line(0),
        _line(1, status_code=500),
        _line(2, error="boom"),
        _line(3, routed_model="cheap/model"),  # answered by a candidate, not the current model
        _line(4, response_payload={"choices": [{"message": {"content": "  "}}]}),
        _line(5, request_payload={"messages": []}),
        "not json",
        "",
        _line(
            6,
            prompt_tokens=None,
            response_payload={
                "choices": [{"message": {"content": "a6"}}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 3},
            },
        ),
    ]
    total, rows = dataset.parse_dataset(lines, "gpt-x")
    assert total == 8
    assert [row.id for row in rows] == ["r0", "r6"]
    assert rows[0].request == {
        "messages": [{"role": "user", "content": "question 0"}],
        "max_tokens": 64,
    }
    assert rows[0].answer == "answer 0"
    assert (rows[1].prompt_tokens, rows[1].completion_tokens) == (7, 5)


def test_replays_keep_the_reasoning_settings_of_the_logged_request():
    settings = {
        "reasoning_effort": "high",
        "chat_template_kwargs": {"enable_thinking": True},
    }
    request = {"messages": [{"role": "user", "content": "q"}], **settings}
    assert dataset.replay_request({**request, "stream": True, "user": "u"}) == request


def test_replays_generate_as_many_choices_as_the_logged_request():
    request = {"messages": [{"role": "user", "content": "q"}], "n": 4}
    choices = [{"message": {"content": f"a{index}"}} for index in range(4)]
    line = _line(
        0,
        request_payload={**request, "stream": True},
        response_payload={"choices": choices},
        completion_tokens=400,
    )
    _, [row] = dataset.parse_dataset([line], "gpt-x")
    assert row.request == request
    assert (row.answer, row.completion_tokens) == ("a0", 400)


@pytest.mark.parametrize("kind", ["image_url", "image", "input_image", "input_audio", "file"])
def test_multimodal_requests_never_reach_replay_or_judge(kind):
    text = {"type": "text", "text": "What does this show?"}
    request = {
        "messages": [
            {
                "role": "user",
                "content": [text, {"type": kind, kind: {"url": "https://test.invalid/x"}}],
            },
            {"role": "user", "content": "Explain."},
        ]
    }
    total, rows = dataset.parse_dataset(
        [_line(0, request_payload=request), _line(1, content=[text])], "gpt-x"
    )
    assert total == 2
    assert [row.id for row in rows] == ["r1"]
    with pytest.raises(ValueError, match="text-only"):
        labels.judge_messages(request, "reference", "candidate")


def test_parse_dedupes_keeping_the_oldest_and_orders_by_time():
    lines = [_line(5, content="same"), _line(1, content="same"), _line(3)]
    _, rows = dataset.parse_dataset(lines, "gpt-x")
    assert [row.id for row in rows] == ["r1", "r3"]


def test_distinct_raw_requests_cannot_leak_a_rendered_prompt_or_id_across_splits():
    tail = "a" * 6000
    lines = [_line(0, content="old" + tail), _line(1, content="new" + tail), _line(2, id="r0")]
    _, rows = dataset.parse_dataset(lines, "gpt-x")
    assert [row.id for row in rows] == ["r0"]


def test_split_is_by_time_with_minimum_eval_and_seeded_caps():
    _, rows = dataset.parse_dataset([_line(i) for i in range(300)], "gpt-x")
    train, held_out = dataset.split(rows, seed="round-1")
    assert (len(train), len(held_out)) == (240, 60)
    assert max(r.created_at for r in train) < min(r.created_at for r in held_out)
    small_train, small_eval = dataset.split(rows[:120], seed="s")
    assert (len(small_train), len(small_eval)) == (70, 50)  # min eval 50
    capped_train, capped_eval = dataset.split(rows, seed="s", max_train=100, max_eval=20)
    assert (len(capped_train), len(capped_eval)) == (100, 20)
    assert capped_train == sorted(capped_train, key=lambda r: r.created_at)
    again, _ = dataset.split(rows, seed="s", max_train=100, max_eval=20)
    assert again == capped_train
    with pytest.raises(dataset.DatasetError, match="at least 100"):
        dataset.split(rows[:99], seed="s")


def test_logged_request_round_trips():
    _, rows = dataset.parse_dataset([_line(0)], "gpt-x")
    assert dataset.LoggedRequest.from_dict(json.loads(json.dumps(rows[0].to_dict()))) == rows[0]


def test_answer_text_reads_openai_anthropic_and_strings():
    openai = {
        "choices": [
            {
                "message": {
                    "content": [{"type": "text", "text": "hi"}],
                    "tool_calls": [{"function": {"name": "f", "arguments": '{"a":1}'}}],
                }
            }
        ]
    }
    assert dataset.answer_text(openai) == 'hi\ntool call f: {"a":1}'
    anthropic = {
        "content": [
            {"type": "text", "text": "ok"},
            {"type": "tool_use", "name": "g", "input": {"b": 2}},
            "junk",
        ]
    }
    assert dataset.answer_text(anthropic) == 'ok\ntool call g: {"b": 2}'
    assert dataset.answer_text("plain") == "plain"
    assert dataset.answer_text(None) == ""
    assert dataset.answer_text({"choices": []}) == ""


def test_usage_and_cost():
    assert dataset.usage_tokens({"usage": {"input_tokens": 4, "output_tokens": 2}}) == (4, 2)
    assert dataset.usage_tokens({"usage": {"prompt_tokens": -1}}) == (0, 0)
    assert dataset.usage_tokens([]) == (0, 0)
    assert dataset.usd(1_000_000, 500_000, (2.0, 4.0)) == pytest.approx(4.0)


def test_timestamps_accept_numbers_and_fall_back_to_position():
    row = json.loads(_line(0))
    row["created_at"] = 123.5
    parsed = dataset.parse_row(row, 9, "gpt-x")
    assert parsed.created_at == 123.5
    row["created_at"] = "garbage"
    assert dataset.parse_row(row, 9, "gpt-x").created_at == 9.0


def test_judge_messages_and_verdicts():
    messages = labels.judge_messages(
        {"messages": [{"role": "user", "content": "q"}]}, "ref answer", "cand answer"
    )
    assert messages[0] == {"role": "system", "content": labels.JUDGE_SYSTEM_PROMPT}
    assert messages[1]["content"] == (
        "Request:\nuser: q\n\nAnswer A (reference):\nref answer\n\n"
        "Answer B (candidate):\ncand answer"
    )
    assert labels.parse_verdict('{"verdict": "B"}') is True
    assert labels.parse_verdict('{"verdict": "tie"}') is True
    assert labels.parse_verdict('```json\n{"verdict": "a"}\n```') is False
    for bad in ("", "nope", '{"verdict": "maybe"}', "[1]"):
        with pytest.raises(ValueError, match="verdict"):
            labels.parse_verdict(bad)


def test_pairwise_judge_sees_request_constraints_and_customer_rubric():
    request = {
        "messages": [{"role": "user", "content": "look this up"}],
        "tool_choice": "required",
        "tools": [
            {
                "function": {
                    "name": "find",
                    "description": "Search by ID",
                    "parameters": {"required": ["id"]},
                }
            }
        ],
        "response_format": {"type": "json_schema", "json_schema": {"required": ["answer"]}},
    }
    system, user = labels.judge_messages(request, "A", "B", criteria="Prefer short answers")
    assert system["content"] == labels.JUDGE_SYSTEM_PROMPT
    text = user["content"]
    assert "Prefer short answers" in text
    assert "Search by ID" in text
    assert '"tool_choice": "required"' in text
    assert '["id"]' in text
    assert '["answer"]' in text


def _scored(top):
    return {
        "choices": [
            {"logprobs": {"content": [{"token": "Y", "logprob": 0.0, "top_logprobs": top}]}}
        ]
    }


def test_yes_probability_normalizes_y_against_n():
    top = [
        {"token": "Y", "logprob": math.log(0.6)},
        {"token": " Y", "logprob": math.log(0.1)},
        {"token": "y", "logprob": math.log(0.05)},
        {"token": "N", "logprob": math.log(0.3)},
        {"token": "maybe", "logprob": math.log(0.01)},
        {"token": "N", "logprob": None},
    ]
    # Case kept, whitespace stripped: exactly how serving reads the scorer.
    assert labels.yes_probability(_scored(top)) == pytest.approx(0.7)
    with pytest.raises(ValueError, match="no probability on Y or N"):
        labels.yes_probability(_scored([{"token": "x", "logprob": 0.0}]))
    only_first = {"choices": [{"logprobs": {"content": [{"token": "N", "logprob": -0.1}]}}]}
    with pytest.raises(ValueError, match="no probability on Y or N"):
        labels.yes_probability(only_first)
    with pytest.raises(ValueError, match="no logprobs"):
        labels.yes_probability({"choices": [{"message": {"content": "Y"}}]})
