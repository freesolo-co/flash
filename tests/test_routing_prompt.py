"""The router scorer prompt is shared verbatim by serving and training."""

from flash.routing import prompt


def test_system_prompt_is_the_contract_text():
    assert prompt.SYSTEM_PROMPT == (
        "You decide whether a candidate model can answer a request as well as the reference "
        "model. Reply with only Y or N."
    )


def test_scorer_messages_follow_the_contract_layout():
    body = {
        "messages": [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}]
    }
    messages = prompt.scorer_messages("cheap/model", "gpt-x", body)
    assert messages == [
        {"role": "system", "content": prompt.SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Candidate model: cheap/model\nReference model: gpt-x\n\n"
                "Request:\nsystem: be brief\nuser: hi"
            ),
        },
    ]


def test_render_includes_tool_schema_names_content_parts_and_tool_calls():
    body = {
        "tools": [
            {"type": "function", "function": {"name": "search", "parameters": {}}},
            {"type": "function", "function": {"name": "fetch"}},
            "junk",
        ],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "look"}, {"type": "image_url"}]},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"function": {"name": "search", "arguments": "{}"}}],
            },
            {"role": "tool", "content": "result"},
            "not a message",
        ],
    }
    assert prompt.render_request(body) == (
        "tools: search, fetch\nuser: look\n[image_url]\nassistant: tool calls: search\ntool: result"
    )


def test_render_keeps_the_last_6000_chars_and_the_tools_line():
    long = "x" * 10_000 + "END"
    plain = prompt.render_request({"messages": [{"role": "user", "content": long}]})
    assert len(plain) == prompt.MAX_REQUEST_CHARS
    assert plain.endswith("END")
    with_tools = prompt.render_request(
        {"tools": [{"function": {"name": "t"}}], "messages": [{"role": "user", "content": long}]}
    )
    assert len(with_tools) == prompt.MAX_REQUEST_CHARS
    assert with_tools.startswith("tools: t\n")
    assert with_tools.endswith("END")


def test_render_handles_missing_messages_and_odd_content():
    assert prompt.render_request({}) == ""
    assert prompt.render_request({"messages": [{"content": {"a": 1}}]}) == 'user: {"a": 1}'
    assert (
        prompt.render_request({"messages": [{"role": "user", "content": "abc"}]}, limit=2) == "bc"
    )
