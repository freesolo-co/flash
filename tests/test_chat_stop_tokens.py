from types import SimpleNamespace

import pytest

from flash.content.stop_tokens import chat_stop_token_ids


@pytest.mark.parametrize("token_id", [None, -1, True, 7])
def test_base_chat_rejects_missing_or_unknown_turn_boundary(token_id):
    tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda _: token_id, unk_token_id=7)
    with pytest.raises(ValueError, match="missing its chat end token"):
        chat_stop_token_ids("Qwen/Qwen3.5-9B-Base", tokenizer, is_chat=True)


def _tok():
    return SimpleNamespace(convert_tokens_to_ids=lambda _: 42, unk_token_id=7)


@pytest.mark.parametrize(
    ("model", "is_chat", "constrained", "expected"),
    [
        ("Qwen/Qwen3.5-9B-Base", True, False, [42]),
        ("Qwen/Qwen3.5-9B-Base", False, False, None),  # raw completion keeps the document EOS
        # a grammar may end at im_end on Base, so a constrained raw prompt must stop there too
        ("Qwen/Qwen3.5-9B-Base", False, True, [42]),
        ("Qwen/Qwen3.5-0.8B-Base", False, True, [42]),
        ("Qwen/Qwen3.5-9B", True, True, None),  # instruct: im_end already is the EOS
    ],
)
def test_constrained_base_requests_stop_where_the_grammar_can_end(
    model, is_chat, constrained, expected
):
    assert chat_stop_token_ids(model, _tok(), is_chat=is_chat, constrained=constrained) == expected
