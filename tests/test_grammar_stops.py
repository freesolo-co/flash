"""A grammar may end where Qwen chat ends (<|im_end|>), not only at the tokenizer EOS.

Regression: on Qwen3.5 Base (EOS <|endoftext|>) xgrammar masked <|im_end|>, so a required or
named tool_choice, whose grammar always allows another call, never stopped: the model repeated
calls until max_tokens and the response carried no parseable call.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import ClassVar

import pytest

from flash.serve.runtime.grammar_stops import (
    grammar_stop_token_ids,
    install_chat_end_grammar_stops,
)

EOS, IM_END, UNK = 248044, 248046, 3


def _tokenizer(eos=EOS, im_end=IM_END, unk=None):
    return SimpleNamespace(
        eos_token_id=eos,
        unk_token_id=unk,
        convert_tokens_to_ids=lambda token: im_end if token == "<|im_end|>" else None,
    )


def test_base_tokenizer_adds_the_chat_end_after_its_eos():
    assert grammar_stop_token_ids(_tokenizer()) == [EOS, IM_END]


@pytest.mark.parametrize(
    "tokenizer",
    [
        _tokenizer(eos=IM_END),  # instruct: EOS already is the chat end
        _tokenizer(im_end=None),  # no ChatML end token
        _tokenizer(im_end=UNK, unk=UNK),  # unknown token
        _tokenizer(im_end=-1),
        _tokenizer(eos=None),
    ],
)
def test_other_tokenizers_keep_xgrammars_default(tokenizer):
    assert grammar_stop_token_ids(tokenizer) is None


@pytest.fixture
def info_cls():
    class Info:
        calls: ClassVar[list] = []

        @staticmethod
        def from_huggingface(tokenizer, *, vocab_size=None, stop_token_ids=None):
            Info.calls.append((vocab_size, stop_token_ids))
            return stop_token_ids

    return Info


def test_install_passes_the_chat_end_when_vllm_leaves_stop_ids_unset(info_cls):
    install_chat_end_grammar_stops(info_cls)
    # vLLM 0.23's XgrammarBackend: from_huggingface(tokenizer, vocab_size=...)
    assert info_cls.from_huggingface(_tokenizer(), vocab_size=10) == [EOS, IM_END]
    assert info_cls.calls == [(10, [EOS, IM_END])]


def test_install_keeps_default_for_instruct_and_explicit_stop_ids(info_cls):
    install_chat_end_grammar_stops(info_cls)
    assert info_cls.from_huggingface(_tokenizer(eos=IM_END), vocab_size=10) is None
    assert info_cls.from_huggingface(_tokenizer(), vocab_size=10, stop_token_ids=[7]) == [7]


def test_install_is_idempotent(info_cls):
    install_chat_end_grammar_stops(info_cls)
    wrapped = info_cls.from_huggingface
    install_chat_end_grammar_stops(info_cls)
    assert info_cls.from_huggingface is wrapped
    assert info_cls.from_huggingface(_tokenizer(), vocab_size=10) == [EOS, IM_END]
    assert info_cls.calls == [(10, [EOS, IM_END])]


def test_real_xgrammar_lets_a_forced_call_end_at_im_end_only_after_the_call():
    """End to end with xgrammar's own matcher, the real forced-call regex and a ChatML vocab."""
    xgrammar = pytest.importorskip("xgrammar")
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            "Qwen/Qwen3.5-0.8B-Base", local_files_only=True
        )
    except OSError:
        pytest.skip("Qwen3.5 Base tokenizer is not cached")

    from flash.serve.request.tool_calls import normalize_tools
    from flash.serve.request.tool_choice import tool_choice_structured_outputs

    tools = normalize_tools(
        [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                        "additionalProperties": False,
                    },
                },
            }
        ]
    )
    regex = tool_choice_structured_outputs(tools, "required")["regex"]
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")

    class Info(xgrammar.TokenizerInfo):
        pass

    install_chat_end_grammar_stops(Info)
    info = Info.from_huggingface(tokenizer, vocab_size=len(tokenizer))
    matcher = xgrammar.GrammarMatcher(xgrammar.GrammarCompiler(info).compile_regex(regex))

    def im_end_allowed() -> bool:
        mask = xgrammar.allocate_token_bitmask(1, info.vocab_size)
        matcher.fill_next_token_bitmask(mask)
        return bool((int(mask[0][im_end // 32]) >> (im_end % 32)) & 1)

    for token in tokenizer.encode(
        "<tool_call>\n<function=get_weather>\n", add_special_tokens=False
    ):
        assert matcher.accept_token(token)
    assert not im_end_allowed()
    rest = "<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"
    for token in tokenizer.encode(rest, add_special_tokens=False):
        assert matcher.accept_token(token)
    assert im_end_allowed()
    assert matcher.accept_token(im_end)
    assert matcher.is_terminated()
