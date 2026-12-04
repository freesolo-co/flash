"""Let a structured-outputs grammar end where Qwen chat ends: at <|im_end|>.

vLLM 0.23 builds xgrammar's ``TokenizerInfo`` without stop ids, so xgrammar ends a grammar only
on the tokenizer's ``eos_token_id`` and masks every other special token. A Base Qwen3.5
tokenizer's EOS is ``<|endoftext|>``, while its chat turns end at ``<|im_end|>``
(flash.content.stop_tokens). Under a grammar the model could therefore never emit the token it
stops chat with. A grammar that always allows more text (a required or named tool_choice, which
may add another call) ran to ``max_tokens`` with no parseable call.

This makes ``<|im_end|>`` a grammar terminator too, for tokenizers whose EOS is something else.
Serving stops every grammar-constrained request on those models at ``<|im_end|>``
(``chat_stop_token_ids(..., constrained=True)``), so a grammar never ends on a token generation
continues past. Tokenizers whose EOS already is ``<|im_end|>`` keep xgrammar's default.

Runs inside vLLM's EngineCore, installed by ``QwenCacheScheduler`` before any grammar compiles
(vLLM creates the xgrammar backend lazily, on the first grammar request).
"""

from __future__ import annotations

from typing import Any

CHAT_END = "<|im_end|>"
_MARK = "_flash_chat_end_stops"


def grammar_stop_token_ids(tokenizer: Any) -> list[int] | None:
    """``[eos, <|im_end|>]`` when the chat end differs from the EOS, else None (keep default)."""
    eos = getattr(tokenizer, "eos_token_id", None)
    if type(eos) is not int:
        return None
    try:
        end = tokenizer.convert_tokens_to_ids(CHAT_END)
    except (KeyError, ValueError, TypeError):
        return None
    if type(end) is not int or end < 0 or end == eos:
        return None
    if end == getattr(tokenizer, "unk_token_id", None):
        return None
    return [eos, end]


def install_chat_end_grammar_stops(tokenizer_info_cls: Any = None) -> None:
    """Wrap ``TokenizerInfo.from_huggingface`` to add the chat end when stop ids are unset."""
    if tokenizer_info_cls is None:
        import xgrammar

        tokenizer_info_cls = xgrammar.TokenizerInfo
    current = tokenizer_info_cls.from_huggingface
    if getattr(current, _MARK, False):
        return

    def from_huggingface(tokenizer: Any, **kwargs: Any) -> Any:
        if kwargs.get("stop_token_ids") is None:
            stops = grammar_stop_token_ids(tokenizer)
            if stops is not None:
                kwargs["stop_token_ids"] = stops
        return current(tokenizer, **kwargs)

    setattr(from_huggingface, _MARK, True)
    tokenizer_info_cls.from_huggingface = staticmethod(from_huggingface)
