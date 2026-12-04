"""Chat-turn boundaries for pretrained checkpoints with document-level EOS metadata."""

from typing import Any

PRETRAINED_CHAT_MODELS = frozenset({"Qwen/Qwen3.5-0.8B-Base", "Qwen/Qwen3.5-9B-Base"})


def chat_stop_token_ids(
    model: str, tokenizer: Any, *, is_chat: bool, constrained: bool = False
) -> list[int] | None:
    """Stop Base chat at im_end without changing its tokenizer or raw completion EOS.

    A grammar-constrained request (`constrained`) stops at im_end even with a raw prompt: serving
    lets a grammar end at im_end on these models (flash.serve.runtime.grammar_stops), and once a
    grammar has ended vLLM stops constraining, so generation must stop wherever the grammar can.
    """
    if model not in PRETRAINED_CHAT_MODELS or not (is_chat or constrained):
        return None
    token_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if type(token_id) is not int or token_id < 0 or token_id == tokenizer.unk_token_id:
        raise ValueError(f"{model} tokenizer is missing its chat end token")
    return [token_id]
