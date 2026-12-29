"""Operator opt-in for the native, hosted-only Inkling worker."""

import os
import re
from decimal import Decimal

from flash.core.inkling import INKLING_ID

PRICE_ENV = "FLASH_INKLING_USD_PER_MTOK"


def rates() -> tuple[str, str, str]:
    """Capture operator-approved prompt and completion rates. No prefix cache discount."""
    values = os.environ.get(PRICE_ENV, "").split(",")
    if len(values) != 2 or not all(
        re.fullmatch(r"[0-9]{1,8}(?:\.[0-9]{1,12})?", v) and Decimal(v) > 0 for v in values
    ):
        raise ValueError(f"{PRICE_ENV} requires positive prompt,completion USD per million tokens")
    return values[0], values[1], values[0]


def enabled() -> bool:
    from flash.serving.nebius_cloud.config import MODE_ENV, MODELS_ENV, parse_models

    if os.environ.get(MODE_ENV) != "serve" or os.environ.get("FLASH_VM_LAMBDA_CONTROL") != "1":
        return False
    allowed = parse_models(os.environ.get(MODELS_ENV))
    if allowed is not None and INKLING_ID not in allowed:
        return False
    if not os.environ.get(PRICE_ENV):
        return False
    rates()
    return True


def validate_request(payload):
    """Shared HTTP and worker boundary: no silently ignored sampling or chat controls."""
    unsupported = (
        "stop",
        "structured_outputs",
        "tools",
        "tool_choice",
        "logprobs",
        "top_logprobs",
        "logprob_token_ids",
        "frequency_penalty",
        "presence_penalty",
    )
    if (
        any(getattr(payload, key, None) for key in unsupported)
        or getattr(payload, "parallel_tool_calls", None) is not None
        or getattr(payload, "n", 1) != 1
    ):
        raise ValueError(
            "Inkling supports a single text completion without tool or output controls"
        )
    options = payload.chat_template_kwargs or {}
    if options.keys() - {"enable_thinking"} or not isinstance(
        options.get("enable_thinking", False), bool
    ):
        raise ValueError("Inkling supports only boolean enable_thinking")
    texts = [payload.prompt] if payload.prompt else []
    for msg in payload.messages or []:
        if msg.get("role") not in ("developer", "system", "user", "assistant") or msg.keys() - {
            "role",
            "content",
            "reasoning_content",
        }:
            raise ValueError("Inkling requires text-only chat messages")
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if not isinstance(part, dict) or part.get("type") != "text":
                    raise ValueError("Inkling requires text-only chat messages")
                texts.append(part.get("text"))
        else:
            texts.append(content)
        if msg.get("reasoning_content") is not None:
            texts.append(msg["reasoning_content"])
    if any(not isinstance(text, str) or "<|" in text for text in texts):
        raise ValueError("Inkling requires text without control markers")
