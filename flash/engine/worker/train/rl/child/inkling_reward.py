"""Single-resident Inkling GRPO: register, verify and score one synchronous group."""

from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from types import SimpleNamespace
from uuid import uuid4

from flash.core.catalog import INKLING_MAX_CONTEXT, INKLING_REVISION
from flash.engine.worker.train.core.rollout.contract import (
    PROTOCOL_VERSION,
    RolloutRequest,
    digest,
    integer,
    token_digest,
    validate_result,
    validate_tokens,
)
from flash.engine.worker.train.core.rollout.episode import validate_episode
from flash.engine.worker.train.core.rollout.identity import model_identity, policy_identity
from flash.engine.worker.train.rl.child.multiturn import post_json
from flash.engine.worker.train.rl.child.reward import compute_score
from flash.engine.worker.train.rl.rollout.identity import RolloutIdentity
from flash.envs.scoring.context import RolloutContext, RolloutTurn


@dataclass(frozen=True)
class _Group:
    prompt: list[int]
    requests: tuple[RolloutRequest, ...]
    sampling: dict


def _identity(request):
    return RolloutIdentity(
        request.optimizer_step, request.sample_index, request.rollout_ordinal, False
    ).to_dict()


def _solution(tokenizer, tokens, thinking):
    # Decode only the model's text channels. In particular, effort=none does NOT guarantee
    # absence of thinking, and skip_special_tokens on the whole sample would leak it to graders.
    role, thought, text, end = tokenizer.convert_tokens_to_ids(
        ["<|message_model|>", "<|content_thinking|>", "<|content_text|>", "<|end_message|>"]
    )
    if role not in tokens and thought not in tokens and text not in tokens:
        return tokenizer.decode(tokens, skip_special_tokens=True)
    answers, thoughts = [], []
    i = 0
    while i + 1 < len(tokens):
        if tokens[i] != role or tokens[i + 1] not in (thought, text):
            i += 1
            continue
        target = thoughts if tokens[i + 1] == thought else answers
        start = i = i + 2
        while i < len(tokens) and tokens[i] not in (end, tokenizer.eos_token_id):
            i += 1
        target.append(tokenizer.decode(tokens[start:i], skip_special_tokens=True))
        i += 1
    answer = "".join(answers)
    if thinking and thoughts:
        # Use Flash's existing thinking parser and penalty, including for truncated reasoning.
        return "<think>" + "\n".join(thoughts) + "</think>" + answer
    return answer


def _evidence(group, request, sequence, mask_truncated, vocab_size):
    tokens = sequence["tokens"]
    logs = sequence.get("sampling_logprobs")
    finish = sequence["finish_reason"]
    validate_tokens(tokens, logs)
    eos, limit = group.sampling["eos_token_id"], group.sampling["max_tokens"]
    if not tokens or len(tokens) > limit or any(token >= vocab_size for token in tokens):
        raise ValueError("invalid Inkling rollout tokens or length")
    if (
        eos in tokens[:-1]
        or finish != ("stop" if tokens[-1] == eos else "length")
        or (finish == "length" and len(tokens) != limit)
    ):
        raise ValueError("Inkling rollout termination does not match EOS or token budget")
    # Generation and optimization share the very same model. The trainer acknowledges its
    # resident policy version at registration; there is no separate inference weight transfer.
    result = {
        "request": request.encode(),
        "load_ack": f"resident:{request.policy.adapter_revision}",
        "termination": finish,
        "sampling": group.sampling,
        "token_digest": digest([tokens, logs]),
    }
    validate_result(request, result, tokens, logs, prompt_ids=group.prompt)
    mask = [int(not (mask_truncated and finish == "length"))] * len(tokens)
    receipt = {
        "protocol_version": PROTOCOL_VERSION,
        "turns": [{"start": 0, "end": len(tokens), "result": result}],
        "assistant_mask": [1] * len(tokens),
        "termination": finish,
        "token_digest": token_digest(group.prompt, tokens, logs, mask),
    }
    context = RolloutContext(
        request.policy,
        request.optimizer_step,
        request.sample_index,
        request.rollout_ordinal,
        request.logprob_definition,
        (RolloutTurn(tuple(group.prompt), tuple(tokens), tuple(logs), group.sampling, finish),),
    )
    return context, receipt


def _verify_for_backward(group, sequences, receipts, mask_truncated):
    # Check the inputs that are about to enter backward, not a second copy of the wire data.
    for request, sequence, receipt in zip(group.requests, sequences, receipts, strict=True):
        tokens, finish = sequence["tokens"], sequence["finish_reason"]
        accepted = validate_episode(
            receipt,
            group.prompt,
            tokens,
            sequence["sampling_logprobs"],
            [int(not (mask_truncated and finish == "length"))] * len(tokens),
            run_id=request.policy.run_id,
            optimizer_step=request.optimizer_step,
        )
        if accepted != request or receipt["termination"] != finish:
            raise ValueError("Inkling episode does not match its registered request")


def _score(item):
    solution, extra = item
    score = compute_score(None, solution, None, extra)
    if not math.isfinite(score):
        raise ValueError("Inkling reward bridge returned a non-finite reward")
    return score


class InklingReward:
    """One per child process; register before generation, score once before backward."""

    def __init__(self, tokenizer, *, model_path, run_id, template_kwargs, mask_truncated=False):
        self._tokenizer = tokenizer
        self._vocab_size = len(tokenizer)
        self._thinking = template_kwargs["reasoning_effort"] != "none"
        self._mask_truncated = mask_truncated
        self._model = model_identity(
            SimpleNamespace(
                path=model_path,
                tokenizer=tokenizer,
                runtime_options={
                    "rollout_run_id": run_id,
                    "rollout_template_kwargs": template_kwargs,
                },
            )
        )
        if self._model[1] != INKLING_REVISION:
            raise ValueError("Inkling rollout requires the pinned Inkling revision")
        self._pending: _Group | None = None
        self._last_step = None

    def register(self, *, step, index, count, prompt_ids, temperature, max_tokens, policy_version):
        if self._pending is not None:
            raise RuntimeError("Inkling rollout group still pending")
        integer(step, "optimizer step", 1)
        integer(index, "sample index")
        if self._last_step is not None and step != self._last_step + 1:
            raise ValueError("Inkling rollout steps must be consecutive")
        if integer(policy_version, "policy version") != step - 1:
            raise ValueError("stale Inkling rollout policy version")
        if integer(count, "group size", 2) > 8:
            raise ValueError("Inkling rollout group size exceeds 8")
        if (
            type(temperature) not in (float, int)
            or not math.isfinite(temperature)
            or temperature <= 0
        ):
            raise ValueError("Inkling rollout requires a positive finite temperature")
        integer(max_tokens, "max tokens", 1)
        if not prompt_ids or len(prompt_ids) + max_tokens > INKLING_MAX_CONTEXT:
            raise ValueError("invalid Inkling rollout context length")
        for token in prompt_ids:
            if integer(token, "prompt token id") >= self._vocab_size:
                raise ValueError("invalid Inkling prompt token")
        policy = policy_identity(self._model, policy_version)
        prompt_digest = digest(prompt_ids)
        requests = tuple(
            RolloutRequest(
                PROTOCOL_VERSION,
                policy,
                step,
                index,
                ordinal,
                uuid4().hex,
                0,
                uuid4().hex,
                prompt_digest,
                "processed_logprobs",
            )
            for ordinal in range(count)
        )
        sampling = {
            "max_tokens": max_tokens,
            "temperature": float(temperature),
            "top_k": 0,
            "top_p": 1.0,
            "eos_token_id": self._tokenizer.eos_token_id,
        }
        ack = post_json(
            os.environ["FLASH_VERL_REWARD_URL"],
            "/identity/register",
            {"identities": [_identity(request) for request in requests]},
            error_style="reward",
        )
        if (
            not isinstance(ack, dict)
            or type(ack.get("optimizer_step")) is not int
            or type(ack.get("registered")) is not int
            or ack["optimizer_step"] != step
            or ack["registered"] != count
        ):
            raise RuntimeError("invalid Inkling rollout registration acknowledgement")
        self._pending = _Group(prompt_ids, requests, sampling)
        self._last_step = step

    def score(self, sequences) -> list[float]:
        group, self._pending = self._pending, None
        if group is None:
            raise RuntimeError("no registered Inkling rollout group")
        if len(sequences) != len(group.requests):
            raise ValueError("Inkling rollout count does not match registration")
        # Validate EVERY member before sending even one score. A relative judge holds requests
        # until all siblings arrive, so partial submission or a smaller pool can self-deadlock.
        if digest(group.prompt) != group.requests[0].prompt_digest:
            raise ValueError("Inkling rollout context does not match its request")
        items, receipts = [], []
        for request, sequence in zip(group.requests, sequences, strict=True):
            context, receipt = _evidence(
                group, request, sequence, self._mask_truncated, self._vocab_size
            )
            receipts.append(receipt)
            solution = _solution(self._tokenizer, sequence["tokens"], self._thinking)
            extra = {
                "index": request.sample_index,
                "flash_rollout_identity": _identity(request),
                "flash_rollout_context": context.encode(),
            }
            items.append((solution, extra))
        with ThreadPoolExecutor(
            max_workers=len(items), thread_name_prefix="inkling-reward"
        ) as pool:
            rewards = list(pool.map(_score, items))
        _verify_for_backward(group, sequences, receipts, self._mask_truncated)
        return rewards
