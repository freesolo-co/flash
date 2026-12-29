"""Synchronous Inkling GRPO: one resident policy, one fresh group per update."""

import math

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import GenerationConfig


def _sample(model, tokenizer, ids, config):
    result = model.generate(
        input_ids=ids, attention_mask=torch.ones_like(ids), generation_config=config
    )
    tokens = result.sequences[0, ids.shape[1] :].tolist()
    # The cached BF16 decode can differ materially from a full-sequence rescore.
    # Use the distribution that actually sampled each action, including temperature.
    behavior = torch.stack(
        [
            # Clone the scalar: holding a view would retain another full vocabulary per step.
            F.log_softmax(scores[0].float(), dim=-1)[token].clone()
            for scores, token in zip(result.scores, tokens, strict=True)
        ]
    ).tolist()
    if not all(math.isfinite(value) for value in behavior):
        raise FloatingPointError("non-finite Inkling sampling logprob")
    return {
        "tokens": tokens,
        "sampling_logprobs": behavior,
        "text": tokenizer.decode(tokens, skip_special_tokens=False),
        "finish_reason": "stop" if tokens[-1] == tokenizer.eos_token_id else "length",
    }


@torch.no_grad()
def sample_group(model, tokenizer, prompt, *, group_size, max_completion, temperature):
    config = GenerationConfig(
        max_new_tokens=max_completion,
        do_sample=True,
        temperature=float(temperature),
        top_k=0,
        top_p=1.0,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        return_dict_in_generate=True,
        output_scores=True,
        use_cache=True,
    )
    ids = torch.tensor([prompt], device=model.device)
    model.eval()
    try:
        # Release the cache and vocab-sized score tensors between samples.
        return [_sample(model, tokenizer, ids, config) for _ in range(group_size)]
    finally:
        model.train()


def _scores(base, hidden, labels, temperature):
    logits = base.logit_softcap(base.lm_head(hidden).float())
    return -F.cross_entropy(logits / temperature, labels, reduction="none")


def action_logprobs(model, prompt, response, temperature, *, chunk_size=128):
    """Differentiate only response predictors; avoid a dense sequence x vocab graph."""
    base = model.get_base_model()
    ids = torch.tensor([prompt + response], device=model.device)
    hidden = base.model(input_ids=ids[:, :-1], use_cache=False).last_hidden_state
    predictors = hidden[0, len(prompt) - 1 :].split(chunk_size)
    labels = ids[0, len(prompt) :].split(chunk_size)
    return torch.cat(
        [
            checkpoint(
                _scores,
                base,
                states,
                targets,
                temperature,
                use_reentrant=False,
                preserve_rng_state=False,
            )
            for states, targets in zip(predictors, labels, strict=True)
        ]
    )


def _vanilla(current, behavior, advantage):
    """verl vanilla PPO, including the negative-advantage dual clip."""
    ratio = (current - behavior).clamp(-20.0, 20.0).exp()
    loss = torch.maximum(-advantage * ratio, -advantage * ratio.clamp(0.8, 1.2))
    if advantage < 0:
        loss = loss.clamp_max(-3.0 * advantage)
    return loss.sum()


def backward_group(model, prompt, group, rewards, *, temperature, mask_truncated, fixed_horizon):
    """Center without std scaling. Mask actions, not group members or the batch divisor."""
    scores = torch.tensor(rewards, dtype=torch.float32)
    if scores.shape != (len(group),) or not scores.isfinite().all():
        raise ValueError("expected one finite reward per Inkling rollout")
    valid = [not mask_truncated or row["finish_reason"] != "length" for row in group]
    if not any(valid):
        raise RuntimeError(
            "no trainable response tokens remain: every rollout was truncated; increase "
            "train.max_completion_tokens or set train.mask_truncated_completions=false"
        )
    advantages = scores - scores.mean()
    # The FP32 mean of eight identical 0.7 rewards can leave a nonzero residue.
    if scores.min() == scores.max():
        advantages.zero_()
    advantages[~torch.tensor(valid)] = 0
    lengths = [len(row["tokens"]) for row in group]
    divisor = len(group) * (fixed_horizon or max(lengths))
    total = 0.0
    for row, advantage in zip(group, advantages.tolist(), strict=True):
        if not advantage:
            continue
        current = action_logprobs(model, prompt, row["tokens"], temperature)
        old = current.new_tensor(row["sampling_logprobs"])
        if old.shape != current.shape:
            raise ValueError("Inkling sampling logprobs do not align with response tokens")
        loss = _vanilla(current, old, advantage) / divisor
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite Inkling GRPO loss")
        loss.backward()
        total += loss.item()
    inert = float(not advantages.any())
    return {
        "actor/pg_loss": total,
        "critic/rewards/mean": scores.mean().item(),
        "critic/advantages/min": advantages.min().item(),
        "critic/advantages/max": advantages.max().item(),
        "response_length/mean": sum(lengths) / len(group),
        "response_length/clip_ratio": sum(row["finish_reason"] == "length" for row in group)
        / len(group),
        "flash/zero_adv_frac": inert,
        "flash/update_skipped": inert,
    }
