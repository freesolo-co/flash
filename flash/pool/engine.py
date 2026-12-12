"""The pool's GPU compute: one frozen base model, many tenants' adapters, packed passes.

Every method here runs on the scheduler's single compute thread; nothing in this module is
thread-safe on its own. Forward and forward_backward requests of different tenants are packed
into one batch (right-padded, causal, so real positions never see padding) with a
:class:`~flash.pool.lora.Route` giving each tenant's rows its own adapter. Logprobs are taken
from the final hidden states chunk by chunk through the output projection, so a packed batch
never materializes a [rows, tokens, vocab] float tensor; under autograd each chunk is
checkpointed and recomputed in backward.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from flash.pool.lora import Route

LOGIT_CHUNK = 1024
WIDTH_BUCKET = 256


def bucket_width(length):
    """Pad a pass's width up to a multiple of ``WIDTH_BUCKET`` tokens.

    Qwen3.5's Gated DeltaNet kernels (fla Triton/TileLang) compile per sequence length: a new
    width cost ~90 s on an H100 the first time it was seen, which in a shared pool stalls every
    tenant. Bucketing bounds the distinct widths to max_tokens / 256; right padding is exact
    because the model is causal and padded positions are never scored.
    """
    return -(-length // WIDTH_BUCKET) * WIDTH_BUCKET


@dataclass
class Work:
    """One request's rows inside a packed pass, and where its results land."""

    tenant: object
    rows: list
    top_k: int = 0
    outputs: list = field(default_factory=list)
    loss: float = 0.0
    error: BaseException | None = None


class PoolEngine:
    def __init__(
        self,
        model,
        tokenizer,
        registry,
        *,
        model_id,
        revision,
        language_prefix,
        workdir,
        max_tokens=4096,
        max_batch=64,
        max_lora_rank=64,
        pack_tokens=16384,
    ):
        import torch

        from flash.custom.backend import _enable_checkpointing

        self.model = model
        self.tokenizer = tokenizer
        self.registry = registry
        self.model_id = model_id
        self.revision = revision
        self.language_prefix = language_prefix
        self.workdir = Path(workdir)
        self.max_tokens = max_tokens
        self.max_batch = max_batch
        self.max_lora_rank = max_lora_rank
        self.pack_tokens = pack_tokens
        model.requires_grad_(False)
        model.eval()
        self.checkpointing = _enable_checkpointing(model)
        self.decoder = _decoder(model)
        self.lm_head = model.get_output_embeddings()
        self.vocab_size = self.lm_head.weight.shape[0]
        self.device = self.lm_head.weight.device
        self.cuda = torch.cuda.is_available() and self.device.type == "cuda"
        # packed-pass counters: passes run, and those that mixed several tenants' adapters.
        self.passes = 0
        self.multi_tenant_passes = 0

    def info(self):
        return {"model": self.model_id, "model_revision": self.revision}

    def adapter_config(self, tenant):
        from flash.pool.checkpoints import adapter_config

        return adapter_config(
            self.model_id,
            self.revision,
            tenant.lora_rank,
            tenant.lora_alpha,
            list(self.registry.shapes),
            self.language_prefix,
        )

    # ---- packed passes -------------------------------------------------------------------

    def _batches(self, works):
        """Group consecutive rows into packs under the padded-token budget.

        Each pack is a list of (work, row) in input order; one work's rows may span packs.
        """
        packs, current, longest = [], [], 0
        for work in works:
            for row in work.rows:
                length = bucket_width(len(row.tokens) - 1)
                widest = max(longest, length)
                if current and (widest * (len(current) + 1) > self.pack_tokens):
                    packs.append(current)
                    current, widest = [], length
                current.append((work, row))
                longest = widest
        if current:
            packs.append(current)
        return packs

    def _run_pack(self, pack, *, grad):
        """One packed forward (and backward when ``grad``); returns per-entry results."""
        import torch

        width = bucket_width(max(len(row.tokens) - 1 for _, row in pack))
        ids = torch.full((len(pack), width), self._pad_id(), dtype=torch.long)
        for index, (_, row) in enumerate(pack):
            ids[index, : len(row.tokens) - 1] = torch.tensor(row.tokens[:-1])
        ids = ids.to(self.device)
        spans, start = [], 0
        for index in range(1, len(pack) + 1):
            if index == len(pack) or pack[index][0].tenant is not pack[start][0].tenant:
                spans.append((start, index, pack[start][0].tenant.adapter))
                start = index
        self.passes += 1
        self.multi_tenant_passes += len({id(work.tenant) for work, _ in pack}) > 1
        with self.registry.routed(Route(tuple(spans))):
            hidden = self.decoder(input_ids=ids, use_cache=False).last_hidden_state
            results, losses = [], []
            for index, (work, row) in enumerate(pack):
                logprobs, top = self._row_logprobs(hidden[index], row, work.top_k, grad=grad)
                results.append((logprobs, top))
                if grad:
                    weights = torch.tensor(
                        row.weights, device=logprobs.device, dtype=logprobs.dtype
                    )
                    losses.append(-(weights * logprobs).sum())
            if grad:
                finite = [loss for loss in losses if bool(torch.isfinite(loss))]
                if len(finite) != len(losses):
                    raise FloatingPointError("non-finite loss in a forward_backward request")
                torch.stack(finite).sum().backward()
        return results, [loss.detach().item() for loss in losses]

    def _row_logprobs(self, hidden, row, top_k, *, grad):
        import torch
        from torch.utils.checkpoint import checkpoint

        length = len(row.tokens) - 1
        positions = (
            torch.tensor(row.target_positions, device=hidden.device)
            if row.target_positions is not None
            else torch.arange(length, device=hidden.device)
        )
        next_tokens = torch.tensor(row.tokens[1:], device=hidden.device)[positions, None]
        targets = (
            torch.tensor(row.target_tokens, device=hidden.device)
            if row.target_tokens is not None
            else next_tokens
        )
        selected, top = [], []
        for start in range(0, len(positions), LOGIT_CHUNK):
            rows = hidden[positions[start : start + LOGIT_CHUNK]]
            chunk_targets = targets[start : start + LOGIT_CHUNK]
            if grad:
                selected.append(checkpoint(self._select, rows, chunk_targets, use_reentrant=False))
            else:
                logits = self.lm_head(rows).float()
                norm = torch.logsumexp(logits, dim=-1, keepdim=True)
                selected.append(logits.gather(-1, chunk_targets) - norm)
                if top_k:
                    values, indices = logits.topk(top_k, dim=-1)
                    top.append((values - norm, indices))
        logprobs = torch.cat(selected)
        if row.target_tokens is None:
            logprobs = logprobs.squeeze(-1)
        return logprobs, top

    def _select(self, rows, targets):
        import torch

        logits = self.lm_head(rows).float()
        return logits.gather(-1, targets) - torch.logsumexp(logits, dim=-1, keepdim=True)

    def _pad_id(self):
        pad = self.tokenizer.pad_token_id
        return pad if pad is not None else (self.tokenizer.eos_token_id or 0)

    def forward(self, works):
        """No-grad scoring for every work; per-work failures are isolated by the caller."""
        import torch

        with torch.no_grad():
            for pack in self._batches(works):
                results, _ = self._run_pack(pack, grad=False)
                for (work, _row), (logprobs, top) in zip(pack, results, strict=True):
                    output = {"logprobs": logprobs.float().cpu().tolist()}
                    if work.top_k:
                        output["top_logprobs"] = [
                            [{"token": t, "logprob": p} for t, p in zip(i, v, strict=True)]
                            for values, indices in top
                            for v, i in zip(values.tolist(), indices.tolist(), strict=True)
                        ]
                    work.outputs.append(output)
        return works

    def forward_backward(self, works):
        """Accumulate every work's gradients in packed passes.

        A failing pass restores every involved tenant's gradients to their state before this
        call and re-raises; the scheduler then retries the works one by one so only the
        culprit fails.
        """
        saved = {id(w.tenant): (w.tenant, _grads(w.tenant)) for w in works}
        self.model.train(self.checkpointing)
        try:
            for pack in self._batches(works):
                results, losses = self._run_pack(pack, grad=True)
                for (work, _row), (logprobs, _), loss in zip(pack, results, losses, strict=True):
                    work.outputs.append({"logprobs": logprobs.detach().float().cpu().tolist()})
                    work.loss += loss
        except BaseException:
            for tenant, grads in saved.values():
                _restore_grads(tenant, grads)
            raise
        finally:
            self.model.eval()
        return works

    # ---- per-tenant operations ------------------------------------------------------------

    def optim_step(self, tenant, learning_rate, max_grad_norm, algorithm_state=None):
        import torch

        parameters = tenant.parameters()
        for group in tenant.optimizer.param_groups:
            group["lr"] = learning_rate
        norm = torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm, error_if_nonfinite=True)
        tenant.optimizer.step()
        tenant.optimizer.zero_grad(set_to_none=True)
        if algorithm_state is not None:
            tenant.algorithm_state = algorithm_state
        accumulated, tenant.pending_backward = tenant.pending_backward, 0
        return {
            "metrics": {
                "grad_norm": norm.item(),
                "learning_rate": learning_rate,
                "accumulated_backward_calls": accumulated,
            }
        }

    def zero_grad(self, tenant):
        tenant.optimizer.zero_grad(set_to_none=True)
        tenant.pending_backward = 0
        return {}

    def encode(self, text):
        return {"tokens": self.tokenizer.encode(text, add_special_tokens=False)}

    def decode(self, tokens):
        return {"text": self.tokenizer.decode(tokens, skip_special_tokens=False)}

    def checkpoint_dir(self, tenant):
        return self.workdir / "checkpoints" / tenant.session_id

    def sampler_dir(self, tenant):
        return self.workdir / "sampler" / tenant.session_id / f"v{tenant.version}"

    def hf_sample(self, tenant, prompt, max_tokens, temperature, num_samples, seed):
        """Serial HF generate with the tenant's adapter (fallback when vLLM is unavailable)."""
        import torch
        from transformers import GenerationConfig

        eos = self.tokenizer.eos_token_id
        sequences = []
        with torch.no_grad(), torch.random.fork_rng(devices=[self.device] if self.cuda else []):
            torch.manual_seed(seed)
            for _ in range(num_samples):
                config = GenerationConfig(
                    max_new_tokens=max_tokens,
                    do_sample=temperature > 0,
                    temperature=temperature if temperature else 1.0,
                    top_k=0,
                    top_p=1.0,
                    eos_token_id=eos,
                    pad_token_id=self._pad_id(),
                    return_dict_in_generate=True,
                    output_scores=True,
                )
                ids = torch.tensor([prompt], device=self.device)
                with self.registry.routed(Route.single(tenant.adapter, 1)):
                    generated = self.model.generate(
                        input_ids=ids, attention_mask=torch.ones_like(ids), generation_config=config
                    )
                completion = generated.sequences[0].tolist()[len(prompt) :]
                behavior = [
                    torch.log_softmax(scores[0].float(), dim=-1)[token].item()
                    if temperature
                    else 0.0
                    for scores, token in zip(generated.scores, completion, strict=True)
                ]
                sequences.append(
                    {
                        "tokens": completion,
                        "sampling_logprobs": behavior,
                        "finish_reason": "stop"
                        if completion and completion[-1] == eos
                        else "length",
                        "cached_tokens": 0,
                    }
                )
        return sequences


def _decoder(model):
    """The module returning final-normed hidden states (no LM head)."""
    inner = getattr(model, "model", None)
    if inner is None or not callable(inner):
        raise ValueError("model has no decoder (.model) to run without its LM head")
    return inner


def _grads(tenant):
    return [None if p.grad is None else p.grad.clone() for p in tenant.parameters()]


def _restore_grads(tenant, grads):
    for parameter, grad in zip(tenant.parameters(), grads, strict=True):
        parameter.grad = grad
