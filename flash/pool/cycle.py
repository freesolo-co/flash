"""One clock cycle's GPU work, run on the scheduler's single compute thread.

A cycle receives, per session, a *segment* of that session's queued requests in seq order:
zero or more weight-preserving requests (forward, forward_backward, zero_grad, encode, decode),
then either one weight-changing *terminator* (optim_step, save_checkpoint, load_checkpoint,
close) or a run of sample requests. Within a segment every request sees the same weights, so

1. the weight-preserving requests run in rounds -- round k holds each session's k-th one --
   which keeps each session's order while packing all sessions' forward_backward (and forward)
   rows of a round into shared multi-LoRA passes;
2. then each session's terminator runs, or its samples are prepared for the sampler.

Every request fails alone: validation errors, a bad batch, or an out-of-memory pass (the pass
is retried one request at a time, with gradients restored, so only the culprit fails).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from flash.custom.types import Datum
from flash.custom.validation import validate_operation
from flash.pool.engine import Work
from flash.pool.usage import empty_usage

TERMINATORS = frozenset({"optim_step", "save_checkpoint", "load_checkpoint", "close"})
FINALIZE = "_finalize_sample"


@dataclass
class Outcome:
    request: object
    result: dict | None = None
    error: str | None = None
    usage: dict = field(default_factory=empty_usage)
    publish: object = None  # (directory, name) to upload before completing


@dataclass
class SampleJob:
    request: object
    tenant: object
    prompt: list
    max_tokens: int
    temperature: float
    num_samples: int
    seed: int
    lora_id: int | None = None
    lora_name: str | None = None
    lora_path: Path | None = None


@dataclass
class CycleResult:
    outcomes: list = field(default_factory=list)
    samples: list = field(default_factory=list)
    retired: list = field(default_factory=list)  # (lora_id, path) superseded sampler versions
    deferred: list = field(default_factory=list)  # sessions without GPU room this cycle
    executed: dict = field(default_factory=dict)  # session_id -> requests consumed


class TenantView:
    """What flash.custom.validation reads from a backend, for one tenant."""

    def __init__(self, engine, tenant):
        self.vocab_size = engine.vocab_size
        self.max_tokens = engine.max_tokens
        self.max_batch = engine.max_batch
        self.pending_backward = tenant.pending_backward
        self.checkpoint_dir = engine.checkpoint_dir(tenant)
        self.checkpoints = None


def split_segment(requests):
    """(weight-preserving prefix, tail): tail is one terminator or a run of samples."""
    body = []
    for index, request in enumerate(requests):
        if request.operation in TERMINATORS:
            return body, [request]
        if request.operation == "sample":
            tail = []
            for later in requests[index:]:
                if later.operation != "sample":
                    break
                tail.append(later)
            return body, tail
        body.append(request)
    return body, []


def _error_text(error):
    from flash._internal.diagnostics import sanitize_diagnostic

    if isinstance(error, ValueError):
        return str(error)[:2000]
    return sanitize_diagnostic(error, limit=2000)


def _status(session):
    tenant = session.tenant
    return {
        "session_id": tenant.session_id,
        "step": tenant.step,
        "model_version": tenant.version,
        "pending_backward": tenant.pending_backward,
    }


def run_cycle(scheduler, plan):
    """Execute ``plan`` ([(session, [requests])]) and return a :class:`CycleResult`."""
    engine, result = scheduler.engine, CycleResult()
    tenants = [s.tenant for s, _ in plan]
    admitted = {id(t) for t in scheduler.pager.admit(tenants, scheduler.all_tenants())}
    segments = []
    for session, requests in plan:
        if id(session.tenant) not in admitted:
            result.deferred.append(session)
            continue
        session.tenant.last_used = time.monotonic()
        body, tail = split_segment(requests)
        segments.append((session, body, tail))
        result.executed[session.session_id] = body + tail
    rounds = max((len(body) for _, body, _ in segments), default=0)
    for k in range(rounds):
        _run_round(engine, [(s, body[k]) for s, body, _ in segments if k < len(body)], result)
    for session, _, tail in segments:
        for request in tail:
            if request.operation == "sample":
                _prepare_sample(scheduler, session, request, result)
            else:
                result.outcomes.append(_terminator(engine, session, request))
    return result


def _validated(engine, session, request):
    if session.tenant.closed:
        raise ValueError("session is closed; no further operations are allowed")
    return validate_operation(
        TenantView(engine, session.tenant), request.operation, request.arguments
    )


def _run_round(engine, entries, result):
    backward, scoring = [], []
    for session, request in entries:
        try:
            if request.operation == FINALIZE:
                rows = [
                    Datum(
                        request.prompt + seq["tokens"],
                        target_positions=list(
                            range(
                                len(request.prompt) - 1,
                                len(request.prompt) + len(seq["tokens"]) - 1,
                            )
                        ),
                    )
                    for seq in request.sequences
                ]
                scoring.append((session, request, Work(session.tenant, rows)))
                continue
            args = _validated(engine, session, request)
            if request.operation == "forward_backward":
                work = Work(session.tenant, args["data"])
                backward.append((session, request, work, args.get("metrics", {})))
            elif request.operation == "forward":
                scoring.append(
                    (session, request, Work(session.tenant, args["data"], args["top_k"]))
                )
            else:
                output = getattr(engine, request.operation)(
                    *([session.tenant] if request.operation == "zero_grad" else []), **args
                )
                result.outcomes.append(Outcome(request, {**output, **_status(session)}))
        except Exception as error:
            result.outcomes.append(Outcome(request, error=_error_text(error)))
    _packed(engine.forward, [w for _, _, w in scoring])
    for session, request, work in scoring:
        result.outcomes.append(_scored(engine, session, request, work))
    _packed(engine.forward_backward, [w for _, _, w, _ in backward])
    for session, request, work, metrics in backward:
        if work.error is not None:
            result.outcomes.append(Outcome(request, error=_error_text(work.error)))
            continue
        session.tenant.pending_backward += 1
        usage = empty_usage()
        usage["train_tokens"] = sum(len(row.tokens) for row in work.rows)
        output = {"outputs": work.outputs, "metrics": {**metrics, "surrogate_loss": work.loss}}
        result.outcomes.append(Outcome(request, {**output, **_status(session)}, usage=usage))


def _scored(engine, session, request, work):
    if work.error is not None:
        # a finalize failure still bills the sampling that already happened.
        usage = request.usage if request.operation == FINALIZE else empty_usage()
        return Outcome(request, error=_error_text(work.error), usage=usage)
    if request.operation == FINALIZE:
        sequences = [
            {
                "tokens": seq["tokens"],
                "text": engine.tokenizer.decode(seq["tokens"], skip_special_tokens=False),
                "logprobs": output["logprobs"],
                "sampling_logprobs": seq["sampling_logprobs"],
                "finish_reason": seq["finish_reason"],
            }
            for seq, output in zip(request.sequences, work.outputs, strict=True)
        ]
        return Outcome(request, {"sequences": sequences, **_status(session)}, usage=request.usage)
    usage = empty_usage()
    usage["prefill_tokens"] = sum(len(row.tokens) for row in work.rows)
    return Outcome(request, {"outputs": work.outputs, **_status(session)}, usage=usage)


def _packed(run, works):
    """Run works in shared passes; on failure retry one by one so only culprits fail."""
    if not works:
        return
    try:
        run(works)
        return
    except Exception as error:
        _release_cuda()
        if len(works) == 1:
            works[0].error = error
            return
    for work in works:
        work.outputs, work.loss = [], 0.0
        try:
            run([work])
        except Exception as error:
            _release_cuda()
            work.outputs, work.error = [], error


def _release_cuda():
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _terminator(engine, session, request):
    from flash.pool import checkpoints

    tenant = session.tenant
    try:
        args = _validated(engine, session, request)
        operation = request.operation
        if operation == "optim_step":
            output = engine.optim_step(tenant, **args)
            tenant.step += 1
            tenant.version += 1
        elif operation == "save_checkpoint":
            directory = engine.checkpoint_dir(tenant) / args["name"]
            metadata = {
                "session_id": tenant.session_id,
                "org_id": tenant.org_id,
                "step": tenant.step,
                "model_version": tenant.version,
                "name": args["name"],
            }
            saved = checkpoints.save(
                engine,
                tenant,
                directory,
                metadata=metadata,
                algorithm_state=args.get("algorithm_state"),
            )
            outcome = Outcome(request, {"checkpoint": saved, **_status(session)})
            outcome.publish = (directory, args["name"])
            return outcome
        elif operation == "load_checkpoint":
            metadata = checkpoints.restore(
                engine, tenant, engine.checkpoint_dir(tenant) / args["name"]
            )
            tenant.version += 1
            output = {"checkpoint": metadata, "algorithm_state": tenant.algorithm_state}
        else:  # close
            engine.zero_grad(tenant)
            tenant.closed = True
            output = {}
        return Outcome(request, {**output, **_status(session)})
    except Exception as error:
        return Outcome(request, error=_error_text(error))


def _prepare_sample(scheduler, session, request, result):
    import torch

    engine, tenant = scheduler.engine, session.tenant
    try:
        args = _validated(engine, session, request)
        if "vision" in args:
            raise ValueError("pool sampling is text-only")
        seed = int(torch.randint(0, 2**62, (1,), generator=tenant.generator).item())
        job = SampleJob(
            request,
            tenant,
            args["prompt"],
            args["max_tokens"],
            args["temperature"],
            args["num_samples"],
            seed,
        )
        if scheduler.sampler.kind == "vllm":
            _export_for_sampler(scheduler, tenant, result)
            job.lora_id = tenant.sampler_lora_id
            job.lora_name = f"{tenant.session_id}-v{tenant.version}"
            job.lora_path = engine.sampler_dir(tenant)
        result.samples.append(job)
    except Exception as error:
        result.outcomes.append(Outcome(request, error=_error_text(error)))


def _export_for_sampler(scheduler, tenant, result):
    """Write the tenant's current adapter version once and give it a fresh vLLM LoRA id."""
    import torch

    from flash.pool.checkpoints import write_adapter

    if tenant.sampler_version == tenant.version and tenant.sampler_lora_id is not None:
        return
    engine = scheduler.engine
    if tenant.sampler_lora_id is not None:
        previous = engine.sampler_dir(tenant).parent / f"v{tenant.sampler_version}"
        result.retired.append((tenant.sampler_lora_id, previous))
    write_adapter(engine.sampler_dir(tenant), tenant, engine.adapter_config(tenant), torch.bfloat16)
    tenant.sampler_lora_id = scheduler.next_lora_id()
    tenant.sampler_version = tenant.version
