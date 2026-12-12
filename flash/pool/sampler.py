"""Sampling backends: a colocated multi-LoRA vLLM engine, or serial HF generate as a fallback.

vLLM runs in its own EngineCore process on the same GPU with a fixed
``gpu_memory_utilization`` share; it is started before the trainer loads the base model so its
startup memory check sees the whole card. Each session's adapter version is written once to a
local directory (``PoolEngine.sampler_dir``) and loaded by vLLM under a fresh LoRA id; the
previous version is unloaded once no request still uses it. Requests of all sessions run
concurrently, so vLLM's continuous batching mixes adapters in one batch.
"""

from __future__ import annotations

import asyncio
import contextlib
import uuid


class VllmSampler:
    kind = "vllm"

    def __init__(
        self,
        model_id,
        revision,
        *,
        gpu_memory_utilization,
        max_loras,
        max_lora_rank,
        max_model_len,
        enforce_eager=False,
        quantization=None,
    ):
        self.args = {
            "model": model_id,
            "revision": revision,
            "tokenizer_revision": revision,
            "dtype": "bfloat16",
            "gpu_memory_utilization": gpu_memory_utilization,
            "max_model_len": max_model_len,
            "enable_lora": True,
            "max_loras": max_loras,
            "max_lora_rank": max_lora_rank,
            "max_cpu_loras": max_loras * 4,
            "enable_prefix_caching": True,
            "enforce_eager": enforce_eager,
            "quantization": quantization,
            "trust_remote_code": False,
        }
        self.engine = None
        self._users = {}  # lora id -> in-flight requests
        self._retired = {}  # lora id -> adapter directory to delete once unloaded

    async def start(self):
        import dataclasses

        from vllm import AsyncEngineArgs, AsyncLLMEngine

        names = {f.name for f in dataclasses.fields(AsyncEngineArgs)}
        args = {k: v for k, v in self.args.items() if k in names}
        # behavior logprobs must be those of the tempered distribution actually sampled.
        if "logprobs_mode" in names:
            args["logprobs_mode"] = "processed_logprobs"
        if "limit_mm_per_prompt" in names:
            args["limit_mm_per_prompt"] = {"image": 0, "video": 0}
        self.engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(**args))

    async def sample(self, job):
        """Run one sample request; returns per-sequence dicts and the cached prompt tokens."""
        from vllm import SamplingParams
        from vllm.lora.request import LoRARequest

        params = SamplingParams(
            n=job.num_samples,
            temperature=job.temperature,
            top_p=1.0,
            top_k=0 if _accepts_zero_top_k() else -1,
            max_tokens=job.max_tokens,
            seed=job.seed,
            logprobs=0,
            detokenize=False,
        )
        lora = LoRARequest(job.lora_name, job.lora_id, str(job.lora_path))
        self._users[job.lora_id] = self._users.get(job.lora_id, 0) + 1
        final = None
        try:
            async for output in self.engine.generate(
                {"prompt_token_ids": list(job.prompt)},
                params,
                request_id=uuid.uuid4().hex,
                lora_request=lora,
            ):
                final = output
        finally:
            self._users[job.lora_id] -= 1
            await self._collect()
        sequences = []
        for completion in sorted(final.outputs, key=lambda c: c.index):
            tokens = list(completion.token_ids)
            behavior = [
                float(step[token].logprob) if job.temperature else 0.0
                for step, token in zip(completion.logprobs or [], tokens, strict=False)
            ]
            sequences.append(
                {
                    "tokens": tokens,
                    "sampling_logprobs": behavior,
                    "finish_reason": "stop" if completion.finish_reason == "stop" else "length",
                }
            )
        return sequences, int(getattr(final, "num_cached_tokens", 0) or 0)

    async def retire(self, lora_id, path=None):
        """Unload an adapter version (and delete its files) once its requests finish."""
        self._retired[lora_id] = path
        await self._collect()

    async def _collect(self):
        import shutil

        for lora_id, path in list(self._retired.items()):
            if self._users.get(lora_id, 0) == 0:
                del self._retired[lora_id]
                self._users.pop(lora_id, None)
                # an adapter vLLM's own LRU already evicted fails to remove; that is fine.
                with contextlib.suppress(Exception):
                    await self.engine.remove_lora(lora_id)
                if path is not None:
                    shutil.rmtree(path, ignore_errors=True)

    async def close(self):
        if self.engine is not None:
            shutdown = getattr(self.engine, "shutdown", None)
            if shutdown is not None:
                result = shutdown()
                if asyncio.iscoroutine(result):
                    await result


class HfSampler:
    """Serial HF generate on the trainer's compute thread (no vLLM in this environment)."""

    kind = "hf"

    def __init__(self, engine, run_compute, ensure_resident):
        self.engine = engine
        self.run_compute = run_compute
        self.ensure_resident = ensure_resident

    async def start(self):
        return None

    async def sample(self, job):
        sequences = await self.run_compute(self._run, job)
        return sequences, 0

    def _run(self, job):
        # the tenant may have been paged out since the cycle that launched this job.
        self.ensure_resident(job.tenant)
        return self.engine.hf_sample(
            job.tenant, job.prompt, job.max_tokens, job.temperature, job.num_samples, job.seed
        )

    async def retire(self, lora_id, path=None):
        return None

    async def close(self):
        return None


def _accepts_zero_top_k():
    """vLLM >= 0.10 uses 0 (and accepts -1) to disable top-k; older builds need -1."""
    try:
        from vllm import SamplingParams

        SamplingParams(top_k=0)
        return True
    except Exception:
        return False
