"""Single-slot, buffered native Inkling serving. Never import vLLM or construct a second base."""

import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

from flash.core.inkling import INKLING_ID, INKLING_MAX_CONTEXT, INKLING_REVISION
from flash.serve.contract.provenance import record_key
from flash.serving.src.engine.generation import _payload
from flash.serving.src.engine.inkling_config import validate_request
from flash.serving.src.engine.lora_engine import _LoraEngineImpl
from flash.serving.src.io.schemas import AdapterRecord


def _load_native(snapshot):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import PreTrainedTokenizerFast

    from flash.engine.worker.train.sft.child.inkling_model import load_model
    from flash.serving.lambda_cloud.config import GPU_MEMORY_GIB, gpu_matches

    if (
        torch.cuda.device_count() != 1
        or not gpu_matches("H100", torch.cuda.get_device_name(0))
        or torch.cuda.get_device_properties(0).total_memory < GPU_MEMORY_GIB["H100"] * 2**30
    ):
        raise RuntimeError("Inkling requires a single 80 GB H100")
    path = snapshot or snapshot_download(
        INKLING_ID,
        revision=INKLING_REVISION,
        allow_patterns=["*.json", "*.safetensors", "chat_template.jinja"],
    )
    tokenizer = PreTrainedTokenizerFast.from_pretrained(path, local_files_only=True)
    model = load_model({"model_path": path, "lora_rank": 64, "lora_alpha": 64})
    model.get_base_model().activation_checkpointing_disable()
    return model.eval().requires_grad_(False), tokenizer


def _install(model, directory, rank):
    """Fill one fixed-width slot from authenticated standard PEFT factors, never executable configs."""
    import torch
    from peft import get_peft_model_state_dict
    from safetensors import SafetensorError
    from safetensors.torch import load_file

    from flash.engine.worker.verl.checkpoints import _inkling_adapter_config

    cfg = _inkling_adapter_config(str(directory), INKLING_REVISION)
    alpha = cfg.get("lora_alpha")
    # Publication normalizes PEFT's explicit list to all-linear. In either case the
    # resident slot, not the uploaded config, defines the exact tensor inventory below.
    targets = cfg.get("target_modules")
    explicit = (
        isinstance(targets, list)
        and all(isinstance(name, str) for name in targets)
        and set(targets) == model.peft_config["default"].target_modules
    )
    if (
        cfg.get("r") != rank
        or not 1 <= rank <= 64
        or type(alpha) not in (int, float)
        or not 0 < alpha <= 2**31
        or (targets != "all-linear" and not explicit)
    ):
        raise ValueError("Invalid Inkling adapter metadata")
    try:
        factors = load_file(str(directory / "adapter_model.safetensors"))
    except SafetensorError as exc:
        raise ValueError("Invalid Inkling adapter file") from exc
    slot = get_peft_model_state_dict(model, save_embedding_layers=False)
    if factors.keys() != slot.keys():
        raise ValueError("Invalid Inkling adapter tensor inventory")
    # PEFT state dict tensors are detached views of the resident parameters. Never reuse an
    # incompletely written slot: every adapter generation has to pass through this full install.
    with torch.no_grad():
        for name, dest in slot.items():
            source = factors[name]
            axis = 0 if name.endswith(".lora_A.weight") else 1
            view = dest.narrow(axis, 0, rank)
            if (
                source.shape != view.shape
                or source.dtype not in (torch.float32, torch.float16, torch.bfloat16)
                or not torch.isfinite(source).all()
            ):
                raise ValueError("Invalid Inkling adapter factors")
            dest.zero_()
            view.copy_(source)
        for module in model.modules():
            if hasattr(module, "lora_A"):
                module.scaling["default"] = alpha / rank


def _parse(tokenizer, ids, *, chat):
    """Only explicit native text spans are answers in chat, even at effort zero or mid-thought EOS."""
    marker = tokenizer.convert_tokens_to_ids
    role = marker("<|message_model|>")
    end = marker("<|end_message|>")
    thinking = marker("<|content_thinking|>")
    text = marker("<|content_text|>")
    final, thought = [], []
    active = None if chat else final
    special = set(tokenizer.all_special_ids)
    for token in ids:
        if token == tokenizer.eos_token_id:
            break
        if token in (role, end):
            active = None
        elif token == thinking:
            active = thought
        elif token == text:
            active = final
        elif token in special:
            active = None
        elif active is not None:
            active.append(token)
    return tokenizer.decode(final), tokenizer.decode(thought) if thought else None, len(thought)


def _generate_native(model, tokenizer, payload, thinking, path, rank, cancel):
    import torch
    from transformers import GenerationConfig, StoppingCriteriaList

    if payload.messages:
        prompt = tokenizer.apply_chat_template(
            payload.messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=False,
            reasoning_effort="high" if thinking else "none",
        )
    else:
        prompt = tokenizer.encode(payload.prompt, add_special_tokens=False)
    if not prompt or len(prompt) + payload.max_tokens > INKLING_MAX_CONTEXT:
        raise ValueError(
            f"Inkling requires a nonempty prompt and at most {INKLING_MAX_CONTEXT} total tokens"
        )
    if path is not None:
        _install(model, path, rank)
    inputs = torch.tensor([prompt], device=model.device)
    sampling = (
        {"temperature": payload.temperature, "top_p": payload.top_p, "top_k": 0}
        if payload.temperature
        else {}
    )
    config = GenerationConfig(
        max_new_tokens=payload.max_tokens,
        do_sample=bool(payload.temperature),
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        **sampling,
    )
    with (
        torch.inference_mode(),
        model.disable_adapter() if path is None else nullcontext(),
        torch.random.fork_rng(enabled=payload.seed is not None),
    ):
        if payload.seed is not None:
            torch.manual_seed(payload.seed)
        if cancel.is_set():
            raise TimeoutError("Inkling generation aborted")
        output = model.generate(
            input_ids=inputs,
            attention_mask=torch.ones_like(inputs),
            generation_config=config,
            stopping_criteria=StoppingCriteriaList([lambda *_args, **_kwargs: cancel.is_set()]),
        )
        if cancel.is_set():
            raise TimeoutError("Inkling generation aborted")
        ids = output[0, len(prompt) :].tolist()
    text, reasoning, count = _parse(tokenizer, ids, chat=bool(payload.messages))
    choice = {
        "index": 0,
        "text": text,
        "reasoning_content": reasoning,
        "finish_reason": "stop" if ids[-1] == tokenizer.eos_token_id else "length",
        "token_ids": ids,
    }
    return prompt, choice, count


class InklingWorker(_LoraEngineImpl):
    base_model = INKLING_ID

    def __init__(self, snapshot=None):
        self.snapshot = snapshot
        self.engine = self  # private worker lease/abort interface
        self._cancel = {}
        # A cancelled asyncio caller cannot release the slot while generate is still running.
        self._lane = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inkling")

    async def _run(self, fn, *args):
        return await asyncio.get_running_loop().run_in_executor(self._lane, fn, *args)

    async def _load(self):
        self._init_replica_state()
        self.model, self.tokenizer = await self._run(_load_native, self.snapshot)

    async def _shutdown(self):
        for event in self._cancel.values():
            event.set()
        await asyncio.to_thread(self._lane.shutdown, cancel_futures=True)
        self.model = None

    def _health(self):
        return {
            "ok": self.model is not None,
            "base_model": self.base_model,
            "revision": INKLING_REVISION,
            "configured_gpu": "H100",
            "max_model_len": INKLING_MAX_CONTEXT,
            "max_loras": 1,
            "max_num_seqs": 1,
            "max_lora_rank": 64,
        }

    async def abort(self, generation_id):
        if event := self._cancel.get(generation_id):
            event.set()

    @staticmethod
    def _record(data):
        record = AdapterRecord.model_validate(data)
        if (
            record.base_model != INKLING_ID
            or record.status != "ready"
            or record.structured_outputs
            or (record.serve_base_model and record.model_id != INKLING_ID)
            or (
                not record.serve_base_model
                and (
                    record.lora_rank > 64
                    or record.artifact_fingerprint != record.immutable_fingerprint()
                )
            )
        ):
            raise ValueError("Invalid Inkling model binding")
        return record

    async def _register(self, record_dict, deployment_generation=None):
        self._record(record_dict)
        return await super()._register(record_dict, deployment_generation)

    async def _add_lora_locked(self, record, path):
        await self._run(_install, self.model, path, record.lora_rank)

    async def _evict_loaded_lora(self, adapter_key):
        # No reusable adapter handles. Base disables the slot; each LoRA call fully rewrites it.
        pass

    async def _resolve(self, record):
        if record.serve_base_model:
            return None
        key = record_key(record)
        async with await self._adapter_lock(key):
            self.registry.upsert(record)
            current = self.registry.get(*key)
            if (
                not current
                or current.status != "ready"
                or current.immutable_fingerprint() != record.immutable_fingerprint()
            ):
                raise ValueError("Stale Inkling checkpoint binding")
            return await self._ensure_adapter_local_locked(record)

    async def _generate(self, data, forwarded, expected_checkpoint, generation_id):
        payload, openai = _payload(data)
        validate_request(payload)
        record = self._record(forwarded)
        if record.model_id != payload.model_id:
            raise ValueError("Mismatched Inkling model binding")
        checkpoint = self._enforce_expected_checkpoint(record, expected_checkpoint)
        thinking = self._thinking_default(record, payload)
        self._note_input()
        capacity = self._admit_generation()
        cancel = self._cancel[generation_id] = threading.Event()
        try:
            path = await self._resolve(record)
            start = time.monotonic()
            prompt, choice, count = await self._run(
                _generate_native,
                self.model,
                self.tokenizer,
                payload,
                thinking,
                path,
                record.lora_rank,
                cancel,
            )
            self._note_generation_succeeded()
            ids = choice["token_ids"]
            return {
                "ok": True,
                "model_id": payload.model_id,
                "request_id": generation_id,
                "checkpoint": checkpoint,
                "thinking": thinking,
                "reasoning_tokens": count,
                "text": choice["text"],
                "finish_reason": choice["finish_reason"],
                "token_ids": ids,
                **({"choices": [choice]} if openai else {}),
                **({"lora_request_adapter": record.model_id} if path is not None else {}),
                "prompt_tokens": len(prompt),
                "prompt_token_ids": prompt,
                "completion_tokens": len(ids),
                "completion_token_ids": ids,
                "cached_tokens": 0,
                "cached_tokens_reported": True,
                "inference_time_seconds": time.monotonic() - start,
                "engine_replica_id": self._replica_id,
                **capacity,
            }
        finally:
            cancel.set()
            self._cancel.pop(generation_id, None)
            self._release_generation()
