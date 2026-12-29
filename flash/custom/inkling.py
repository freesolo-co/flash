"""Managed Inkling custom jobs use the native worker stack and the shared session protocol."""

import os
import sys
import tempfile

from flash.core.catalog import INKLING_ID, INKLING_MAX_CONTEXT, INKLING_REVISION


def ensure_runtime(context):
    """Replace the worker before CUDA setup, retaining its PID, attempt, deadline and secrets."""
    from flash.engine.worker.io.heartbeat import liveness_heartbeat
    from flash.engine.worker.train.sft.setup.inkling import provision_inkling_runtime

    if getattr(context.config.spec, "model", None) != INKLING_ID:
        return
    # Do not try to swap an already-imported Transformers or PEFT in place. The managed
    # bootstrap supplies the worker source on PYTHONPATH and all configuration via env.
    marker = "_FLASH_INKLING_CUSTOM_PYTHON"
    if marker in os.environ:
        if os.environ[marker] != sys.executable:
            raise RuntimeError("Inkling custom worker interpreter mismatch")
        return
    with liveness_heartbeat("custom_model_load", context=context):
        workdir = tempfile.mkdtemp(prefix="flash-inkling-custom-")
        python, _ = provision_inkling_runtime(sys.executable, workdir, worker=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os.execve(python, [python, "-m", "flash.engine.worker"], {**os.environ, marker: python})


def load_native(*, revision, gpu_count, rank, alpha, max_tokens, init_adapter):
    if (
        revision != INKLING_REVISION
        or not all(type(value) is int for value in (gpu_count, rank, alpha, max_tokens))
        or gpu_count != 1
        or alpha < 1
        or not 1 <= rank <= 64
        or not 2 <= max_tokens <= INKLING_MAX_CONTEXT
    ):
        raise ValueError(
            "Inkling custom requires a pinned, single-GPU model, rank ≤64 and context ≤2048"
        )

    from transformers import PreTrainedTokenizerFast

    from flash.engine.worker.train.entry.sft_train import _cached_model_path
    from flash.engine.worker.train.sft.child.inkling_model import load_delta, load_model
    from flash.engine.worker.verl.checkpoints import _inkling_adapter_config

    if init_adapter:
        config = _inkling_adapter_config(init_adapter, revision)
        if config.get("r") != rank or config.get("lora_alpha") != alpha:
            raise ValueError("Inkling custom adapter rank or alpha differs from the requested LoRA")
    path = _cached_model_path(INKLING_ID, revision)
    tokenizer = PreTrainedTokenizerFast.from_pretrained(path, local_files_only=True)
    model = load_model({"model_path": path, "lora_rank": rank, "lora_alpha": alpha})
    # A replacement VM resolves a different local snapshot path. Only canonical IDs belong
    # in session status and durable metadata, including when restoring optimizer state.
    model.config._name_or_path = INKLING_ID
    model.config._commit_hash = revision
    if init_adapter:
        load_delta(model, init_adapter)
    return model, tokenizer
