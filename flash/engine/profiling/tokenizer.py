"""tokenizer loading shared by control-plane profiling and training workers."""

from __future__ import annotations

import threading

from flash.core.catalog import INKLING_ID, INKLING_REVISION
from flash.engine.support.huggingface import model_revision_kwargs

_TRANSFORMERS_IMPORT_LOCK = threading.Lock()


def inkling_revision(revision: str) -> str:
    if revision and revision != INKLING_REVISION:
        raise ValueError("Inkling requires the managed model revision")
    return INKLING_REVISION


def load_tokenizer(model_id: str, revision: str = "", *, trust_remote_code: bool = True):
    """load a tokenizer without importing worker runtime state."""
    # transformers resolves lazy exports outside python's module import lock. fastapi can prepare
    # multiple runs in worker threads, so serialize only the first symbol lookup rather than
    # serializing tokenizer downloads or retrying arbitrary import failures.
    if model_id == INKLING_ID:
        # The managed tokenizer is a standalone fast tokenizer. Do not probe the unregistered
        # loop architecture via AutoConfig or execute repository code, even on the worker.
        with _TRANSFORMERS_IMPORT_LOCK:
            from transformers import PreTrainedTokenizerFast

        return PreTrainedTokenizerFast.from_pretrained(
            model_id, revision=inkling_revision(revision), trust_remote_code=False
        )
    with _TRANSFORMERS_IMPORT_LOCK:
        from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        model_id,
        trust_remote_code=trust_remote_code,
        **model_revision_kwargs(revision),
    )


def load_control_plane_tokenizer(model_id: str, revision: str = ""):
    """load a tokenizer without executing model-repository python on the control plane."""
    return load_tokenizer(model_id, revision, trust_remote_code=False)
