"""Single-card Inkling qualification. Run in the Inkling overlay with a local pinned snapshot.

PYTHONPATH=. python scripts/smoke_inkling.py /path/to/snapshot
No network or provisioning. Tests real grouped dispatch, native loss and all adapter
 gradients, the maximum supported row and rank, and optimizer recovery.
"""

import os
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from peft import get_peft_model_state_dict
from transformers import PreTrainedTokenizerFast
from transformers.integrations import moe

from flash.core.catalog import INKLING_MAX_CONTEXT
from flash.engine.worker.train.sft.child.inkling import train
from flash.engine.worker.train.sft.child.inkling_model import load_model, masked_loss


def compare(model, ids, positions):
    params = [p for p in model.parameters() if p.requires_grad]
    assert len(params) == 312 * 2
    model.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    logits = model(input_ids=ids, use_cache=False).logits
    native = torch.nn.functional.cross_entropy(logits[0, positions - 1], ids[0, positions])
    native.backward()
    torch.cuda.synchronize()
    print(
        "native",
        native.item(),
        time.monotonic() - start,
        "peak GiB",
        torch.cuda.max_memory_allocated() / 2**30,
    )
    reference = [p.grad.detach().clone() for p in params]
    del logits
    model.zero_grad(set_to_none=True)
    original = moe._can_use_grouped_mm
    decisions = []

    def record(*args, **kwargs):
        result = original(*args, **kwargs)
        decisions.append(result)
        return result

    with patch.object(moe, "_can_use_grouped_mm", new=record):
        actual = masked_loss(model, ids, positions)
        actual.backward()
    print("grouped matmuls", sum(decisions), "of", len(decisions))
    assert decisions
    assert all(decisions)
    torch.testing.assert_close(actual, native, rtol=1e-5, atol=1e-5)
    diff = torch.stack(
        [(p.grad - r).float().square().sum() for p, r in zip(params, reference, strict=True)]
    ).sum()
    norm = torch.stack([r.float().square().sum() for r in reference]).sum()
    relative = (diff / norm).sqrt().item()
    print("masked", actual.item(), "relative gradient L2 error", relative)
    assert relative < 0.005
    model.zero_grad(set_to_none=True)


def benchmark(model, ids, positions):
    for size in (128, 64, 256, 128, 256, 64):
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        loss = masked_loss(model, ids, positions, chunk_size=size)
        loss.backward()
        torch.cuda.synchronize()
        print(
            "chunk",
            size,
            "seconds",
            time.monotonic() - start,
            "peak GiB",
            torch.cuda.max_memory_allocated() / 2**30,
            "loss",
            loss.item(),
        )
        if size == 128:
            reference = loss.detach()
        torch.testing.assert_close(loss, reference, rtol=1e-5, atol=1e-5)
    model.zero_grad(set_to_none=True)


def recovery(model, row, root):
    pq.write_table(pa.Table.from_pylist([row]), root / "data.parquet")
    opts = SimpleNamespace(
        train_files=str(root / "data.parquet"),
        total_steps=2,
        resume_step=0,
        loop_epochs=2,
        save_at_steps=[1],
        lr=1e-4,
        warmup_ratio=0.1,
        local_dir=root,
        readiness_path=root / "ready",
        checkpoint_published_dir=root,
        max_length=INKLING_MAX_CONTEXT,
        lora_adapter_path=None,
    )
    torch.cuda.reset_peak_memory_stats()
    train(opts, model)
    print(
        "training peak GiB",
        torch.cuda.max_memory_allocated() / 2**30,
        "reserved GiB",
        torch.cuda.max_memory_reserved() / 2**30,
    )
    expected = {
        k: v.detach().cpu().clone()
        for k, v in get_peft_model_state_dict(model, save_embedding_layers=False).items()
    }
    assert any(v.count_nonzero() for k, v in expected.items() if "lora_B" in k)
    (root / "global_step_2").rename(root / "reference")
    opts.resume_step = 1
    train(opts, model)
    values = get_peft_model_state_dict(model, save_embedding_layers=False)
    assert values.keys() == expected.keys()
    errors = [(v.cpu() - expected[k]).abs().max().item() for k, v in values.items()]
    print("resume maximum absolute error", max(errors))
    for k, v in values.items():
        torch.testing.assert_close(v.cpu(), expected[k], rtol=1e-4, atol=1e-6)


def main(snapshot):
    assert torch.cuda.device_count() == 1
    print(torch.cuda.get_device_name(), torch.__version__)
    torch.manual_seed(42)
    tokenizer = PreTrainedTokenizerFast.from_pretrained(snapshot, local_files_only=True)
    messages = [
        {"role": "user", "content": "What is two plus two?"},
        {"role": "assistant", "content": "Four. " * 2048},
    ]
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        reasoning_effort="none",
        return_dict=True,
        return_assistant_tokens_mask=True,
    )
    ids = rendered["input_ids"][:INKLING_MAX_CONTEXT]
    mask = rendered["assistant_masks"][: len(ids)]
    assert len(ids) == INKLING_MAX_CONTEXT
    assert sum(mask) > 1900
    x = torch.tensor([ids], device="cuda")
    positions = torch.tensor([i for i, b in enumerate(mask) if i and b], device="cuda")
    model = load_model({"model_path": snapshot, "lora_rank": 64, "lora_alpha": 128})
    print(
        "loaded GiB",
        torch.cuda.memory_allocated() / 2**30,
        "peak GiB",
        torch.cuda.max_memory_allocated() / 2**30,
    )
    compare(model, x[:, :128], positions[positions < 128])
    row = {"input_ids": ids, "loss_mask": mask, "images": [], "multimodal_inputs": b""}
    with tempfile.TemporaryDirectory() as tmp:
        recovery(model, row, Path(tmp))
    benchmark(model, x, positions)
    print("Inkling GPU qualification passed")


if __name__ == "__main__":
    os.environ["FLASH_SPOT_CHECKPOINT_SECONDS"] = "600"
    main(sys.argv[1])
