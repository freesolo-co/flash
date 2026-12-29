"""Single-card Inkling SFT on Flash's authoritative, ordered text rows."""

import json
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pyarrow.parquet as pq
import torch

from flash.core.catalog import INKLING_MAX_CONTEXT
from flash.engine.support.verl_checkpoint import INKLING_STATE_FILE, INKLING_STATE_FORMAT
from flash.engine.worker.train.core.child import checkpoint_schedule, preemption
from flash.engine.worker.train.core.child.readiness import publish_ready
from flash.engine.worker.train.sft.child.inkling_model import load_delta, load_model, masked_loss
from flash.engine.worker.train.sft.child.schedule import linear_warmup_scheduler


def _batch(row, limit, device):
    ids, mask = row["input_ids"], row["loss_mask"]
    if (
        row["images"]
        or row["multimodal_inputs"]
        or len(ids) != len(mask)
        or not 1 < len(ids) <= limit
        or any(x not in (0, 1) for x in mask)
        or any(not 0 <= token < 201024 for token in ids)
    ):
        raise ValueError("Invalid Inkling text row")
    positions = [i for i, target in enumerate(mask) if target and i]
    if not positions:
        raise ValueError("Inkling row has no predictable assistant tokens")
    if any(ids[i] >= 200058 for i in positions):
        raise ValueError("Inkling target outside unpadded vocabulary")
    return torch.tensor([ids], device=device), torch.tensor(positions, device=device)


def _checkpoint_stamp(opts, step):
    return {
        "format": getattr(opts, "checkpoint_format", INKLING_STATE_FORMAT),
        "step": step,
        "world_size": 1,
    }


def _restore(opts, model, optimizer, scheduler, device):
    if not opts.resume_step:
        if opts.lora_adapter_path:
            load_delta(model, opts.lora_adapter_path)
        return
    root = Path(opts.local_dir) / f"global_step_{opts.resume_step}"
    # The adapter layout is shared; the trainer states are not interchangeable.
    if json.loads((root / INKLING_STATE_FILE).read_text()) != _checkpoint_stamp(
        opts, opts.resume_step
    ):
        raise ValueError("Inkling recovery checkpoint format or step mismatch")
    state = torch.load(root / "training_state.pt", weights_only=True, map_location="cpu")
    if state["step"] != opts.resume_step or state["total_steps"] != opts.total_steps:
        raise ValueError("Inkling recovery step mismatch")
    load_delta(model, root / "huggingface")
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    torch.set_rng_state(state["rng"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda_rng"], device)


def _save(opts, step, model, optimizer, scheduler, device):
    root = Path(opts.local_dir)
    root.mkdir(parents=True, exist_ok=True)
    # Never expose a partial checkpoint to the asynchronous parent watcher.
    with tempfile.TemporaryDirectory(dir=root) as temp:
        stage = Path(temp) / "checkpoint"
        model.save_pretrained(stage / "huggingface", save_embedding_layers=False)
        torch.save(
            {
                "step": step,
                "total_steps": opts.total_steps,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            },
            stage / "training_state.pt",
        )
        (stage / INKLING_STATE_FILE).write_text(json.dumps(_checkpoint_stamp(opts, step)))
        stage.rename(root / f"global_step_{step}")
        marker = Path(temp) / "latest_checkpointed_iteration.txt"
        marker.write_text(str(step))
        marker.replace(root / marker.name)
    # The parent pins staged files. Never rotate a required checkpoint not yet published.
    for prior in root.glob("global_step_*"):
        name = prior.name.removeprefix("global_step_")
        if not name.isdecimal() or int(name) >= step:
            continue
        if (
            int(name) in opts.save_at_steps
            and not (Path(opts.checkpoint_published_dir) / f"step-{name}").is_file()
        ):
            continue
        shutil.rmtree(prior)


def _checkpoint(opts, step, model, optimizer, scheduler, device):
    adaptive = checkpoint_schedule.enabled()
    due = step == opts.total_steps or step in opts.save_at_steps
    if adaptive:
        due = checkpoint_schedule.should_save(opts, step, opts.save_at_steps, opts.total_steps)
    elif not opts.save_at_steps:
        due = due or step % opts.save_freq == 0
    emergency = preemption.requested()
    should_save = preemption.save_allowed() if emergency else due
    if should_save:
        _save(opts, step, model, optimizer, scheduler, device)
        if adaptive:
            checkpoint_schedule.saved(opts)
    if emergency:
        raise SystemExit(preemption.EMERGENCY_EXIT_CODE)


def train(opts, model, run=None):
    rows = pq.read_table(
        opts.train_files, columns=["input_ids", "loss_mask", "images", "multimodal_inputs"]
    )
    if (
        opts.total_steps < 1
        or not len(rows)
        or not 0 <= opts.resume_step <= opts.total_steps <= len(rows) * opts.loop_epochs
    ):
        raise ValueError("Invalid Inkling SFT horizon")
    params = [p for p in model.parameters() if p.requires_grad]
    device = params[0].device
    optimizer = torch.optim.AdamW(params, lr=opts.lr, weight_decay=0.0, fused=device.type == "cuda")
    scheduler = linear_warmup_scheduler(
        optimizer,
        num_warmup_steps=int(opts.total_steps * opts.warmup_ratio),
        num_training_steps=opts.total_steps,
    )
    _restore(opts, model, optimizer, scheduler, device)
    publish_ready(opts)
    for i in range(opts.resume_step, opts.total_steps):
        step = i + 1
        row = rows.slice(i % len(rows), 1).to_pylist()[0]
        ids, positions = _batch(row, opts.max_length, device)
        optimizer.zero_grad(set_to_none=True)
        loss = masked_loss(model, ids, positions)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite Inkling loss")
        lr = optimizer.param_groups[0]["lr"]
        optimizer.step()
        scheduler.step()
        metrics = {"train/loss": loss.item(), "train/grad_norm": grad.item(), "train/lr": lr}
        print(f"step:{step}", *(f"{k}:{v}" for k, v in metrics.items()), flush=True)
        _checkpoint(opts, step, model, optimizer, scheduler, device)
        if run is not None:
            run.log(metrics, step=step)


def main():
    config = json.loads(Path(sys.argv[1]).read_text())
    opts = SimpleNamespace(**config)
    if (
        opts.multimodal
        or not opts.gradient_checkpointing
        or opts.reentrant_checkpointing
        or not 1 < opts.max_length <= INKLING_MAX_CONTEXT
        or not opts.n_gpus_per_node
        == opts.train_batch_size
        == opts.micro_batch
        == torch.cuda.device_count()
        == 1
    ):
        raise ValueError("Invalid Inkling runtime configuration")
    torch.manual_seed(opts.seed)
    model = load_model(config)
    run = None
    if opts.wandb:
        import wandb

        run = wandb.init(project=opts.project_name, name=opts.experiment_name)
        print(
            "FLASH_WANDB_LINK", json.dumps({"wandb_url": run.url, "wandb_id": run.id}), flush=True
        )
    try:
        with preemption.sigterm_records_notice(preemption.notice_path(), source="inkling"):
            train(opts, model, run)
    finally:
        if run is not None:
            run.finish()
    print(f"Inkling peak allocated GiB: {torch.cuda.max_memory_allocated() / 2**30:.3f}")


if __name__ == "__main__":
    main()
