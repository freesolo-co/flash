"""APRIL (verl ``colocate_async``) prompt supply that keeps Flash's rollout identities exact.

Flash identifies a GRPO rollout by ``(submission step, dataset index, rollout ordinal)`` and its
partial-rollout ledger accepts only whole batches of distinct identities. Two upstream behaviours of
the pinned verl async trainer break that, and both failed production runs:

* Resume. verl checkpoints the TransferQueue and on resume re-issues the in-flight prompt groups as
  one partial batch, tops the warm-up window up with another partial batch, and restores finished
  trajectories that the previous attempt's process generated and registered. The new process's
  ledger rejects the partial batches ("GRPO identity registration has 96 unique identities in 96
  entries; expected exactly 128") and the episode contract rejects the restored trajectories
  ("stale or mismatched rollout episode").
* Epoch boundaries. Async mode fetches one prompt at a time and restarts the dataloader inside a
  batch when an epoch ends, so a batch (or the warm-up batch and the first batch, which share a
  submission step) can draw the same example twice: "248 unique identities in 256 entries".

``discard_restored_rollouts`` makes a resumed APRIL run start like a fresh one from the checkpointed
dataloader position (the at most ``APRIL_WARMUP_BATCHES + 1`` batches that were in flight are not
replayed, exactly as a synchronous run drops an unfinished step). ``distinct_step_batch`` never
submits an example twice under one submission step: a repeat drawn across an epoch boundary is
skipped and the next prompt is drawn instead.
"""

from __future__ import annotations

PARTITION = "train"


def discard_restored_rollouts(trainer, partition_id: str = PARTITION) -> tuple[int, int]:
    """Drop TransferQueue state restored from a checkpoint; return (prompt groups, rollouts)."""
    import transfer_queue as tq

    data = tq.kv_list(partition_id) or {}
    items = data.get(partition_id, {}) or {}
    trainer._restored_tq_prompt_count = 0
    if not items:
        return 0, 0
    prompts = sum(1 for tag in items.values() if tag.get("is_prompt", False))
    rollouts = len(items) - prompts
    tq.kv_clear(keys=list(items), partition_id=partition_id)
    print(
        f"[rl-verl] APRIL resume at step {trainer.global_steps}: discarded {prompts} in-flight "
        f"prompt groups and {rollouts} rollouts restored from the checkpoint; training continues "
        "with whole batches from the checkpointed data position",
        flush=True,
    )
    return prompts, rollouts


def chunk_index(chunk) -> int:
    """The dataset index of a one-prompt dataloader chunk."""
    values = list(chunk["index"])
    if len(values) != 1:
        raise ValueError(f"APRIL prompt fetch returned {len(values)} prompts, expected 1")
    return int(values[0])


def distinct_step_batch(trainer, num_prompts, *, concat, assign_step):
    """Fetch ``num_prompts`` prompts whose dataset indices are new to the current submission step.

    ``trainer`` supplies ``_fetch_one_gen_batch`` (one prompt per call, restarting the dataloader at
    an epoch end), ``global_steps`` and ``train_dataset``. ``concat`` joins the one-prompt chunks and
    ``assign_step`` stamps the submission step, as upstream ``_next_train_batch`` does.
    """
    step = int(trainer.global_steps)
    if getattr(trainer, "_flash_submitted_step", None) != step:
        trainer._flash_submitted_step = step
        trainer._flash_submitted_indices = set()
    submitted = trainer._flash_submitted_indices
    # every epoch is a permutation of the dataset, so after one restart a fresh index appears
    # within len(dataset) draws unless the step already holds the whole dataset.
    limit = 2 * len(trainer.train_dataset) + int(num_prompts)
    chosen, indices, draws = [], set(), 0
    while len(chosen) < num_prompts:
        if draws >= limit:
            raise RuntimeError(
                f"APRIL could not draw {num_prompts} distinct prompts for step {step} from a "
                f"dataset of {len(trainer.train_dataset)} ({len(submitted)} already submitted)"
            )
        chunk = trainer._fetch_one_gen_batch()
        draws += 1
        index = chunk_index(chunk)
        if index in submitted or index in indices:
            continue
        indices.add(index)
        chosen.append(chunk)
    submitted.update(indices)
    batch = chosen[0] if len(chosen) == 1 else concat(chosen)
    assign_step(batch, step)
    return batch
