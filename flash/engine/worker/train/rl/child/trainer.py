"""GRPO credit and trainability checks on the upstream V1 trainer."""

import contextlib

import numpy as np
import torch
import transfer_queue as tq
from tensordict import TensorDict
from verl import DataProto
from verl.workers.utils.padding import response_to_nested

from flash.engine.worker.train.core.child.trainer import (
    FlashColocateAsyncTrainer,
    FlashSyncTrainer,
)
from flash.engine.worker.train.rl.child.contract import (
    expected_policy,
    partial_rollouts,
    validate_queue_rollouts,
)
from flash.engine.worker.train.rl.child.credit import apply_per_turn_credit
from flash.engine.worker.train.rl.child.credit import rows as credit_rows
from flash.engine.worker.train.rl.child.inert_groups import (
    Row,
    drop_blocker,
    entropy_rescale,
    plan_update,
    skip_blocker,
)


def require_trainable_responses(batch):
    fields = tq.kv_batch_get(
        keys=batch.keys, partition_id=batch.partition_id, select_fields=["response_mask"]
    )
    mask = fields["response_mask"]
    values = mask.values() if mask.is_nested else mask
    if not bool(values.any()):
        raise RuntimeError(
            "no trainable response tokens remain: every rollout was truncated or unusable; "
            "increase train.max_completion_tokens or disable thinking. For single-turn rewards "
            "that intentionally score partial responses, set train.mask_truncated_completions=false"
        )


class FlashGrpoPolicy:
    def get_llm_client(self):
        from flash.engine.worker.train.rl.child.transport import (
            PartialRolloutContractTransport,
            RolloutContractTransport,
        )

        transport = (
            PartialRolloutContractTransport if partial_rollouts(self) else RolloutContractTransport
        )
        return self.llm_server_manager.get_client(client_cls=transport)

    def _balance_batch(self, batch, metrics, **kwargs):
        if getattr(self, "_rollout_contract_step", None) != self.global_steps:
            self._rollout_contract_step = self.global_steps
            self._accepted_rollouts = set()
        validate_queue_rollouts(
            batch,
            expected_policy=lambda version: expected_policy(self, version),
            logprob_definition=self.config.actor_rollout_ref.rollout.logprobs_mode,
            run_id=self.runtime.rollout_run_id,
            optimizer_step=self.global_steps,
            accepted=self._accepted_rollouts,
            partial=partial_rollouts(self),
        )
        return super()._balance_batch(batch, metrics, **kwargs)

    def _compute_advantage(self, batch, metrics):
        require_trainable_responses(batch)
        batch = super()._compute_advantage(batch, metrics)
        if self.runtime.per_turn_credit:
            apply_queue_per_turn_credit(batch)
        return batch

    def _update_actor(self, batch, metrics):
        # rollout correction can reject the last trainable tokens after advantage calculation.
        require_trainable_responses(batch)
        skip_allowed, drop_allowed = inert_policy(self)
        rows = queue_rows(batch, per_turn=self.runtime.per_turn_credit)
        plan = plan_update(
            rows, skip_allowed=skip_allowed, drop_allowed=drop_allowed, dp_size=actor_dp_size(self)
        )
        metrics.update(plan.metrics(len(rows)))
        if plan.skip:
            # every advantage is 0 (to float rounding), so is the gradient: report it as such
            # rather than let AdamW move the adapter on its momentum alone.
            metrics.update({"actor/grad_norm": 0.0, "actor/pg_loss": 0.0})
            print(
                f"[rl-verl] step {self.global_steps}: all {plan.groups} groups have zero advantage; "
                "actor update skipped (grad norm 0)",
                flush=True,
            )
            return batch
        if plan.keep is None:
            return super()._update_actor(batch, metrics)
        update = select_rows(batch, plan.keep, actor_dp_size(self))
        with single_mini_batch(self, len(update)):
            super()._update_actor(update, metrics)
        if "actor/entropy_loss" in metrics:
            metrics["actor/entropy_loss"] *= entropy_rescale(rows, plan.keep)
        # the caller scores and clears the whole step batch, inert groups included.
        return batch


class FlashGrpoTrainer(FlashGrpoPolicy, FlashSyncTrainer):
    pass


class FlashAprilGrpoTrainer(FlashGrpoPolicy, FlashColocateAsyncTrainer):
    pass


def inert_policy(trainer):
    """(skip allowed, drop allowed) for this run's actor loss; logged once per trainer."""
    cached = getattr(trainer, "_flash_inert_policy", None)
    if cached is not None:
        return cached
    actor = trainer.config.actor_rollout_ref.actor
    terms = {
        "loss_mode": str(actor.policy_loss.get("loss_mode", "vanilla")),
        "use_kl_loss": bool(actor.get("use_kl_loss", False)),
        "entropy_coeff": float(actor.get("entropy_coeff", 0.0) or 0.0),
    }
    skip = skip_blocker(**terms)
    drop = drop_blocker(
        **terms,
        loss_agg_mode=str(actor.loss_agg_mode),
        loss_scale_factor=actor.get("loss_scale_factor", None),
        single_mini_batch=int(actor.ppo_mini_batch_size)
        == int(trainer.config.data.train_batch_size),
    )
    all_zero = f"still updates ({skip})" if skip else "skips the update"
    partial = f"keeps them in the update ({drop})" if drop else "drops them from the update"
    print(
        f"[rl-verl] zero-advantage groups: an all-zero step {all_zero}; a mixed step {partial}",
        flush=True,
    )
    trainer._flash_inert_policy = (not skip, not drop)
    return trainer._flash_inert_policy


def queue_rows(batch, *, per_turn=False):
    """The step batch as ``Row``s, read from the queue the way verl's advantage step reads it."""
    data = tq.kv_batch_get(
        keys=batch.keys,
        partition_id=batch.partition_id,
        select_fields=["uid", "response_mask", "rm_scores", "advantages"],
    ).to_padded_tensor()
    uids = [str(uid) for uid in data.pop("uid").tolist()]
    trainable = data["response_mask"] != 0
    peaks = (data["advantages"].abs() * trainable).amax(dim=-1).tolist()
    # float64 sum of the stored float32 rewards: equal rewards stay equal, distinct ones distinct.
    scores = data["rm_scores"].double().sum(dim=-1).tolist()
    trainable = trainable.any(dim=-1).tolist()
    turns = queue_turns(batch) if per_turn else [None] * len(batch.keys)
    return [
        Row(
            uid=uids[index],
            padding=bool(tag.get("is_padding", False)),
            peak=float(peaks[index]),
            score=float(scores[index]),
            trainable=bool(trainable[index]),
            seq_len=int(tag.get("seq_len", 0)),
            turns=turns[index],
        )
        for index, tag in enumerate(batch.tags)
    ]


def queue_turns(batch):
    """Per-turn credit metadata per row, parsed exactly as ``apply_queue_per_turn_credit`` does."""
    fields = tq.kv_batch_get(
        keys=batch.keys, partition_id=batch.partition_id, select_fields=["extra_fields"]
    )
    extras = list(fields["extra_fields"])
    parsed = credit_rows(
        {
            "flash_turn_spans": _object_column([item.get("flash_turn_spans") for item in extras]),
            "flash_turn_rewards": _object_column(
                [item.get("flash_turn_rewards") for item in extras]
            ),
        },
        len(extras),
    )
    return parsed if parsed is not None else [None] * len(extras)


def actor_dp_size(trainer):
    """The actor's data-parallel size, as verl's ``_balance_batch`` resolved it for this step."""
    group = trainer.actor_rollout_wg
    mapping = group._dispatch_info.get("actor")
    if mapping is None:
        mapping = group._dispatch_info["actor"] = group._query_dispatch_info("actor")
    return max(mapping) + 1


def select_rows(batch, keep, dp_size):
    """The rows to update on, balanced across data-parallel ranks as verl balances a step."""
    update = batch.select_keys([batch.keys[index] for index in keep])
    update.extra_info = dict(batch.extra_info)
    if dp_size > 1:
        from verl.utils.seqlen_balancing import calculate_workload, get_seqlen_balanced_partitions

        lengths = torch.tensor([int(tag["seq_len"]) for tag in update.tags], dtype=torch.int64)
        partitions = get_seqlen_balanced_partitions(
            calculate_workload(lengths), k_partitions=dp_size, equal_size=True
        )
        update.reorder([index for partition in partitions for index in partition])
    return update


class _SingleMiniBatch:
    """The actor worker group, sending a reduced step as ONE mini-batch of its own size.

    verl's ``_update_actor`` sends ``mini_batch_size == global_batch_size == prompts x group size``.
    The loss keeps that global batch size as its normalizer; only the iteration size shrinks to the
    rows actually sent, so the update stays one optimizer step.
    """

    def __init__(self, group, size):
        self._group = group
        self._size = int(size)

    def update_actor(self, batch):
        batch.extra_info["mini_batch_size"] = self._size
        return self._group.update_actor(batch)

    def __getattr__(self, name):
        return getattr(self._group, name)


@contextlib.contextmanager
def single_mini_batch(trainer, size):
    group = trainer.actor_rollout_wg
    trainer.actor_rollout_wg = _SingleMiniBatch(group, size)
    try:
        yield
    finally:
        trainer.actor_rollout_wg = group


def grpo_trainer_class(config):
    mode = config.trainer.v1.trainer_mode
    if mode == "sync":
        return FlashGrpoTrainer
    if mode == "colocate_async":
        return FlashAprilGrpoTrainer
    raise ValueError(f"unsupported GRPO trainer mode {mode!r}")


def _object_column(values):
    column = np.empty(len(values), dtype=object)
    column[:] = values
    return column


def apply_queue_per_turn_credit(batch):
    fields = tq.kv_batch_get(
        keys=batch.keys,
        partition_id=batch.partition_id,
        select_fields=["advantages", "response_mask", "uid", "extra_fields"],
    )
    mask = fields["response_mask"]
    nested = mask.is_nested
    episode = fields["advantages"].to_padded_tensor(0) if nested else fields["advantages"]
    response_mask = mask.to_padded_tensor(0) if nested else mask
    extras = list(fields["extra_fields"])
    data = DataProto(
        batch=TensorDict(
            {"advantages": episode, "response_mask": response_mask}, batch_size=len(batch)
        ),
        non_tensor_batch={
            "uid": np.array(list(fields["uid"]), dtype=object),
            "flash_turn_spans": _object_column([item.get("flash_turn_spans") for item in extras]),
            "flash_turn_rewards": _object_column(
                [item.get("flash_turn_rewards") for item in extras]
            ),
        },
    )
    apply_per_turn_credit(data)
    advantages = data.batch["advantages"]
    if not bool(torch.isfinite(advantages).all()):
        raise ValueError("per-turn advantages must be finite")
    values = response_to_nested(advantages, mask) if nested else advantages
    tq.kv_batch_put(
        keys=batch.keys,
        partition_id=batch.partition_id,
        fields=TensorDict({"advantages": values, "returns": values}, batch_size=len(batch)),
    )
