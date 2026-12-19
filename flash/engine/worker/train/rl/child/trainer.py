"""GRPO credit and trainability checks on the upstream V1 trainer."""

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
    entropy_rescale,
    inert_policy,
    plan_update,
)


def require_trainable_responses(mask):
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
        fields = tq.kv_batch_get(
            keys=batch.keys, partition_id=batch.partition_id, select_fields=["response_mask"]
        )
        require_trainable_responses(fields["response_mask"])
        batch = super()._compute_advantage(batch, metrics)
        if self.runtime.per_turn_credit:
            apply_queue_per_turn_credit(batch)
        return batch

    def _update_actor(self, batch, metrics):
        rows = queue_rows(batch, per_turn=self.runtime.per_turn_credit)
        skip_allowed, drop_allowed = trainer_inert_policy(self)
        dp_size = actor_dp_size(self)
        skip, keep, plan_metrics = plan_update(
            rows, skip_allowed=skip_allowed, drop_allowed=drop_allowed, dp_size=dp_size
        )
        metrics.update(plan_metrics)
        if skip:
            # report the zero gradient rather than let AdamW move the adapter on momentum alone.
            metrics.update({"actor/grad_norm": 0.0, "actor/pg_loss": 0.0})
            print(
                f"[rl-verl] step {self.global_steps}: every group has zero advantage; "
                "actor update skipped",
                flush=True,
            )
            return batch
        if keep is None:
            return super()._update_actor(batch, metrics)
        group = self.actor_rollout_wg
        update = select_rows(batch, keep, dp_size)
        self.actor_rollout_wg = _OneMiniBatch(group, len(update))
        try:
            super()._update_actor(update, metrics)
        finally:
            self.actor_rollout_wg = group
        if "actor/entropy_loss" in metrics:
            metrics["actor/entropy_loss"] *= entropy_rescale(rows, keep)
        return batch  # the caller scores and clears the whole step batch


class FlashGrpoTrainer(FlashGrpoPolicy, FlashSyncTrainer):
    pass


class FlashAprilGrpoTrainer(FlashGrpoPolicy, FlashColocateAsyncTrainer):
    pass


def trainer_inert_policy(trainer):
    """(skip allowed, drop allowed), resolved and logged once per trainer."""
    if not hasattr(trainer, "_flash_inert_policy"):
        actor = trainer.config.actor_rollout_ref.actor
        single = int(actor.ppo_mini_batch_size) == int(trainer.config.data.train_batch_size)
        skip, drop = trainer._flash_inert_policy = inert_policy(actor, single_mini_batch=single)
        print(
            f"[rl-verl] zero-advantage groups: all-inert steps "
            f"{'skip the update' if skip else 'still update'}; mixed steps "
            f"{'drop' if drop else 'keep'} them",
            flush=True,
        )
    return trainer._flash_inert_policy


def queue_rows(batch, *, per_turn=False):
    fields = tq.kv_batch_get(
        keys=batch.keys,
        partition_id=batch.partition_id,
        select_fields=["uid", "response_mask", "rm_scores", "advantages"]
        + (["extra_fields"] if per_turn else []),
    )
    # Rollout correction can remove the last trainable token after advantage calculation.
    # Validate this snapshot, not a cached earlier mask or a second queue read.
    require_trainable_responses(fields["response_mask"])
    uids = [str(uid) for uid in fields["uid"]]  # TransferQueue gives a LinkedList, not ndarray
    turns = [None] * len(uids)
    if per_turn:
        extras = list(fields["extra_fields"])
        keys = ("flash_turn_spans", "flash_turn_rewards")
        columns = {key: [item.get(key) for item in extras] for key in keys}
        turns = credit_rows(columns, len(extras)) or turns
    data = fields.select("response_mask", "rm_scores", "advantages").to_padded_tensor()
    trainable = data["response_mask"] != 0
    peaks = (data["advantages"].abs() * trainable).amax(dim=-1).tolist()
    # float64 sum of the stored float32 rewards: equal stays equal, distinct stays distinct.
    scores = data["rm_scores"].double().sum(dim=-1).tolist()
    trainable = trainable.any(dim=-1).tolist()
    return [
        Row(
            uids[i],
            bool(tag.get("is_padding", False)),
            peaks[i],
            scores[i],
            trainable[i],
            int(tag.get("seq_len", 0)),
            turns[i],
        )
        for i, tag in enumerate(batch.tags)
    ]


def actor_dp_size(trainer):
    group = trainer.actor_rollout_wg
    mapping = group._dispatch_info.get("actor")
    if mapping is None:
        mapping = group._dispatch_info["actor"] = group._query_dispatch_info("actor")
    return max(mapping) + 1


def select_rows(batch, keep, dp_size):
    """The kept rows, balanced across data-parallel ranks as verl balances a step."""
    update = batch.select_keys([batch.keys[i] for i in keep])
    update.extra_info = dict(batch.extra_info)
    if dp_size > 1:
        from verl.utils.seqlen_balancing import calculate_workload, get_seqlen_balanced_partitions

        lengths = torch.tensor([int(tag["seq_len"]) for tag in update.tags], dtype=torch.int64)
        partitions = get_seqlen_balanced_partitions(
            calculate_workload(lengths), k_partitions=dp_size, equal_size=True
        )
        update.reorder([i for partition in partitions for i in partition])
    return update


class _OneMiniBatch:
    """verl's actor group, sending the reduced batch as one mini-batch (global size unchanged)."""

    def __init__(self, group, size):
        self._group, self._size = group, size

    def update_actor(self, batch):
        batch.extra_info["mini_batch_size"] = self._size
        return self._group.update_actor(batch)

    def __getattr__(self, name):
        return getattr(self._group, name)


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
