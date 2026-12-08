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
        return super()._update_actor(batch, metrics)


class FlashGrpoTrainer(FlashGrpoPolicy, FlashSyncTrainer):
    pass


class FlashAprilGrpoTrainer(FlashGrpoPolicy, FlashColocateAsyncTrainer):
    pass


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
