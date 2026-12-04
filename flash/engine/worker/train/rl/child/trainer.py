"""GRPO credit and trainability checks on the upstream V1 trainer."""

import numpy as np
import torch
import transfer_queue as tq
from tensordict import TensorDict
from verl import DataProto
from verl.workers.utils.padding import response_to_nested

from flash.engine.worker.train.core.child.trainer import FlashSyncTrainer
from flash.engine.worker.train.rl.child.contract import expected_policy, validate_queue_rollouts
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


def drop_zero_signal_groups(batch, metrics):
    """A/B rl_skip_zero_var: drop rows whose GRPO group got one identical reward.

    Their advantage is exactly 0 under group-mean centering, so they add no gradient but still pay the
    old-log-prob, ref and update passes. Runs before those passes. Keeps the batch whole when every
    group is degenerate (the zero-signal abort guard handles that case). The seq-mean loss divides by
    the surviving count, so per-step gradient scale rises by 1/kept; AdamW largely normalizes it.
    """
    fields = tq.kv_batch_get(
        keys=batch.keys, partition_id=batch.partition_id, select_fields=["uid", "rm_scores"]
    )
    scores = fields["rm_scores"]
    scores = scores.to_padded_tensor(0) if scores.is_nested else scores
    rewards = scores.float().sum(dim=-1).tolist()
    uids = list(fields["uid"])
    by_uid: dict = {}
    for uid, reward in zip(uids, rewards, strict=True):
        by_uid.setdefault(uid, []).append(reward)
    live = {uid for uid, rs in by_uid.items() if max(rs) - min(rs) > 1e-6}
    keep = [i for i, uid in enumerate(uids) if uid in live]
    metrics["ab/zero_signal_dropped_frac"] = 1.0 - len(keep) / max(1, len(uids))
    if not keep or len(keep) == len(uids):
        return batch
    keep_set = set(keep)
    dropped = [k for i, k in enumerate(batch.keys) if i not in keep_set]
    print(
        f"[ab-flags] rl_skip_zero_var: kept {len(keep)}/{len(uids)} rows "
        f"({len(live)}/{len(by_uid)} groups)",
        flush=True,
    )
    # verl clears only the keys of the batch a step returns; free the dropped rows here.
    tq.kv_clear(keys=dropped, partition_id=batch.partition_id)
    return batch.select_keys([batch.keys[i] for i in keep])


class FlashGrpoTrainer(FlashSyncTrainer):
    def get_llm_client(self):
        from flash.engine.worker.train.rl.child.transport import RolloutContractTransport

        return self.llm_server_manager.get_client(client_cls=RolloutContractTransport)

    def _balance_batch(self, batch, metrics, **kwargs):
        if getattr(self, "_rollout_contract_step", None) != self.global_steps:
            self._rollout_contract_step = self.global_steps
            self._accepted_rollouts = set()
        validate_queue_rollouts(
            batch,
            expected_policy=expected_policy(self, self.global_steps - 1),
            logprob_definition=self.config.actor_rollout_ref.rollout.logprobs_mode,
            run_id=self.runtime.rollout_run_id,
            optimizer_step=self.global_steps,
            accepted=self._accepted_rollouts,
        )
        from flash.engine.worker import ab_flags

        if ab_flags.enabled("rl_skip_zero_var"):
            batch = drop_zero_signal_groups(batch, metrics)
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
