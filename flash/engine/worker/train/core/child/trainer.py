"""Shared trainer policy using upstream Verl's V1 lifecycle hooks (sync and APRIL)."""

import contextlib
from time import monotonic

from omegaconf import OmegaConf
from verl.trainer.ppo.utils import Role
from verl.trainer.ppo.v1.trainer_colocate_async import PPOTrainerColocateAsync
from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync

from flash.engine.worker.runtime.phases import training_phase
from flash.engine.worker.train.core.child import checkpoint_schedule
from flash.engine.worker.train.core.child.april_data import (
    discard_restored_rollouts,
    distinct_step_batch,
)
from flash.engine.worker.train.core.child.options import RuntimeOptions
from flash.engine.worker.train.core.child.queue import _init_transfer_queue
from flash.engine.worker.train.core.child.readiness import publish_ready
from flash.engine.worker.train.core.child.replay import (
    BoundedReplayBuffer,
    BoundedReplayBufferAsync,
)
from flash.engine.worker.train.core.child.tracking import publish_tracking_link
from flash.engine.worker.train.core.lifecycle.timing import checkpoint_phase


class FlashTrainerPolicy:
    """Flash's lifecycle policy, independent of the upstream rollout scheduling mode."""

    def __init__(self, config):
        self.runtime = RuntimeOptions.decode(dict(config.actor_rollout_ref.model.runtime_options))
        super().__init__(config)

    def step(self, metrics, timing_raw):
        first = not getattr(self, "_flash_update_seen", False)
        with training_phase("first_update" if first else "steady_update", step=self.global_steps):
            result = super().step(metrics, timing_raw)
        self._flash_update_seen = True
        return result

    def on_sample_begin(self):
        self._flash_sample_start = monotonic()
        return super().on_sample_begin()

    def on_sample_end(self):
        # Verl's gen timer includes both sampling and replica teardown. Accumulate
        # across local triggers, using only the host clock (no device synchronization).
        boundary = monotonic()
        result = super().on_sample_end()
        finished = monotonic()
        times = self.timing_raw
        times["gen_sample"] = times.get("gen_sample", 0.0) + (boundary - self._flash_sample_start)
        times["gen_finalize"] = times.get("gen_finalize", 0.0) + (finished - boundary)
        return result

    def _build_replay_buffer(self):
        sampler = self.config.trainer.v1.sampler
        mode = self.config.trainer.v1.trainer_mode
        buffer = BoundedReplayBuffer if mode == "sync" else BoundedReplayBufferAsync
        return buffer(
            self,
            trainer_mode=mode,
            trainer_config=self.config.trainer.v1.get(mode, {}),
            max_off_policy_threshold=sampler.max_off_policy_threshold,
            max_off_policy_strategy=sampler.max_off_policy_strategy,
            sampler_kwargs=sampler.sampler_kwargs,
            refill_fn=self._add_prompts_to_generate,
        )

    def _init_resource_pool_mgr(self):
        import ray

        from flash.engine.worker.train.core.child.worker import FlashActorRolloutWorker

        super()._init_resource_pool_mgr()
        for role in (Role.Actor, Role.ActorRollout, Role.ActorRolloutRef, Role.RefPolicy):
            if role in self.role_worker_mapping:
                self.role_worker_mapping[role] = ray.remote(FlashActorRolloutWorker)

    def _save_checkpoint(self):
        adaptive = checkpoint_schedule.enabled()
        due = (
            checkpoint_schedule.should_save(
                self, int(self.global_steps), self.runtime.save_at_steps, self.runtime.total_steps
            )
            if adaptive
            else self.runtime.should_save(int(self.global_steps))
        )
        if due:
            with checkpoint_phase(int(self.global_steps), "capture"):
                result = super()._save_checkpoint()
            if adaptive:
                checkpoint_schedule.saved(self)
            return result
        return None

    def on_train_begin(self):
        publish_tracking_link(self.logger)
        return super().on_train_begin()


class FlashSyncTrainer(FlashTrainerPolicy, PPOTrainerSync):
    pass


class FlashColocateAsyncTrainer(FlashTrainerPolicy, PPOTrainerColocateAsync):
    """APRIL: abort unfinished rollouts when a step has enough groups, resume after the update.

    Prompt supply keeps Flash's rollout identities exact (see ``april_data``): a resume starts from
    whole batches instead of replaying restored queue state, and no submission step repeats an
    example across an epoch boundary.
    """

    def _load_checkpoint(self):
        result = super()._load_checkpoint()
        discard_restored_rollouts(self)
        return result

    def _next_train_batch(self, num_prompts=None):
        from verl.utils import tensordict_utils as tu

        data = self.config.data
        size = int(data.train_batch_size)
        if int(data.get("gen_batch_size", None) or size) != 1:
            # upstream async mode always fetches one prompt at a time; anything else is unexpected
            return super()._next_train_batch(num_prompts)
        return distinct_step_batch(
            self,
            size if num_prompts is None else int(num_prompts),
            concat=tu.concat_tensordict,
            assign_step=lambda batch, step: tu.assign_non_tensor_data(batch, "global_steps", step),
        )


class FlashTaskRunner:
    def run(self, config):
        import transfer_queue as tq

        options = RuntimeOptions.decode(dict(config.actor_rollout_ref.model.runtime_options))
        from flash.engine.worker.train.rl.child.rollout import FlashGrpoManager
        from flash.engine.worker.train.rl.child.trainer import grpo_trainer_class

        OmegaConf.resolve(config)
        trainer = None
        succeeded = False
        # A timed-out init still owns a blocked daemon thread. Only enter queue cleanup
        # after successful initialization; close must never race that thread.
        _init_transfer_queue(tq.init, config.transfer_queue)
        try:
            with training_phase("trainer_initialization"):
                trainer = grpo_trainer_class(config)(config=config)
                trainer.init()
            manager = FlashGrpoManager.create(
                config=config,
                llm_client=trainer.get_llm_client(),
                reward_loop_worker_handles=trainer.get_reward_handles(),
            )
            publish_ready(options)
            trainer.fit(manager)
            succeeded = True
        finally:
            try:
                tracking = getattr(trainer, "logger", None)
                if tracking is not None:
                    # Optional telemetry must not hide the training outcome or skip draining.
                    with contextlib.suppress(Exception):
                        tracking.finish(exit_code=0 if succeeded else 1)
                if getattr(trainer, "_dump_executor", None) is not None:
                    trainer._shutdown_dump_executor()
            finally:
                # The pinned replay buffer polls synchronously and owns no thread or close
                # operation. The dump executor above must finish before the queue.
                tq.close()
