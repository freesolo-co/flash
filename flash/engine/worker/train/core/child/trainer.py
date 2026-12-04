"""Shared synchronous trainer policy using upstream Verl's V1 lifecycle hooks."""

import contextlib
import os
import time

from omegaconf import OmegaConf
from verl.trainer.ppo.utils import Role
from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync

from flash.engine.worker.runtime.phases import PhaseSpan, record_phase, training_phase
from flash.engine.worker.train.core.child import checkpoint_schedule
from flash.engine.worker.train.core.child.options import RuntimeOptions
from flash.engine.worker.train.core.child.queue import _init_transfer_queue
from flash.engine.worker.train.core.child.readiness import publish_ready
from flash.engine.worker.train.core.child.replay import BoundedReplayBuffer
from flash.engine.worker.train.core.child.tracking import publish_tracking_link
from flash.engine.worker.train.core.lifecycle.timing import checkpoint_phase


class FlashSyncTrainer(PPOTrainerSync):
    def __init__(self, config):
        self.runtime = RuntimeOptions.decode(dict(config.actor_rollout_ref.model.runtime_options))
        super().__init__(config)

    def step(self, metrics, timing_raw):
        first = not getattr(self, "_flash_update_seen", False)
        try:
            with training_phase(
                "first_update" if first else "steady_update", step=self.global_steps
            ):
                result = super().step(metrics, timing_raw)
        finally:
            self._finish_generation_span(failed=True)
        self._flash_update_seen = True
        return result

    # ---- startup sub-phases. each wraps one upstream hook, so trainer_initialization and
    # first_update can be split without copying upstream's _setup or _step_once.

    def _first_step_phase(self, name):
        if getattr(self, "_flash_update_seen", False):
            return contextlib.nullcontext()
        return training_phase(name, step=self.global_steps)

    def _finish_generation_span(self, *, failed=False):
        span = getattr(self, "_flash_generation_span", None)
        if span is not None:
            self._flash_generation_span = None
            span.finish(failed=failed)

    def _init_tokenizer(self):
        with training_phase("tokenizer_init"):
            return super()._init_tokenizer()

    def _init_dataloader(self):
        with training_phase("dataloader_init"):
            return super()._init_dataloader()

    def _load_checkpoint(self):
        with training_phase("checkpoint_restore"):
            return super()._load_checkpoint()

    def on_init_end(self):
        with training_phase("initial_weight_sync"):
            return super().on_init_end()

    def prepare_step(self):
        if not getattr(self, "_flash_update_seen", False):
            # submission to rollout through the end of replay sampling: the first generation.
            self._flash_generation_span = PhaseSpan(
                "first_rollout_generation", step=self.global_steps
            )
        return super().prepare_step()

    def on_sample_end(self):
        self._finish_generation_span()
        with self._first_step_phase("first_rollout_offload"):
            return super().on_sample_end()

    def _compute_old_log_prob(self, batch, metrics):
        with self._first_step_phase("first_old_log_prob"):
            return super()._compute_old_log_prob(batch, metrics)

    def _compute_ref_log_prob(self, batch, metrics):
        with self._first_step_phase("first_ref_log_prob"):
            return super()._compute_ref_log_prob(batch, metrics)

    def _compute_advantage(self, batch, metrics):
        with self._first_step_phase("first_advantage"):
            return super()._compute_advantage(batch, metrics)

    def _update_actor(self, batch, metrics):
        with self._first_step_phase("first_actor_update"):
            return super()._update_actor(batch, metrics)

    def on_step_end(self):
        if getattr(self, "_flash_step_synced", False):
            return super().on_step_end()
        self._flash_step_synced = True
        with training_phase("first_step_weight_sync", step=self.global_steps):
            return super().on_step_end()

    def _build_replay_buffer(self):
        sampler = self.config.trainer.v1.sampler
        return BoundedReplayBuffer(
            self,
            trainer_mode="sync",
            trainer_config=self.config.trainer.v1.sync,
            max_off_policy_threshold=sampler.max_off_policy_threshold,
            max_off_policy_strategy=sampler.max_off_policy_strategy,
            sampler_kwargs=sampler.sampler_kwargs,
            refill_fn=self._add_prompts_to_generate,
        )

    def _init_resource_pool_mgr(self):
        import ray

        from flash.engine.worker.train.core.child.worker import FlashActorRolloutWorker

        super()._init_resource_pool_mgr()
        _time_resource_pool_creation(getattr(self, "resource_pool_manager", None))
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


LAUNCH_WALL_TIME_ENV = "FLASH_RL_LAUNCH_WALL_TIME"


def _time_resource_pool_creation(manager):
    """Time placement-group creation, which upstream calls inline in _setup. Never raises."""
    create = getattr(manager, "create_resource_pool", None)
    if create is None:
        return

    def timed(*args, **kwargs):
        with training_phase("resource_pool_init"):
            return create(*args, **kwargs)

    with contextlib.suppress(Exception):
        manager.create_resource_pool = timed


def record_ray_start():
    """Launcher entry -> task runner start: hydra validation, ray.init and actor scheduling.

    Wall clock because the two ends live in different processes; both are on one host.
    """
    with contextlib.suppress(Exception):
        record_phase("ray_start", time.time() - float(os.environ[LAUNCH_WALL_TIME_ENV]))


class FlashTaskRunner:
    def run(self, config):
        record_ray_start()
        import transfer_queue as tq

        options = RuntimeOptions.decode(dict(config.actor_rollout_ref.model.runtime_options))
        from flash.engine.worker.train.rl.child.rollout import FlashGrpoManager
        from flash.engine.worker.train.rl.child.trainer import FlashGrpoTrainer

        OmegaConf.resolve(config)
        trainer = None
        succeeded = False
        # A timed-out init still owns a blocked daemon thread. Only enter queue cleanup
        # after successful initialization; close must never race that thread.
        _init_transfer_queue(tq.init, config.transfer_queue)
        try:
            with training_phase("trainer_initialization"):
                trainer = FlashGrpoTrainer(config=config)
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
