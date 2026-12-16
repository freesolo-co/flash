"""SFT policy expressed through trainer, data loader, and checkpoint instances."""

import os
import time

from torch.utils.data import DistributedSampler
from torchdata.stateful_dataloader import StatefulDataLoader
from verl.trainer.sft_trainer import SFTTrainer
from verl.utils.checkpoint import CheckpointHandler
from verl.utils.dataset.dataset_utils import SFTTensorCollator

from flash.engine.worker.train.core.child import checkpoint_schedule, preemption
from flash.engine.worker.train.core.child.options import RuntimeOptions
from flash.engine.worker.train.core.lifecycle.timing import checkpoint_phase
from flash.engine.worker.train.sft.child.dataset import FlashTokenizedSFTDataset
from flash.engine.worker.train.sft.child.loop import fit_sft


class FlashCheckpointHandler(CheckpointHandler):
    def __init__(self, *, runtime, **kwargs):
        self.runtime = runtime
        self.last_saved_step = None
        super().__init__(**kwargs)

    def save_checkpoint(self, step):
        adaptive = checkpoint_schedule.enabled()
        due = (
            checkpoint_schedule.should_save(
                self, step, self.runtime.save_at_steps, self.runtime.total_steps, distributed=True
            )
            if adaptive
            else self.runtime.should_save(step)
        )
        if due:
            with checkpoint_phase(step, "retention_wait"):
                self._wait_for_publication(step)
            with checkpoint_phase(step, "capture"):
                result = super().save_checkpoint(step)
            self.last_saved_step = step
            if adaptive:
                checkpoint_schedule.saved(self)
            return result
        return None

    def emergency_checkpoint(self, step) -> bool:
        """Collective: save ``step`` for a preemption notice; return whether it is on disk.

        Rank 0 decides for every rank, so all ranks enter (or skip) the same collective save.
        The save is skipped, keeping the last durable checkpoint as the resume point, when it
        would no longer start inside the notice's window, or when an earlier required step is
        still unpublished: verl keeps one local checkpoint, so saving now would rotate that
        required step away, and resume refuses to continue past an unpublished required save.
        """
        already = self.last_saved_step == step
        decision = already or (
            preemption.save_allowed(preemption.notice_path()) and self._required_published(step)
        )
        if not preemption.broadcast_decision(decision):
            print(f"[ckpt] preemption notice: no emergency save at step {step}", flush=True)
            return False
        if not already:
            with checkpoint_phase(step, "emergency_capture"):
                super().save_checkpoint(step)
            self.last_saved_step = step
        print(f"[ckpt] preemption notice: emergency checkpoint at step {step}", flush=True)
        return True

    def _required_published(self, step) -> bool:
        return all(
            os.path.isfile(os.path.join(self.runtime.checkpoint_published_dir, f"step-{previous}"))
            for previous in self.runtime.save_at_steps
            if previous < step
        )

    def _wait_for_publication(self, step):
        for previous in sorted(self.runtime.save_at_steps):
            if previous >= step:
                break
            marker = os.path.join(self.runtime.checkpoint_published_dir, f"step-{previous}")
            next_notice = 0.0
            while not os.path.isfile(marker):
                if time.monotonic() >= next_notice:
                    print(
                        f"[ckpt] waiting for required step {previous} before saving step {step}",
                        flush=True,
                    )
                    next_notice = time.monotonic() + 5.0
                time.sleep(0.1)


class FlashSFTTrainer(SFTTrainer):
    def __init__(self, config):
        self.runtime = RuntimeOptions.decode(dict(config.model.runtime_options))
        super().__init__(config)
        # an exhausted stateful iterator must start the next epoch on boundary resume.
        if (
            0 < self.resume_global_step < self.total_training_steps
            and self.resume_global_step % self.steps_per_epoch == 0
        ):
            self._build_dataloader()
            self.ckpt_handler.train_dataloader = self.train_dataloader

    def _build_ckpt_handler(self):
        trainer = self.config.trainer
        self.ckpt_handler = FlashCheckpointHandler(
            runtime=self.runtime,
            engine=self.engine,
            train_dataloader=self.train_dataloader,
            default_local_dir=trainer.default_local_dir,
            max_ckpt_to_keep=trainer.get("max_ckpt_to_keep"),
            default_hdfs_dir=trainer.get("default_hdfs_dir"),
            resume_mode=trainer.get("resume_mode", "auto"),
            resume_from_path=trainer.get("resume_from_path"),
            lora_train_meta=self._get_lora_train_meta(),
        )

    def fit(self):
        return fit_sft(self)

    def _build_dataset(self):
        if self.config.data.val_files:
            raise ValueError("Flash SFT does not configure validation datasets")
        self.train_dataset = FlashTokenizedSFTDataset(
            self.config.data.train_files,
            self.model_config.tokenizer,
            self.config.data,
            self.model_config.processor,
            self.config.data.get("train_max_samples", -1),
        )
        self.val_dataset = None

    def _build_dataloader(self):
        dp_size = self.engine.get_data_parallel_size()
        self.global_batch_size = self.config.data.train_batch_size
        if self.global_batch_size % dp_size:
            raise ValueError("SFT global batch must be divisible by data parallel size")
        self.train_batch_size_per_dp = self.global_batch_size // dp_size
        self.train_sampler = DistributedSampler(
            self.train_dataset,
            shuffle=False,
            num_replicas=dp_size,
            rank=self.engine.get_data_parallel_rank(),
            drop_last=True,
            seed=self.runtime.seed,
        )
        self.collate_fn = SFTTensorCollator(self.config.data.pad_mode)
        num_workers = self.config.data.num_workers
        self.train_dataloader = StatefulDataLoader(
            dataset=self.train_dataset,
            batch_size=self.train_batch_size_per_dp,
            sampler=self.train_sampler,
            collate_fn=self.collate_fn,
            num_workers=num_workers,
            pin_memory=False,
            drop_last=False,
            worker_init_fn=(
                preemption.ignore_sigterm_in_data_worker
                if num_workers > 0 and preemption.notice_path()
                else None
            ),
            **({"persistent_workers": True, "prefetch_factor": 2} if num_workers > 0 else {}),
        )
        self.val_dataloader = None
