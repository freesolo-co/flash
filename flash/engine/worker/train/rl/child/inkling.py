"""Single-device, synchronous text GRPO in the isolated Inkling interpreter."""

import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import PreTrainedTokenizerFast

from flash.core.catalog import INKLING_MAX_CONTEXT
from flash.core.policy_loss import DEFAULT_LOSS_AGG_MODE, DEFAULT_POLICY_LOSS
from flash.engine.support.verl_checkpoint import INKLING_GRPO_STATE_FORMAT
from flash.engine.worker.train.core.child import preemption
from flash.engine.worker.train.core.child.readiness import publish_ready
from flash.engine.worker.train.core.rollout.contract import digest
from flash.engine.worker.train.rl.child.inkling_policy import backward_group, sample_group
from flash.engine.worker.train.rl.child.inkling_reward import InklingReward
from flash.engine.worker.train.rl.child.metrics import _metric_line
from flash.engine.worker.train.sft.child.inkling import _checkpoint, _restore
from flash.engine.worker.train.sft.child.inkling_model import load_model


def _options(config):
    if (
        config.get("dp_cards", 1) != 1
        or config.get("prompts_per_step", 1) != 1
        or config.get("ppo_epochs", 1) != 1
        or config.get("rollout_mode", "sync") != "sync"
        or config.get("multi_turn")
        or config.get("multimodal")
        or config.get("tools")
        or config.get("stop_sequences")
        or config.get("structured_outputs")
        or config.get("kl_coef", 0) != 0
        or config.get("policy_loss", DEFAULT_POLICY_LOSS) != DEFAULT_POLICY_LOSS
        or config.get("loss_agg_mode", DEFAULT_LOSS_AGG_MODE) != DEFAULT_LOSS_AGG_MODE
        or config["loss_horizon"] not in ("micro_batch", "max_response")
    ):
        raise ValueError("unsupported Inkling GRPO configuration")
    opts = SimpleNamespace(**config)
    opts.total_steps = opts.steps
    opts.checkpoint_format = INKLING_GRPO_STATE_FORMAT
    opts.lora_adapter_path = config.get("warmstart_adapter")
    if (
        not 2 <= opts.group_size <= 8
        or not 1 <= opts.lora_rank <= 64
        or not 0 < opts.temperature < math.inf
        or opts.top_p != 1.0
        or not 0 < opts.lr < math.inf
        or not 0 <= opts.resume_step <= opts.steps
        or opts.steps < 1
        or opts.save_freq < 1
        or not 0 < opts.max_completion < opts.engine_len <= INKLING_MAX_CONTEXT
        or not opts.prompts
        or any(
            not 0 < len(p["prompt_ids"]) <= opts.engine_len - opts.max_completion
            for p in opts.prompts
        )
    ):
        raise ValueError("invalid Inkling GRPO schedule or sampling configuration")
    return opts


def _optimizer(opts, params, device):
    # The parent shuffles prompts before rendering. The completed step is the
    # sampler cursor; reject recovery under a different ordering or objective.
    signature = digest(
        [
            [p["prompt_ids"] for p in opts.prompts],
            opts.group_size,
            opts.max_completion,
            opts.temperature,
            opts.loss_horizon,
            opts.mask_truncated_completions,
            opts.lora_rank,
            opts.lora_alpha,
            opts.lr,
        ]
    )
    optimizer = torch.optim.AdamW(
        [{"params": params, "inkling_grpo": signature}],
        lr=opts.lr,
        weight_decay=0.0,
        fused=device.type == "cuda",
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    return optimizer, scheduler, signature


def _step(opts, model, tokenizer, reward, policy_version):
    index = policy_version % len(opts.prompts)
    prompt = opts.prompts[index]["prompt_ids"]
    reward.register(
        step=policy_version + 1,
        index=index,
        count=opts.group_size,
        prompt_ids=prompt,
        temperature=opts.temperature,
        max_tokens=opts.max_completion,
        policy_version=policy_version,
    )
    group = sample_group(
        model,
        tokenizer,
        prompt,
        group_size=opts.group_size,
        max_completion=opts.max_completion,
        temperature=opts.temperature,
    )
    rewards = reward.score(group)
    return backward_group(
        model,
        prompt,
        group,
        rewards,
        temperature=opts.temperature,
        mask_truncated=opts.mask_truncated_completions,
        fixed_horizon=opts.max_completion if opts.loss_horizon == "max_response" else None,
    )


def _emit(step, metrics):
    record = {"step": step, "data": metrics}
    if path := os.environ.get("VERL_FILE_LOGGER_PATH"):
        with Path(path).open("a", encoding="utf-8") as journal:
            journal.write(json.dumps(record, allow_nan=False) + "\n")
    print(_metric_line(record), flush=True)


def train(config, model, tokenizer, reward, run=None):
    opts = _options(config)
    params = [p for p in model.parameters() if p.requires_grad]
    device = params[0].device
    optimizer, scheduler, signature = _optimizer(opts, params, device)
    _restore(opts, model, optimizer, scheduler, device)
    if optimizer.param_groups[0].get("inkling_grpo") != signature:
        raise ValueError("Inkling GRPO recovery prompt or policy mismatch")
    publish_ready(opts)
    for policy_version in range(opts.resume_step, opts.steps):
        start = time.monotonic()
        step = policy_version + 1
        optimizer.zero_grad(set_to_none=True)
        metrics = _step(opts, model, tokenizer, reward, policy_version)
        metrics["actor/grad_norm"] = 0.0
        # Adam momentum would move parameters even with explicit zero gradients.
        if not metrics["flash/update_skipped"]:
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            metrics["actor/grad_norm"] = norm.item()
            optimizer.step()
            scheduler.step()
        metrics["timing_s/step"] = time.monotonic() - start
        _emit(step, metrics)
        _checkpoint(opts, step, model, optimizer, scheduler, device)
        if run is not None:
            run.log(metrics, step=step)


def main():
    config = json.loads(Path(sys.argv[1]).read_text())
    opts = _options(config)
    if torch.cuda.device_count() != 1:
        raise ValueError("Inkling GRPO requires one GPU")
    torch.manual_seed(opts.seed)
    tokenizer = PreTrainedTokenizerFast.from_pretrained(opts.model_path, local_files_only=True)
    reward = InklingReward(
        tokenizer,
        model_path=opts.model_path,
        run_id=opts.rollout_run_id,
        template_kwargs=opts.rollout_template_kwargs,
        mask_truncated=opts.mask_truncated_completions,
    )
    model = load_model(config)
    run = None
    if config.get("wandb"):
        import wandb

        run = wandb.init(project=opts.project_name, name=opts.experiment_name)
        print(
            "FLASH_WANDB_LINK", json.dumps({"wandb_url": run.url, "wandb_id": run.id}), flush=True
        )
    try:
        with preemption.sigterm_records_notice(preemption.notice_path(), source="inkling-grpo"):
            train(config, model, tokenizer, reward, run)
    finally:
        if run is not None:
            run.finish()
    print(f"Inkling GRPO peak allocated GiB: {torch.cuda.max_memory_allocated() / 2**30:.3f}")


if __name__ == "__main__":
    main()
