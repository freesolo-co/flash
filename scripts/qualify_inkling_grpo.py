"""Run `python -m scripts.qualify_inkling_grpo /weights` in the native overlay.

The caller supplies the pinned local snapshot. No artifact store, Hub, W&B or
worker credentials: only the localhost reward bridge and two fresh child processes.
"""

import argparse
import math
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from flash.core.catalog import INKLING_ID, INKLING_MAX_CONTEXT, INKLING_REVISION
from flash.core.spec import EnvironmentSpec, GpuSpec, JobSpec, TrainSpec
from flash.engine.worker.io import artifacts, heartbeat
from flash.engine.worker.runtime.state import WorkerConfig, WorkerContext
from flash.engine.worker.train.core.rollout.contract import digest
from flash.engine.worker.train.entry import rl_train
from flash.engine.worker.train.entry import rl_train_runner as runner
from flash.engine.worker.train.rl.launch import inputs

_GROUP = 4
_LIMIT = 20


class _Digits:
    def __init__(self):
        self.samples = {}

    def dataset(self):
        return [{"id": "digits"}]

    def prompt_messages(self, example):
        question = (
            "Choose six random digits, separated by spaces. Return only the digits and spaces."
        )
        return [{"role": "user", "content": question}]

    def reward(self, text, example, state):
        ctx = state["rollout_context"]
        (turn,) = ctx.turns
        step, ordinal = ctx.optimizer_step, ctx.rollout_ordinal
        assert example == {"id": "digits"}
        assert ctx.sample_index == 0
        assert (step, ordinal) not in self.samples
        assert ctx.policy.base_revision == INKLING_REVISION
        assert ctx.policy.policy_version == step - 1
        assert ctx.logprob_definition == "processed_logprobs"
        assert 0 < len(turn.token_ids) == len(turn.token_logprobs) <= _LIMIT
        assert turn.sampling["temperature"] == 1.0
        assert turn.sampling["max_tokens"] == _LIMIT
        digits = [int(c) for c in text if c in "0123456789"]
        score = sum(digits) / (9 * len(digits)) if digits else -1.0
        # Only compare fingerprints: the sampler's run id must change on recovery,
        # but the actual tokens, behavior scores and grading must be reproducible.
        self.samples[step, ordinal] = (ctx.policy.run_id, digest(ctx.encode()["turns"]), score)
        return score


def _inputs(model_path, context):
    from transformers import PreTrainedTokenizerFast

    tok = PreTrainedTokenizerFast.from_pretrained(model_path, local_files_only=True)
    # Bind the worker's catalog lookups to this externally staged snapshot.
    with (
        patch.object(artifacts, "load_tokenizer", return_value=tok),
        patch.object(inputs, "model_max_position_embeddings", return_value=INKLING_MAX_CONTEXT),
    ):
        inp = inputs._resolve_grpo_inputs(context=context)
    assert inp["steps"] == 2
    assert inp["max_completion"] == _LIMIT
    assert not inp["mask_truncated_completions"]
    assert inp["group_size"] == _GROUP
    (prompt,) = inp["prompts"]
    assert prompt["rendered"] == tok.apply_chat_template(
        prompt["prompt"], tokenize=False, add_generation_prompt=True, reasoning_effort="none"
    ), "managed GRPO did not render Inkling's zero-effort prompt"
    # Native zero effort can still spend the entire short budget reasoning.
    # Prefill just the assistant text header, as in the digit stress probe.
    header = "<|message_model|><|content_text|>"
    prompt["rendered"] += header
    prompt["prompt_ids"] += tok.encode(header, add_special_tokens=False)
    prompt["prompt_len"] = len(prompt["prompt_ids"])
    return inp


def _files(workdir, prompts, prior):
    runtime = workdir / "runtime"
    runtime.mkdir(parents=True)
    local = workdir / "ckpt"
    local.mkdir()
    if prior is not None:
        # Only step one crosses the attempt boundary, never a final checkpoint,
        # launch config, journal or readiness marker from the reference run.
        shutil.copytree(prior / "global_step_1", local / "global_step_1")
        (local / "latest_checkpointed_iteration.txt").write_text("1")
    return {
        "workdir": str(workdir),
        "runtime_dir": str(runtime),
        "local_dir": str(local),
        "resume_step": int(prior is not None),
        "readiness_path": runner.readiness_file(str(runtime)),
        "rank_device_claims": str(runtime / "rank_device_claims.txt"),
        "launch_config_path": str(runtime / "flash_grpo_launch_config.json"),
        "rollout_examples": [p["example"] for p in prompts],
        "message_prompts": [p["prompt"] for p in prompts],
    }


def _attempt(model_path, workdir, prior=None):
    start = time.time()
    spec = JobSpec(
        model=INKLING_ID,
        model_revision=INKLING_REVISION,
        algorithm="grpo",
        environment=EnvironmentSpec(id="local/digits"),
        gpu=GpuSpec(spot=True),
        train=TrainSpec(
            epochs=2,
            max_steps=2,
            save_at_steps=(1, 2),
            prompts_per_step=1,
            group_size=_GROUP,
            max_context_tokens=256,
            max_completion_tokens=_LIMIT,
            temperature=1.0,
            mask_truncated_completions=False,
            lora_rank=8,
            learning_rate=1e-4,
        ),
    )
    env = _Digits()
    context = WorkerContext(
        WorkerConfig(spec=spec, run_mode="grpo", phase="grpo", seed=spec.seed), active_env=env
    )
    inp = _inputs(model_path, context)
    files = _files(workdir, inp["prompts"], prior)
    resume = files["resume_step"]
    state = runner._StepMetricState(resume_step=resume)
    runtime = runner._start_reward_runtime(
        inp, env, inp["tok"], inp["prompts"], files, context=context
    )
    try:
        cfg = rl_train._configure_inkling(inp, files, str(model_path), start, {}, context=context)
        assert cfg["expected_steps"] == 2
        assert "wandb" not in cfg["loggers"]
        runner._arm_signal_guard(state, inp, files, runtime)
        child_env = runner._build_rl_child_env(
            inp, files, cfg["loggers"], runtime.reward_url, context=context
        )
        rc = runner._execute_rl_child(
            python_bin=sys.executable,
            overrides=cfg["overrides"],
            env_for_verl=child_env,
            inp=inp,
            state=state,
            reward_runtime=runtime,
            _reward_observability=dict,
            files=files,
            context=context,
        )
        runner._validate_rl_child(rc, state, resume, 2, None, files=files, reward_runtime=runtime)
        assert runtime.faults.faults == 0
        assert runtime.faults.scored == _GROUP * (2 - resume)
    finally:
        context.phase_timings.stop_billing()
        runtime.server.shutdown()
        context.close()
    steps = range(resume + 1, 3)
    assert set(env.samples) == {(step, i) for step in steps for i in range(_GROUP)}
    assert len({entry[0] for entry in env.samples.values()}) == 1
    for row, step, observed in zip(
        state.rollout_identity_evidence["steps"], steps, state.reward_history, strict=True
    ):
        assert row["optimizer_step"] == step
        assert row["registered"] == row["observed"]
        assert row["observed"]["count"] == _GROUP
        scores = [env.samples[step, i][2] for i in range(_GROUP)]
        assert min(scores) < max(scores)
        assert state.grad_norms[step] > 0
        assert math.isclose(observed, sum(scores) / _GROUP, abs_tol=1e-6)
    local = Path(files["local_dir"])
    assert (local / "latest_checkpointed_iteration.txt").read_text().strip() == "2"
    return local, env.samples


def _compare(reference, replay):
    import torch
    from safetensors.torch import load_file

    def adapter(root, step):
        return load_file(root / f"global_step_{step}" / "huggingface" / "adapter_model.safetensors")

    def state(root):
        return torch.load(
            root / "global_step_2" / "training_state.pt", map_location="cpu", weights_only=True
        )

    first, final = adapter(reference, 1), adapter(reference, 2)
    assert first.keys() == final.keys()
    assert all(torch.isfinite(p).all() for p in final.values())
    assert any(not torch.equal(final[k], value) for k, value in first.items())
    torch.testing.assert_close(final, adapter(replay, 2), atol=0, rtol=0)
    baseline, restored = state(reference), state(replay)
    assert baseline["step"] == baseline["total_steps"] == 2
    assert baseline["optimizer"]["state"]
    # Parameter groups contain nonnumeric policy signatures.
    assert baseline["optimizer"].pop("param_groups") == restored["optimizer"].pop("param_groups")
    torch.testing.assert_close(baseline, restored, atol=0, rtol=0)


def qualify(snapshot):
    if not __debug__:
        raise RuntimeError("Do not disable qualification assertions")
    snapshot = Path(snapshot).resolve(strict=True)
    if not snapshot.is_dir():
        raise ValueError("expected a directory containing the pinned Inkling snapshot")
    with (
        tempfile.TemporaryDirectory(prefix="inkling-grpo-") as tmp,
        patch.dict(os.environ, HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", WANDB_API_KEY=""),
        patch.object(heartbeat, "_heartbeat_upload_due", return_value=False),
        patch.object(runner, "sample_completion_text", return_value="[redacted]"),
    ):
        root = Path(tmp)
        path = root / "snapshots" / INKLING_REVISION
        path.parent.mkdir()
        path.symlink_to(snapshot, target_is_directory=True)
        reference, samples = _attempt(path, root / "reference")
        replay, resumed = _attempt(path, root / "resumed", reference)
        for key, (run_id, fingerprint, reward) in resumed.items():
            old_id, old_fingerprint, old_reward = samples[key]
            assert run_id != old_id
            assert fingerprint == old_fingerprint
            assert reward == old_reward
        _compare(reference, replay)
    print("Inkling managed GRPO passed: 12 scored rollouts, 2 steps, exact fresh-process replay")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    qualify(parser.parse_args().snapshot)
