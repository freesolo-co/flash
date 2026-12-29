"""verl-backed grpo training path for the fine-tuning worker.

verl runs in a separate interpreter because its torch/vllm pins conflict with flash. rewards
cross a localhost rpc bridge into flash's live env.

supports non-tool, single/multi-turn, text/multimodal grpo. function-calling tool envs raise.
"""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
from uuid import uuid4

import flash.engine.worker.io.artifacts as _worker_hf
import flash.engine.worker.io.heartbeat as _worker_heartbeat
import flash.engine.worker.train.core.lifecycle.finalize as _worker_finalize
from flash.core.inkling import INKLING_ID
from flash.engine.plan.steps import final_save_due
from flash.engine.worker.io.heartbeat import liveness_heartbeat
from flash.engine.worker.model.packing import model_is_gdn_hybrid
from flash.engine.worker.perf import gpu_diagnostics
from flash.engine.worker.runtime.phases import training_phase
from flash.engine.worker.runtime.state import WorkerContext
from flash.engine.worker.train.entry.backend_common import (
    fused_ce_backend,
    gdn_probe_module,
    probe_verl_capabilities,
    reap_stragglers,
    require_gdn_boundary_resets,
    resolve_blackwell_attention_backends,
    resolve_rollout_enforce_eager,
    resolve_verl_python,
    rollout_fp8_kv,
    verl_device_capability,
)
from flash.engine.worker.train.entry.rl_train_runner import (
    _announce_training,
    _arm_signal_guard,
    _build_rl_child_env,
    _execute_rl_child,
    _export_final_adapter,
    _initialize_teardown_state,
    _prepare_final_adapter,
    _prepare_rl_inputs,
    _prepare_rl_runtime,
    _resolve_training_settings,
    _start_resume_uploader,
    _step_timing_fields,
    _StepMetricState,
    _validate_rl_child,
    _write_rl_launch_config,
)
from flash.engine.worker.train.entry.sft_train import _cached_model_path
from flash.engine.worker.train.rl.launch.verl_config import (
    _build_verl_train_notes,
    _build_verl_training_cfg,
    build_verl_overrides,
)


def _write_terminal_metadata(
    *,
    inp,
    prompts,
    adapter_dir,
    steps_run,
    train_wall,
    setup_seconds,
    state,
    resume_step,
    download_seconds,
    device_peak_gpu_gb,
    fp8_kv,
    project_name,
    loggers,
    experiment_name,
    reward_runtime,
    gdn_hybrid,
    context: WorkerContext,
    token_budget: int | None = None,
):
    metrics_last = state.metrics_last
    _worker_heartbeat.heartbeat(
        "rl_trained",
        train_wall=train_wall,
        step=steps_run,
        gpu=gpu_diagnostics(),
        metrics_last=list(metrics_last),
        context=context,
    )
    _worker_finalize.write_train_meta(
        phase="rl",
        adapter_dir=adapter_dir,
        model_id=inp["model_id"],
        train_wall=train_wall,
        setup_seconds=setup_seconds,
        train_tokens=0,
        # carry the completed step, as the sft finalizers already do. without it the
        # rl_train_done and done heartbeats land stepless and overwrite the stepped rl_trained ping
        # above, so a cancel arriving between here and DONE reprices a fully trained run at zero
        # steps (actual_steps_run returns 0 for a non-training stage with no step).
        step=steps_run,
        heartbeat_fields={"metrics_last": list(metrics_last)},
        generated_tokens=int(
            sum(state.resp_len_history)
            / max(1, len(state.resp_len_history))
            * steps_run
            * inp["prompts_per_step"]
            * inp["group_size"]
        )
        if state.resp_len_history
        else 0,
        notes=_build_verl_train_notes(
            inp,
            steps_run=steps_run,
            retained_prompts=len(prompts),
            reward_history=state.reward_history,
            loss_curve=state.loss_curve,
            resumed=bool(resume_step),
            download_seconds=download_seconds,
            device_peak_gpu_gb=device_peak_gpu_gb,
            fp8_kv=fp8_kv,
            wandb_project=project_name if "wandb" in loggers else None,
            wandb_run_name=experiment_name if "wandb" in loggers else None,
            wandb_url=reward_runtime.wandb_link.get("wandb_url"),
            wandb_id=reward_runtime.wandb_link.get("wandb_id"),
            reward_bridge_batching=not inp["multi_turn"],
            gdn_boundary_resets=gdn_hybrid or None,
            rollout_identity_evidence=state.rollout_identity_evidence,
            advantage_spread_history=state.adv_spread_history,
            advantage_bounds=state.advantage_bounds_evidence,
            grad_norm_evidence=state.grad_norm_evidence,
            ppo_max_token_len_per_gpu=token_budget,
            multi_turn_accounting=(
                reward_runtime.multi_turn_bridge.turn_accounting()
                if reward_runtime.multi_turn_bridge is not None
                else None
            ),
            context=context,
        ),
        context=context,
    )


def _configure_inkling(inp, files, model_path, t_start, caps, *, context):
    steps, loggers, project, experiment, _ = _resolve_training_settings(inp, caps, context=context)
    # Only token IDs cross the process boundary. Answers, scorers and environment
    # secrets stay in the managed reward server.
    fields = (
        "steps",
        "group_size",
        "max_completion",
        "engine_len",
        "temperature",
        "top_p",
        "lr",
        "lora_rank",
        "lora_alpha",
        "seed",
        "save_freq",
        "save_at_steps",
        "loss_horizon",
        "zero_signal_abort_steps",
        "mask_truncated_completions",
        "warmstart_adapter",
        "prompts_per_step",
        "dp_cards",
        "ppo_epochs",
        "rollout_mode",
        "policy_loss",
        "loss_agg_mode",
        "kl_coef",
        "multi_turn",
        "multimodal",
        "stop_sequences",
        "structured_outputs",
    )
    data = {k: inp[k] for k in fields}
    data.update(
        prompts=[{"prompt_ids": p["prompt_ids"]} for p in inp["prompts"]],
        model_path=str(model_path),
        local_dir=files["local_dir"],
        resume_step=files["resume_step"],
        readiness_path=files["readiness_path"],
        checkpoint_published_dir=os.path.join(files["local_dir"], ".published"),
        rollout_run_id=uuid4().hex,
        rollout_template_kwargs={"reasoning_effort": "high" if context.config.thinking else "none"},
        wandb="wandb" in loggers,
        project_name=project,
        experiment_name=experiment,
    )
    Path(files["launch_config_path"]).write_text(
        json.dumps(data, allow_nan=False), encoding="utf-8"
    )
    files["expected_components"] = ("runtime-ready",)
    setup, start = _announce_training(t_start, data, context=context)
    return {
        "expected_steps": steps,
        "loggers": loggers,
        "project_name": project,
        "experiment_name": experiment,
        "fp8_kv": False,
        "overrides": [],
        "setup_seconds": setup,
        "token_budget": inp["engine_len"],
        "t_train": start,
    }


def _configure_rl_child(
    *,
    inp,
    files,
    model_path_for_verl,
    t_start,
    gdn_hybrid,
    gdn_module,
    caps,
    context: WorkerContext,
):
    # raises when a gdn child cannot honor resets: the padded fallback cannot complete a step on
    # verl's fsdp engine, so the final plugin config must carry the proven model type or stop here.
    gdn_reset_arch = require_gdn_boundary_resets(caps, gdn_module)
    expected_steps, loggers, project_name, experiment_name, cc_ok = _resolve_training_settings(
        inp, caps, context=context
    )
    _write_rl_launch_config(
        inp,
        files,
        gdn_reset_arch=gdn_reset_arch,
        loggers=loggers,
    )
    # reuse the gdn answer resolved above rather than re-probing; see gdn_hybrid. a gdn hybrid keeps
    # fp8 only when the catalog pins its engine resident -- see rollout_fp8_kv for why sleep is the
    # thing that actually crashes, not gdn.
    fp8_kv = rollout_fp8_kv(cc_ok, gdn_hybrid, inp["model_id"])
    # one capability probe, both rollout decisions below. asked of the verl interpreter, whose
    # torch/vllm stack is the one that has to run the rollout.
    verl_cc = verl_device_capability(caps)
    # blackwell needs both rollout attention backends pinned; vllm 0.19.1's own defaults pick
    # flash-attn, which is PTX-unreliable on sm120 (silent empty rollouts) and routes the ViT
    # into an unimportable CUTE kernel on sm100/sm120. no-op off blackwell.
    attention_backend, mm_encoder_attn_backend = resolve_blackwell_attention_backends(caps, verl_cc)
    # sm86 is the one arch whose vllm 0.19.1 graph capture is a measured failure (completions
    # repeat to the token cap without emitting EOS), so only it runs the rollout eagerly. see
    # resolve_rollout_enforce_eager for the per-arch evidence and why one knob is enough.
    enforce_eager = resolve_rollout_enforce_eager(verl_cc)
    cfg = _build_verl_training_cfg(
        inp,
        train_files=files["train_pq"],
        val_files=files["val_pq"],
        model_path=model_path_for_verl,
        thinking=bool(context.config.thinking),
        loggers=loggers,
        fp8_kv=fp8_kv,
        enforce_eager=enforce_eager,
        attention_backend=attention_backend,
        mm_encoder_attn_backend=mm_encoder_attn_backend,
        reward_path=files["reward_py"],
        local_dir=files["local_dir"],
        project_name=project_name,
        experiment_name=experiment_name,
        gpu_type=(context.config.spec.gpu.type if context.config.spec else ""),
        # the authored knobs the allocator sized this run's shape from, so the zero-2 gate the
        # worker applies is the same one the allocator admitted the shape under.
        train_spec=(context.config.spec.train if context.config.spec else None),
        # the ranks verl will actually run, not the cards rented: with ulysses pinned off every rank
        # is a dp rank, and verl chunks the step's sequences across them with an exact-divisibility
        # assert. a wider launch than the sequences divide aborts at step 0 on a paid box. resolved
        # in `_resolve_grpo_inputs` so the resume probe compares against this same width.
        n_gpus=int(inp["dp_cards"]),
        # resolved from the out-of-process capability probe, never by opening cuda in this
        # parent -- see fused_ce_backend.
        ce_backend=fused_ce_backend(caps),
    )
    setup_seconds, t_train = _announce_training(t_start, cfg, context=context)
    return {
        "expected_steps": expected_steps,
        "loggers": loggers,
        "project_name": project_name,
        "experiment_name": experiment_name,
        "fp8_kv": fp8_kv,
        "overrides": build_verl_overrides(cfg),
        "setup_seconds": setup_seconds,
        "token_budget": cfg["max_token_len_per_gpu"],
        "t_train": t_train,
    }


def _shutdown_rl_runtime(resume_uploader, gpu_sampler, reward_runtime) -> float | None:
    # drain before the reward server goes down: on a cancel or crash the last completed checkpoint
    # is exactly the one a retry needs, so it is worth uploading on the way out.
    if resume_uploader is not None:
        with contextlib.suppress(Exception):
            resume_uploader.stop()
    device_peak_gpu_gb = None
    if gpu_sampler is not None:
        with contextlib.suppress(Exception):
            device_peak_gpu_gb = gpu_sampler.stop_gb()
    # bridge first: the scoring thread is what the server's routes block on, so stopping the server
    # before it would strand a scoring episode on an event nothing will ever set.
    if reward_runtime.multi_turn_bridge is not None:
        with contextlib.suppress(Exception):
            reward_runtime.multi_turn_bridge.shutdown()
    try:
        reward_runtime.server.shutdown()
    finally:
        # Reap at every job boundary, even if reward-server cleanup fails.
        with contextlib.suppress(Exception):
            reap_stragglers()
    return device_peak_gpu_gb


def _publish_rl_result(
    files,
    configured,
    expected_steps,
    metrics_last,
    env_for_verl,
    inp,
    python_bin,
    resume_uploader,
    preprocessor,
    *,
    context: WorkerContext,
):
    actor_dir, adapter_dir, steps_run, train_wall = _prepare_final_adapter(
        files["local_dir"], configured["t_train"], context=context
    )
    if steps_run < expected_steps:
        raise RuntimeError(
            f"grpo completed {steps_run}/{expected_steps} requested optimizer updates"
        )
    with liveness_heartbeat(
        "rl_finalizing",
        progress=lambda: steps_run,
        fields=lambda: {"metrics_last": list(metrics_last)},
        progress_step=True,
        keepalive=True,
        context=context,
    ):
        _worker_hf.upload_artifact_file(
            env_for_verl["VERL_FILE_LOGGER_PATH"],
            "step_metrics.jsonl",
            required=True,
            context=context,
        )
        _export_final_adapter(
            actor_dir,
            adapter_dir,
            inp,
            python_bin,
            resume_uploader=resume_uploader,
            steps_run=steps_run,
        )
        preprocessor.save_pretrained(adapter_dir)
        _worker_hf.upload_artifact_folder(adapter_dir, "adapter", required=True, context=context)
        # preserve the final checkpoint only when exact save steps are not configured: with
        # save_at_steps set the customer asked for those steps and nothing else.
        if final_save_due(steps_run, inp["save_at_steps"]):
            _worker_hf.publish_deployable_checkpoint(adapter_dir, steps_run, context=context)
    return adapter_dir, steps_run, train_wall


def _prepare_rl_child(inp, files, model_path_for_verl, t_start, *, context):
    # provisioning and the cold verl capability probe can take minutes without step output. keep
    # liveness running so the stall watchdog does not fail healthy setup (#442). there is no
    # monotonic progress counter here, only the keepalive.
    with liveness_heartbeat("rl_configuring", context=context):
        python_bin = resolve_verl_python(
            files["workdir"], install_wandb=bool(os.environ.get("WANDB_API_KEY"))
        )
        gdn_hybrid = False
        if inp["model_id"] == INKLING_ID:
            from flash.engine.worker.train.sft.setup.inkling import provision_inkling_runtime

            python_bin, caps = provision_inkling_runtime(python_bin, files["workdir"])
            configured = _configure_inkling(
                inp, files, model_path_for_verl, t_start, caps, context=context
            )
        else:
            # gdn boundary resets need the child to have fla + causal_conv1d. resolve the model here
            # because the answer requires a hub/cache read the child must not repeat.
            gdn_hybrid = model_is_gdn_hybrid(inp["model_id"], inp["model_revision"])
            gdn_module = (
                gdn_probe_module(inp["model_id"], inp["model_revision"]) if gdn_hybrid else ""
            )
            # one child answers every independent capability question. each used to cost its own
            # interpreter, and the torch/verl import -- not the question -- was the price.
            with training_phase("capability_checks", context=context):
                caps = probe_verl_capabilities(python_bin, gdn_module)
            configured = _configure_rl_child(
                inp=inp,
                files=files,
                model_path_for_verl=model_path_for_verl,
                t_start=t_start,
                gdn_hybrid=gdn_hybrid,
                gdn_module=gdn_module,
                caps=caps,
                context=context,
            )
    return python_bin, configured, gdn_hybrid


def run_rl_train(*, context: WorkerContext):
    """grpo training on verl, output-compatible with run_rl. see module docstring for scope."""
    # env load, prompt render and tokenization run for minutes on a large split and emit nothing of
    # their own; without the wrap the provider sees silence from rl_start until rl_train_start.
    # (the warm-start adapter pull nested inside carries its own rl_adapter_loading wrap.)
    with liveness_heartbeat("rl_data_loading", context=context):
        t_start, inp, env, tok, preprocessor, prompts, download_seconds = _prepare_rl_inputs(
            context=context
        )
    # verl resolves model.path with HF_HUB_OFFLINE=1, so pass a real snapshot directory. bare ids can
    # miss pinned revisions or cache symlinks and fail after gpu rental. _cached_model_path handles
    # both and raises RetriableInfraError so the run can move to a healthy worker.
    model_path_for_verl = _cached_model_path(inp["model_id"], inp["model_revision"])
    files, reward_runtime = _prepare_rl_runtime(inp, env, tok, prompts, context=context)

    resume_uploader = gpu_sampler = device_peak_gpu_gb = None
    try:
        resume_uploader, gpu_sampler, device_peak_gpu_gb = _initialize_teardown_state()
        python_bin, configured, gdn_hybrid = _prepare_rl_child(
            inp, files, model_path_for_verl, t_start, context=context
        )
        expected_steps, loggers = configured["expected_steps"], configured["loggers"]
        _worker_heartbeat.heartbeat("rl_step", step=0, initial=True, context=context)
        state = _StepMetricState(resume_step=int(files["resume_step"]))
        resume_uploader = _start_resume_uploader(
            local_dir=files["local_dir"],
            resume_step=files["resume_step"],
            inp=inp,
            workdir=files["workdir"],
            python_bin=python_bin,
            preprocessor=preprocessor,
            metric_evidence=state,
            final_step=expected_steps,
            context=context,
        )
        # after the uploader: restoring a resume checkpoint installs its prior positive evidence.
        _arm_signal_guard(state, inp, files, reward_runtime)
        env_for_verl = _build_rl_child_env(
            inp, files, loggers, reward_runtime.reward_url, context=context
        )
        metrics_last = state.metrics_last

        def _progress():
            return state.progress["step"]

        def _reward_observability() -> dict:
            """return reward observability and measured pace for one heartbeat."""
            return {
                **reward_runtime.observability.heartbeat_fields(),
                **_step_timing_fields(inp, state, context=context),
            }

        with liveness_heartbeat(
            "rl_step",
            progress=_progress,
            fields=lambda: {"metrics_last": list(metrics_last), **_reward_observability()},
            progress_step=True,
            sample_off_thread=True,
            context=context,
        ):
            try:
                rc = _execute_rl_child(
                    python_bin=python_bin,
                    overrides=configured["overrides"],
                    env_for_verl=env_for_verl,
                    inp=inp,
                    state=state,
                    reward_runtime=reward_runtime,
                    _reward_observability=_reward_observability,
                    files=files,
                    context=context,
                )
            finally:
                # freeze the meter the moment the verl child exits: inside the liveness context,
                # whose exit can wait on an in-flight heartbeat upload, and before
                # _validate_rl_child drains required-save publication. neither is training time.
                context.phase_timings.stop_billing()
        _validate_rl_child(
            rc,
            state,
            files["resume_step"],
            expected_steps,
            resume_uploader,
            files=files,
            reward_runtime=reward_runtime,
        )
    finally:
        # also covers a child that raised before returning (idempotent).
        context.phase_timings.stop_billing()
        device_peak_gpu_gb = _shutdown_rl_runtime(resume_uploader, gpu_sampler, reward_runtime)

    adapter_dir, steps_run, train_wall = _publish_rl_result(
        files,
        configured,
        expected_steps,
        metrics_last,
        env_for_verl,
        inp,
        python_bin,
        resume_uploader,
        preprocessor,
        context=context,
    )
    _write_terminal_metadata(
        inp=inp,
        prompts=prompts,
        adapter_dir=adapter_dir,
        steps_run=steps_run,
        train_wall=train_wall,
        setup_seconds=configured["setup_seconds"],
        state=state,
        resume_step=files["resume_step"],
        download_seconds=download_seconds,
        device_peak_gpu_gb=device_peak_gpu_gb,
        fp8_kv=configured["fp8_kv"],
        project_name=configured["project_name"],
        loggers=loggers,
        experiment_name=configured["experiment_name"],
        reward_runtime=reward_runtime,
        gdn_hybrid=gdn_hybrid,
        context=context,
        token_budget=configured.get("token_budget"),
    )
