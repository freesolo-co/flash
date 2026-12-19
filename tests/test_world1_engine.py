"""world-size-1 verl engine without FSDP2 (world1.py) against the real FSDP2 engine, on CPU.

Every scenario builds Flash's real ``FlashFSDPEngine`` twice from the same tiny Qwen2 + LoRA, once
wrapped in FSDP2 (``fsdp_world1_unwrapped=False``) and once unwrapped, and requires BITWISE equal
gradients, updates, grad norms, log-probs, weight-sync tensors and checkpoints, including resume
across the two formats and the adapter export. Each scenario runs in its own interpreter because
it owns a gloo process group and installs a CPU platform into verl before verl reads it.

The scenarios need torch, peft and the pinned verl; the pure helper tests need torch and peft.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HAVE_TORCH = all(importlib.util.find_spec(name) for name in ("torch", "peft", "transformers"))
HAVE_VERL = HAVE_TORCH and importlib.util.find_spec("verl") is not None
needs_torch = pytest.mark.skipif(not HAVE_TORCH, reason="requires torch, peft and transformers")
needs_verl = pytest.mark.skipif(
    not HAVE_VERL, reason="requires the pinned upstream Verl environment"
)
ROOT = Path(__file__).resolve().parents[1]


def _scenario(name, tmp_path, port):
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")]),
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK="0",
        WORLD_SIZE="1",
        LOCAL_RANK="0",
        FLASH_CHECKPOINT_MODEL_ID="test/tiny",
        FLASH_CHECKPOINT_MODEL_REVISION="a" * 40,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    result = subprocess.run(
        [sys.executable, __file__, name, str(tmp_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-8000:]
    lines = [line for line in result.stdout.splitlines() if line.startswith("WORLD1_RESULT ")]
    assert lines, result.stdout[-4000:]
    return json.loads(lines[-1].removeprefix("WORLD1_RESULT ")), result.stdout


@needs_verl
@pytest.mark.parametrize(
    ("variant", "port"),
    [
        ("fresh", 29611),
        ("warmstart", 29612),
        ("reentrant", 29613),
        ("no_defer", 29614),
        ("moe", 29619),
    ],
)
def test_training_is_bitwise_identical_to_fsdp2(variant, tmp_path, port):
    out, stdout = _scenario(f"train:{variant}", tmp_path, port)
    assert "[flash-verl] world-size-1 engine runs without FSDP2" in stdout
    assert out["wrapped_type"].startswith("FSDP")
    assert out["unwrapped_type"] == "PeftModelForCausalLM"
    assert out["norms_fsdp2"] == out["norms_world1"]
    assert out["max_grad_diff"] == 0.0
    assert out["max_param_diff"] == 0.0
    assert out["max_logprob_diff"] == 0.0
    assert out["max_ref_logprob_diff"] == 0.0
    assert out["trainable_dtypes"] == (
        ["torch.float32"] if variant == "warmstart" else ["torch.bfloat16"]
    )
    assert out["grad_dtypes_equal"]
    assert bool(out["expert_lora"]) == (variant == "moe")


@needs_verl
def test_fp32_accumulation_is_what_makes_it_exact(tmp_path):
    # without FSDP2's fp32 micro-batch sum the same run drifts: the comparison is sensitive.
    out, _ = _scenario("train:fresh:no_accumulator", tmp_path, 29615)
    assert out["max_param_diff"] > 0.0


@needs_verl
def test_checkpoints_match_fsdp2_and_resume_across_formats(tmp_path):
    out, _ = _scenario("checkpoint", tmp_path, 29616)
    assert out["files_equal"], out["files"]
    assert out["stamps"] == [{"FSDP_version": 2, "world_size": 1}] * 2
    assert out["model_entries_equal"], out["model_entries"]
    assert out["optim_entries_equal"]
    assert out["compact_manifest_equal"]
    # every resume (same format and across formats) continues exactly like FSDP2 -> FSDP2.
    resumed = out.pop("resume_diffs")
    assert resumed.pop("no-load") > 0.0  # the load is what makes the continuations agree
    assert resumed == {"world1<-fsdp2": 0.0, "fsdp2<-world1": 0.0, "world1<-world1": 0.0}
    assert set(out["loaded_diffs"].values()) == {0.0}
    assert all(steps == [2.0] for steps in out["optimizer_steps"].values())
    assert out["adapter_export_equal"]


@needs_verl
def test_sft_export_after_resume_generates_with_fresh_peft_model(tmp_path):
    out, stdout = _scenario("sft_export", tmp_path, 29622)
    assert "[flash-verl] world-size-1 engine runs without FSDP2" in stdout
    assert out["resume_diff"] == 0.0
    assert out["adapter_tensors"] > 0
    assert out["logit_delta"] > 0.0
    assert len(out["generated"]) == 4


@needs_verl
def test_adamw_resume_uses_destination_kernels(tmp_path):
    out, _ = _scenario("adamw", tmp_path, 29620)
    assert out == ["fsdp2->fsdp2", "fsdp2->world1", "world1->fsdp2", "world1->world1"]


@needs_verl
def test_rollout_weight_sync_matches_fsdp2(tmp_path):
    out, _ = _scenario("weight_sync", tmp_path, 29617)
    assert out["names_equal"]
    assert out["peft_config_equal"]
    assert out["meta"]["world1"] == out["meta"]["fsdp2"]
    assert out["meta"]["world1"]["devices"] == ["cpu"]
    assert out["max_diff"] == 0.0
    assert out["copies_are_private"]


@needs_verl
def test_ineligible_engines_keep_fsdp2(tmp_path):
    out, stdout = _scenario("ineligible", tmp_path, 29618)
    assert out["fp32_base_type"].startswith("FSDP")
    assert "[flash-verl] keeping FSDP2 (parameter " in stdout
    assert out["disabled_type"].startswith("FSDP")


@needs_torch
def test_blocker_names_every_reason():
    import torch

    from flash.engine.worker.train.core.child.world1 import blocker

    ok = {
        "enabled": True,
        "world_size": 1,
        "strategy": "fsdp2",
        "forward_only": False,
        "is_lora": True,
        "ulysses_size": 1,
        "offload": False,
        "activation_offload": False,
        "qat": False,
        "merge_lora": False,
        "checkpoint_config": {"save_contents": ["model", "optimizer", "extra"]},
        "param_dtype": torch.bfloat16,
    }
    assert blocker(**ok) is None
    flips = {
        "enabled": False,
        "world_size": 2,
        "strategy": "fsdp",
        "forward_only": True,
        "is_lora": False,
        "ulysses_size": 2,
        "offload": True,
        "activation_offload": True,
        "qat": True,
        "merge_lora": True,
        "checkpoint_config": {"save_contents": ["model", "hf_model"]},
        "param_dtype": torch.float16,
    }
    for key, value in flips.items():
        assert blocker(**dict(ok, **{key: value})) is not None, key


@needs_torch
def test_dtype_blocker_allows_only_bf16_or_fp32_lora_linear():
    import torch
    from peft import LoraConfig, get_peft_model

    from flash.engine.worker.train.core.child.world1 import dtype_blocker

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(8, 8, bias=False)
            self.norm = torch.nn.LayerNorm(8)

    model = get_peft_model(Tiny(), LoraConfig(r=2, target_modules=["proj"]))
    for name, parameter in model.named_parameters():
        if "lora_" not in name:
            parameter.data = parameter.data.to(torch.bfloat16)
    assert dtype_blocker(model, torch.bfloat16) is None  # fp32 LoRA Linear weights are exact
    model.base_model.model.norm.weight.data = model.base_model.model.norm.weight.data.float()
    assert "norm.weight" in dtype_blocker(model, torch.bfloat16)


@needs_torch
def test_grad_accumulator_matches_fsdp2_order():
    """fp32 sum of deferred bf16 grads, final cast, then add into a grad already held."""
    import torch

    from flash.engine.worker.train.core.child.world1 import GradAccumulator

    torch.manual_seed(0)
    weight = torch.nn.Parameter(torch.randn(16, dtype=torch.bfloat16))
    accumulator = GradAccumulator([weight], torch.float32)
    grads = [torch.randn(16, dtype=torch.bfloat16) for _ in range(6)]

    def backward(grad):
        (weight * grad).sum().backward()

    backward(grads[0])  # a synced backward: FSDP2 holds this as the sharded grad
    accumulator.sync()
    for grad in grads[1:5]:
        with accumulator.no_sync():
            backward(grad)
        assert weight.grad is None
    backward(grads[5])
    accumulator.sync()
    total = grads[1].float()
    for grad in grads[2:6]:
        total += grad
    expected = grads[0] + total.to(torch.bfloat16)
    assert weight.grad.dtype == torch.bfloat16
    assert torch.equal(weight.grad, expected)
    accumulator.clear()
    assert not accumulator.sums
    assert not accumulator.held


@needs_torch
def test_input_casts_mirror_cast_forward_inputs():
    import torch

    from flash.engine.worker.train.core.child.world1 import install_input_casts

    seen = []

    class Probe(torch.nn.Module):
        def forward(self, x, *, scale, ids):
            seen.append((x.dtype, scale.dtype, ids.dtype))
            return x

    probe = Probe()
    handles = install_input_casts([probe], torch.bfloat16)
    probe(
        torch.ones(2), scale=torch.ones(1, dtype=torch.float64), ids=torch.ones(2, dtype=torch.long)
    )
    assert seen == [(torch.bfloat16, torch.bfloat16, torch.long)]
    for handle in handles:
        handle.remove()


@needs_torch
def test_owned_tensors_are_private_cpu_copies():
    import torch

    from flash.engine.worker.train.core.child.world1 import owned_tensors

    live = torch.zeros(3, dtype=torch.bfloat16)
    ((name, copy),) = owned_tensors({"a": live}.items())
    live.add_(1)
    assert name == "a"
    assert copy.device.type == "cpu"
    assert copy.dtype == torch.bfloat16
    assert torch.equal(copy, torch.zeros(3, dtype=torch.bfloat16))


@needs_torch
def test_without_manifest_only_complete_legacy_weights_can_load(tmp_path):
    from types import SimpleNamespace

    import torch

    from flash.engine.worker.train.core.child.compact_checkpoint import loading

    model = torch.nn.Linear(4, 4)
    manager = SimpleNamespace(model=model, rank=0)
    with loading(manager, tmp_path):
        model.load_state_dict(model.state_dict())
        with pytest.raises(RuntimeError, match="missing compact checkpoint manifest"):
            model.load_state_dict({"weight": model.weight}, strict=False)
    assert not model._load_state_dict_pre_hooks


@needs_torch
def test_stamp_fsdp2_rewrites_only_the_generation(tmp_path):
    from flash.engine.worker.train.core.child.world1 import stamp_fsdp2

    (tmp_path / "fsdp_config.json").write_text(json.dumps({"FSDP_version": 0, "world_size": 1}))
    stamp_fsdp2(str(tmp_path))
    assert json.loads((tmp_path / "fsdp_config.json").read_text()) == {
        "FSDP_version": 2,
        "world_size": 1,
    }
    (tmp_path / "fsdp_config.json").write_text(json.dumps({"FSDP_version": 0, "world_size": 2}))
    with pytest.raises(RuntimeError):
        stamp_fsdp2(str(tmp_path))


@needs_verl
def test_unwrapped_optimizer_keeps_verl_execution_policy(tmp_path):
    out, _ = _scenario("optimizer", tmp_path, 29621)
    assert out == [[None, None], [True, False], [False, True]]


@needs_torch
def test_adamw_load_policy_is_per_group_scoped_and_preserves_existing_hooks():
    import torch

    from flash.engine.worker.train.core.child.world1 import adamw_load_policy

    params = [torch.nn.Parameter(torch.zeros(2)) for _ in range(2)]
    optimizer = torch.optim.AdamW(
        [{"params": [params[0]], "foreach": True}, {"params": [params[1]], "fused": False}]
    )
    saved = torch.optim.AdamW([{"params": [p]} for p in params], fused=True).state_dict()
    seen = []

    def observe(opt, state):
        seen.append(state["param_groups"][0]["fused"])

    handle = optimizer.register_load_state_dict_pre_hook(observe)
    with adamw_load_policy(optimizer):
        optimizer.load_state_dict(saved)
    assert [(g["fused"], g["foreach"]) for g in optimizer.param_groups] == [
        (None, True),
        (False, None),
    ]

    def interrupt(opt, state):
        raise KeyboardInterrupt

    failure = optimizer.register_load_state_dict_pre_hook(interrupt)
    with pytest.raises(KeyboardInterrupt), adamw_load_policy(optimizer):
        optimizer.load_state_dict(saved)
    failure.remove()
    # Neither endpoint is world-1: the native file flags remain authoritative.
    with adamw_load_policy(optimizer, unwrapped=False):
        optimizer.load_state_dict(saved)
    assert all(g["fused"] is True and g["foreach"] is None for g in optimizer.param_groups)
    # The original hook still runs after both success and interruption.
    optimizer.load_state_dict(saved)
    handle.remove()
    assert seen == [True, True, True, True]
    assert all(g["fused"] is True and g["foreach"] is None for g in optimizer.param_groups)


@needs_torch
def test_saved_optimizer_step_is_on_the_cpu_like_fsdp2(monkeypatch):
    """fused AdamW keeps ``step`` on the gpu; the checkpoint must still hold FSDP2's cpu form."""
    import torch
    import torch.nn as nn

    from flash.engine.worker.train.core.child import world1

    module = nn.Linear(2, 2, bias=False)
    optimizer = torch.optim.AdamW(module.parameters(), lr=0.1)
    module(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    state = optimizer.state[module.weight]

    class DeviceStep(torch.Tensor):
        @property
        def is_cpu(self):
            return False

    state["step"] = state["step"].as_subclass(DeviceStep)
    monkeypatch.setattr(world1, "_shard", lambda mesh, value: ("sharded", value.shape))
    with world1.dtensor_save_hooks(module, optimizer, mesh=None):
        saved = optimizer.state_dict()
    entries = saved["state"][0]
    assert type(entries["step"]) is torch.Tensor
    assert entries["step"].item() == 1
    assert entries["exp_avg"] == ("sharded", module.weight.shape)
    # the live optimizer state is untouched: a mid-run save must not leave DTensor moments behind
    assert type(optimizer.state[module.weight]["step"]) is DeviceStep
    assert type(optimizer.state[module.weight]["exp_avg"]) is torch.Tensor


def test_runtime_option_defaults_off_and_round_trips():
    from flash.engine.worker.train.core.child.options import RuntimeOptions

    assert RuntimeOptions("grpo", 1, "ready").fsdp_world1_unwrapped is False
    on = RuntimeOptions("sft", 1, "ready", fsdp_world1_unwrapped=True, chalk_kernels=True)
    assert RuntimeOptions.decode(on.encode()).fsdp_world1_unwrapped is True


# --------------------------------------------------------------------------------------------
# scenario harness (runs in a child interpreter)
# --------------------------------------------------------------------------------------------


def _install_cpu_platform():
    import contextlib
    import types

    import torch
    from verl.plugin.platform import PlatformBase, set_platform

    module = types.SimpleNamespace(
        empty_cache=lambda: None,
        synchronize=lambda *a: None,
        current_device=lambda: "cpu",
        is_available=lambda: False,
        manual_seed=lambda s: None,
        manual_seed_all=lambda s: None,
        set_device=lambda i: None,
        device_count=lambda: 1,
        memory_allocated=lambda *a: 0,
        memory_reserved=lambda *a: 0,
        max_memory_allocated=lambda *a: 0,
        mem_get_info=lambda *a: (0, 0),
    )

    class CPUPlatform(PlatformBase):
        device_name = "cpu"
        vendor_name = "cpu"
        device_module = module

        def is_available(self):
            return False

        def current_device(self):
            return "cpu"

        def device_count(self):
            return 1

        def set_device(self, index):
            pass

        def synchronize(self, index=None):
            pass

        def manual_seed(self, seed):
            torch.manual_seed(seed)

        def manual_seed_all(self, seed):
            torch.manual_seed(seed)

        def set_allocator_settings(self, settings):
            pass

        def empty_cache(self):
            pass

        def get_device_capability(self, index=0):
            return (None, None)

        def communication_backend_name(self):
            return "gloo"

        def visible_devices_envvar(self):
            return "CUDA_VISIBLE_DEVICES"

        def ray_resource_name(self):
            return "GPU"

        def get_device_uuid(self, device_id):
            return "cpu"

        def cudart(self):
            return None

        def is_ipc_supported(self):
            return False

        def nvtx_range(self, msg):
            return contextlib.nullcontext()

        def profiler_start(self):
            pass

        def profiler_stop(self):
            pass

        def ray_noset_envvars(self):
            return []

    set_platform(CPUPlatform())


class _Harness:
    def __init__(self, root, *, moe=False):
        import torch
        import torch.distributed as dist
        from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM

        self.root = Path(root)
        dist.init_process_group("gloo")
        shape = {
            "vocab_size": 128,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "max_position_embeddings": 128,
            "tie_word_embeddings": False,
        }
        torch.manual_seed(0)
        self.model_path = str(self.root / "model")
        if moe:
            # fused experts take LoRA through PEFT target_parameters, as the MoE Flash models do.
            config = Qwen3MoeConfig(
                **shape, moe_intermediate_size=32, num_experts=4, num_experts_per_tok=2, head_dim=16
            )
            Qwen3MoeForCausalLM(config).save_pretrained(self.model_path)
            self.target_parameters = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]
        else:
            Qwen2ForCausalLM(Qwen2Config(**shape)).save_pretrained(self.model_path)
            self.target_parameters = None
        self.adapter_path = None

    def make_adapter(self):
        """a published fp32 adapter with nonzero B, as a warm start loads it."""
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM

        torch.manual_seed(5)
        base = AutoModelForCausalLM.from_pretrained(self.model_path, dtype=torch.float32)
        peft_model = get_peft_model(
            base, LoraConfig(r=4, lora_alpha=8, target_modules="all-linear", task_type="CAUSAL_LM")
        )
        for name, parameter in peft_model.named_parameters():
            if "lora_B" in name:
                torch.nn.init.normal_(parameter, std=0.02)
        self.adapter_path = str(self.root / "adapter")
        peft_model.save_pretrained(self.adapter_path)

    def build(
        self,
        unwrapped,
        *,
        reentrant=False,
        kl_ref=False,
        defer=True,
        model_dtype="bfloat16",
        rank=4,
        optimizer_options=None,
        algorithm="grpo",
    ):
        import torch
        from verl.trainer.config import CheckpointConfig
        from verl.workers.config import FSDPOptimizerConfig

        from flash.engine.worker.train.core.child.configuration import (
            FlashEngineConfig,
            FlashModelConfig,
        )
        from flash.engine.worker.train.core.child.engine import FlashFSDPEngine
        from flash.engine.worker.train.core.child.options import RuntimeOptions

        options = RuntimeOptions(
            algorithm,
            10,
            "ready",
            chalk_kernels=unwrapped,
            fsdp_world1_unwrapped=unwrapped,
            reentrant_checkpointing=reentrant,
            kl_ref_adapter=kl_ref,
        ).encode()
        model_config = FlashModelConfig(
            path=self.model_path,
            load_tokenizer=False,
            override_config={"attn_implementation": "sdpa"},
            use_remove_padding=False,
            lora_rank=rank,
            lora_alpha=2 * rank,
            target_modules="all-linear",
            target_parameters=self.target_parameters,
            lora_adapter_path=self.adapter_path,
            enable_gradient_checkpointing=True,
            runtime_options=options,
        )
        engine_config = FlashEngineConfig(
            forward_only=False,
            strategy="flash_fsdp2",
            model_dtype=model_dtype,
            use_dynamic_bsz=False,
            micro_batch_size_per_gpu=1,
            max_token_len_per_gpu=128,
            use_no_sync_for_gradient_accumulation=defer,
        )
        engine = FlashFSDPEngine(
            model_config=model_config,
            engine_config=engine_config,
            optimizer_config=FSDPOptimizerConfig(
                lr=1e-2,
                lr_scheduler_type="constant",
                total_training_steps=10,
                weight_decay=0.0,
                override_optimizer_config=optimizer_options,
            ),
            checkpoint_config=CheckpointConfig(),
        )
        # Exercise the real engine and checkpoint code on CPU; substitute only GPU activation.
        from unittest.mock import patch

        torch.manual_seed(1)
        with patch.object(engine, "_activate_chalk", return_value=True):
            engine.initialize()
        return engine

    @staticmethod
    def batch(seed):
        import torch
        from verl import DataProto
        from verl.utils import tensordict_utils as tu
        from verl.workers.utils.padding import left_right_2_no_padding

        generator = torch.Generator().manual_seed(seed)
        rows, length, response = 4, 10, 5
        ids = torch.randint(0, 128, (rows, length), generator=generator)
        responses = ids[:, -response:]
        data = DataProto.from_single_dict(
            {
                "input_ids": ids,
                "prompts": ids[:, : length - response],
                "attention_mask": torch.ones_like(ids),
                "position_ids": torch.arange(length).expand(rows, length),
                "responses": responses,
                "response_mask": torch.ones_like(responses),
                "old_log_probs": torch.randn(rows, response, generator=generator) * 0.1 - 2,
                "ref_log_prob": torch.randn(rows, response, generator=generator) * 0.1 - 2,
                "advantages": torch.randn(rows, response, generator=generator),
            },
            meta_info={"temperature": 1.0},
        )
        td = left_right_2_no_padding(data.to_tensordict())
        tu.assign_non_tensor(
            td,
            global_batch_size=rows,
            use_remove_padding=False,
            use_dynamic_bsz=False,
            max_token_len_per_gpu=128,
            micro_batch_size_per_gpu=1,
            use_fused_kernels=False,
        )
        return td

    @staticmethod
    def loss():
        from functools import partial

        from verl.workers.config import ActorConfig
        from verl.workers.utils.losses import ppo_loss

        return partial(
            ppo_loss,
            config=ActorConfig(strategy="fsdp2", rollout_n=1, ppo_micro_batch_size_per_gpu=1),
        )

    def train(self, engine, steps, *, first=0):
        norms, grads = [], {}
        for step in range(first, first + steps):
            with engine.train_mode():
                engine.forward_backward_batch(
                    self.batch(step), loss_function=self.loss(), forward_only=False
                )
                grads = {
                    name: _full(parameter.grad).clone()
                    for name, parameter in engine.module.named_parameters()
                    if parameter.grad is not None
                }
                norms.append(engine.optimizer_step())
        return norms, grads

    def logprobs(self, engine, *, ref=False):
        import contextlib

        data = self.batch(99)
        with engine.eval_mode(), engine.disable_adapter() if ref else contextlib.nullcontext():
            output = engine.forward_backward_batch(data, loss_function=None, forward_only=True)
        values = output["model_output"]["log_probs"]
        return values.values() if values.is_nested else values


def _full(tensor):
    return tensor.full_tensor() if hasattr(tensor, "full_tensor") else tensor


def _trainable(engine):
    return {
        name: _full(parameter).detach().clone()
        for name, parameter in engine.module.named_parameters()
        if parameter.requires_grad
    }


def _max_diff(left, right):
    assert set(left) == set(right), (sorted(left), sorted(right))
    return max(
        ((left[key].float() - right[key].float()).abs().max().item() for key in left), default=0.0
    )


def _scenario_train(harness, variant):
    import torch

    reentrant = variant.startswith("reentrant")
    defer = not variant.startswith("no_defer")
    if variant.startswith("warmstart"):
        harness.make_adapter()
    results = {}
    for unwrapped in (False, True):
        engine = harness.build(unwrapped, reentrant=reentrant, kl_ref=True, defer=defer)
        if unwrapped and variant.endswith("no_accumulator"):
            for handle in engine.world1_grads.handles:
                handle.remove()
            engine.world1_grads.parameters = []
        norms, grads = harness.train(engine, 3)
        results[unwrapped] = {
            "type": type(engine.module).__name__,
            "norms": norms,
            "grads": grads,
            "params": _trainable(engine),
            "logprobs": harness.logprobs(engine),
            "ref_logprobs": harness.logprobs(engine, ref=True),
            "dtypes": sorted({str(p.dtype) for p in _trainable(engine).values()}),
        }
        del engine
    wrapped, plain = results[False], results[True]
    return {
        "wrapped_type": wrapped["type"],
        "unwrapped_type": plain["type"],
        "norms_fsdp2": wrapped["norms"],
        "norms_world1": plain["norms"],
        "max_grad_diff": _max_diff(wrapped["grads"], plain["grads"]),
        "grad_dtypes_equal": {k: v.dtype for k, v in wrapped["grads"].items()}
        == {k: v.dtype for k, v in plain["grads"].items()},
        "max_param_diff": _max_diff(wrapped["params"], plain["params"]),
        "max_logprob_diff": (wrapped["logprobs"] - plain["logprobs"]).abs().max().item(),
        "max_ref_logprob_diff": (wrapped["ref_logprobs"] - plain["ref_logprobs"])
        .abs()
        .max()
        .item(),
        "trainable_dtypes": plain["dtypes"],
        "expert_lora": sorted({k for k in plain["params"] if "experts" in k and "lora" in k}),
        "torch": torch.__version__,
    }


def _describe_state(value):
    import torch
    from torch.distributed.tensor import DTensor

    if isinstance(value, DTensor):
        return {
            "type": "DTensor",
            "placements": [str(p) for p in value.placements],
            "mesh": list(value.device_mesh.mesh.shape),
            "dtype": str(value.dtype),
            "shape": list(value.shape),
            "local_shape": list(value.to_local().shape),
        }
    if isinstance(value, torch.Tensor):
        return {"type": "Tensor", "dtype": str(value.dtype), "shape": list(value.shape)}
    return {"type": type(value).__name__, "value": repr(value)}


def _values(state):
    from torch.distributed.tensor import DTensor

    return {
        key: (value.to_local() if isinstance(value, DTensor) else value)
        for key, value in state.items()
        if hasattr(value, "dtype")
    }


def _export_adapter(path, target):
    from verl.model_merger.base_model_merger import ModelMergerConfig

    from flash.engine.worker.verl.adapter_merger import AdapterMerger

    merger = AdapterMerger(
        ModelMergerConfig(
            operation="merge",
            backend="fsdp",
            local_dir=str(path),
            target_dir=str(target),
            hf_model_config_path=str(path / "huggingface"),
        )
    )
    merger.merge_and_save()
    return target / "lora_adapter"


def _scenario_checkpoint(harness):
    import torch
    from safetensors.torch import load_file

    dirs, saved = {}, {}
    for unwrapped in (False, True):
        engine = harness.build(unwrapped)
        harness.train(engine, 2)
        path = harness.root / ("world1" if unwrapped else "fsdp2") / "global_step_2"
        engine.save_checkpoint(str(path), global_step=2)
        dirs[unwrapped], saved[unwrapped] = path, _trainable(engine)
        del engine
    files = {key: sorted(p.name for p in path.iterdir()) for key, path in dirs.items()}
    stamps = [json.loads((path / "fsdp_config.json").read_text()) for path in dirs.values()]
    model = {
        k: torch.load(p / "model_world_size_1_rank_0.pt", weights_only=False)
        for k, p in dirs.items()
    }
    optim = {
        k: torch.load(p / "optim_world_size_1_rank_0.pt", weights_only=False)
        for k, p in dirs.items()
    }
    model_entries = {
        k: {name: _describe_state(v) for name, v in s.items()} for k, s in model.items()
    }
    model_values_equal = _values(model[False]).keys() == _values(model[True]).keys() and all(
        torch.equal(_values(model[False])[key], _values(model[True])[key])
        for key in _values(model[False])
    )
    optim_described = {
        k: {
            str(index): {name: _describe_state(v) for name, v in entry.items()}
            for index, entry in s["state"].items()
        }
        for k, s in optim.items()
    }
    optim_values_equal = (
        all(
            torch.equal(
                _values(optim[False]["state"][i])[name], _values(optim[True]["state"][i])[name]
            )
            for i in optim[False]["state"]
            for name in _values(optim[False]["state"][i])
        )
        and optim[False]["param_groups"] == optim[True]["param_groups"]
    )
    assert optim[True].pop("flash_world1") is True
    assert optim[False].keys() == optim[True].keys()
    manifest = [
        json.loads((path / "flash_compact_model_rank_0.json").read_text()) for path in dirs.values()
    ]

    # resume both ways and continue: all must equal FSDP2 -> FSDP2.
    finals, loaded, steps = {}, {}, {}
    for label, unwrapped, source in (
        ("fsdp2<-fsdp2", False, False),
        ("world1<-fsdp2", True, False),
        ("fsdp2<-world1", False, True),
        ("world1<-world1", True, True),
        ("no-load", True, None),
    ):
        engine = harness.build(unwrapped)
        if source is not None:
            engine.load_checkpoint(str(dirs[source]), del_local_after_load=False)
            loaded[label] = _max_diff(saved[source], _trainable(engine))
            steps[label] = sorted(
                {float(state["step"]) for state in engine.optimizer.state.values()}
            )
        harness.train(engine, 2, first=2)
        finals[label] = _trainable(engine)
        del engine
    reference = finals.pop("fsdp2<-fsdp2")
    resume_diffs = {label: _max_diff(reference, params) for label, params in finals.items()}

    exports = {}
    for unwrapped, path in dirs.items():
        adapter = _export_adapter(path, harness.root / f"export-{unwrapped}")
        exports[unwrapped] = load_file(str(adapter / "adapter_model.safetensors"))
        exports[f"{unwrapped}-config"] = json.loads((adapter / "adapter_config.json").read_text())
    adapter_equal = (
        exports[False].keys() == exports[True].keys()
        and all(torch.equal(exports[False][k], exports[True][k]) for k in exports[False])
        and exports["False-config"] == exports["True-config"]
        and len(exports[False]) > 0
    )
    return {
        "files": files,
        "files_equal": files[False] == files[True],
        "stamps": stamps,
        "model_entries": model_entries,
        "model_entries_equal": model_entries[False] == model_entries[True] and model_values_equal,
        "optim_entries_equal": optim_described[False] == optim_described[True]
        and optim_values_equal,
        "compact_manifest_equal": manifest[0] == manifest[1],
        "resume_diffs": resume_diffs,
        "loaded_diffs": loaded,
        "optimizer_steps": steps,
        "adapter_export_equal": adapter_equal,
    }


def _sft_step(harness, engine, step):
    import math
    from functools import partial

    import torch
    from verl.utils import tensordict_utils as tu
    from verl.workers.utils.losses import sft_loss

    data = harness.batch(step)
    tu.assign_non_tensor(data, return_model_output=True)
    # Unlike PPO, sft_loss shifts the full jagged token mask to align next-token targets.
    mask = torch.cat((torch.zeros_like(data["prompts"]), data["response_mask"]), dim=1)
    data["loss_mask"] = torch.nested.nested_tensor_from_jagged(
        mask.flatten(), offsets=data["input_ids"].offsets()
    )
    with engine.train_mode():
        result = engine.forward_backward_batch(
            data, loss_function=partial(sft_loss, config=None), forward_only=False
        )
        loss = sum(result["loss"])
        # Five response targets per row, predicted at positions 4 through 8.
        logprobs = result["model_output"]["log_probs"].values().reshape_as(mask)
        # Keep the engine's reduction dtype and one-row microbatch boundaries.
        expected = [(-row[4:9].sum() / 20).item() for row in logprobs]
        assert result["loss"] == expected, (result["loss"], expected, logprobs)
        norm = engine.optimizer_step()
        lr = engine.lr_scheduler_step()
    assert 0 < loss < math.inf
    assert 0 < norm < math.inf
    assert math.isclose(lr, 1e-2 * ((10 - step) / 10))
    assert {float(s["step"]) for s in engine.optimizer.state.values()} == {step}
    assert engine.lr_scheduler.last_epoch == step
    return loss, norm, lr


def _check_failed_save(engine, previous, interrupted):
    from unittest.mock import patch

    from flash.engine.worker.train.core.child import world1

    manager = engine.checkpoint_manager
    with (
        patch.object(world1, "stamp_fsdp2", side_effect=OSError("stamp failed")),
        pytest.raises(OSError, match="stamp failed"),
    ):
        engine.save_checkpoint(str(interrupted), global_step=2, max_ckpt_to_keep=1)
    assert previous.is_dir()
    assert manager.previous_saved_paths == [str(previous)]
    assert "register_checkpoint" not in vars(manager)


def _scenario_sft_export(harness):
    import torch
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM

    # The oracle never saves or reloads, so a symmetric checkpoint bug cannot pass.
    reference = harness.build(False, algorithm="sft")
    first = _sft_step(harness, reference, 1)
    second = _sft_step(harness, reference, 2)
    expected = _trainable(reference)
    del reference

    engine = harness.build(True, algorithm="sft")
    initial = _trainable(engine)
    before_restart = _sft_step(harness, engine, 1)
    assert before_restart == first
    saved = _trainable(engine)
    assert _max_diff(initial, saved) > 0
    checkpoint = harness.root / "global_step_1"
    engine.save_checkpoint(str(checkpoint), global_step=1, max_ckpt_to_keep=1)
    _check_failed_save(engine, checkpoint, harness.root / "interrupted")
    del engine

    manifest = checkpoint / "flash_compact_model_rank_0.json"
    hidden = manifest.rename(checkpoint / "missing")
    for plain in (False, True):
        incomplete = harness.build(plain, algorithm="sft")
        with pytest.raises(RuntimeError, match="missing compact checkpoint manifest"):
            incomplete.load_checkpoint(str(checkpoint), del_local_after_load=False)
    hidden.rename(manifest)
    resumed = harness.build(True, algorithm="sft")
    resumed.load_checkpoint(str(checkpoint), del_local_after_load=False)
    assert _max_diff(saved, _trainable(resumed)) == 0
    after_restart = _sft_step(harness, resumed, 2)
    assert after_restart == second
    trained = _trainable(resumed)
    assert _max_diff(saved, trained) > 0
    final = harness.root / "global_step_2"
    resumed.save_checkpoint(str(final), global_step=2)
    del resumed

    adapter = _export_adapter(final, harness.root / "sft-export")
    config = json.loads((adapter / "adapter_config.json").read_text())
    assert (config["r"], config["lora_alpha"], config["task_type"]) == (4, 8, "CAUSAL_LM")
    weights = {k.replace(".default.weight", ".weight"): v for k, v in trained.items()}
    exported = load_file(str(adapter / "adapter_model.safetensors"))
    torch.testing.assert_close(exported, weights, rtol=0, atol=0)
    base = AutoModelForCausalLM.from_pretrained(
        harness.model_path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    )
    model = PeftModel.from_pretrained(
        base, str(adapter), autocast_adapter_dtype=False, local_files_only=True
    ).eval()
    torch.testing.assert_close(get_peft_model_state_dict(model), weights, rtol=0, atol=0)
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
    generation = {
        "max_new_tokens": 4,
        "do_sample": False,
        "use_cache": False,
        "pad_token_id": 0,
        "eos_token_id": None,
    }
    with torch.inference_mode():
        with model.disable_adapter():
            plain = model(**inputs).logits
        active = model(**inputs).logits
        assert torch.isfinite(plain).all()
        assert torch.isfinite(active).all()
        tokens = model.generate(**inputs, **generation)
        assert torch.equal(tokens, model.generate(**inputs, **generation))
        assert torch.equal(tokens[:, :5], ids)
        assert tokens[0, 5] == active[0, -1].argmax()
        assert ((tokens >= 0) & (tokens < base.config.vocab_size)).all()
    return {
        "resume_diff": _max_diff(expected, trained),
        "adapter_tensors": len(exported),
        "logit_delta": (active.float() - plain.float()).abs().max().item(),
        "generated": tokens[0, 5:].tolist(),
        "steps": [first, second],
    }


def _scenario_optimizer(harness):
    from unittest.mock import patch

    import torch

    observed = []
    for options in (None, {"fused": True, "foreach": False}, {"fused": False, "foreach": True}):
        engine = harness.build(True, rank=32, optimizer_options=options)
        assert engine.world1_grads is not None
        # Model construction stays on CPU; exercise just optimizer selection as on a CUDA worker.
        with patch.object(torch.cuda, "is_available", return_value=True):
            optimizer = engine._build_optimizer(engine.module)
        group = optimizer.param_groups[0]
        observed.append([group["fused"], group["foreach"]])
    return observed


def _scenario_adamw(harness):
    """Use real CPU fused AdamW on the plain engine, including a mid-run checkpoint."""
    import torch

    def build(plain):
        options = {"fused": True, "foreach": False} if plain else None
        engine = harness.build(plain, rank=32, optimizer_options=options)
        assert engine.runtime.chalk_kernels is plain
        assert (engine.world1_grads is not None) == plain
        return engine

    def snapshot(engine):
        # Match by model name, not optimizer position: frozen slots and equal-shaped moments matter.
        return {
            name: {k: _full(v).detach().clone() for k, v in engine.optimizer.state[p].items()}
            for name, p in engine.module.named_parameters()
            if p.requires_grad
        }

    labels = []
    kinds = ("fsdp2", "world1")
    for source in (False, True):
        engine = build(source)
        harness.train(engine, 2)
        engine.lr_scheduler_step()
        group = engine.optimizer.param_groups[0]
        group.update(lr=0.003, betas=(0.8, 0.97), eps=1e-6, weight_decay=0.02)
        saved = {k: v for k, v in group.items() if k != "params"}
        weights, moments = _trainable(engine), snapshot(engine)
        path = harness.root / kinds[source] / "global_step_2"
        engine.save_checkpoint(str(path), global_step=2)
        assert all(set(s) == {"step", "exp_avg", "exp_avg_sq"} for s in moments.values())
        # Same-policy continuation must also equal the uninterrupted source.
        harness.train(engine, 1, first=2)
        uninterrupted = _trainable(engine), snapshot(engine)
        del engine
        for target in (False, True):
            dst = build(target)
            live = dst.optimizer.param_groups[0]
            policy = {k: live[k] for k in ("fused", "foreach")}
            dst.load_checkpoint(str(path), del_local_after_load=False)
            loaded = dst.optimizer.param_groups[0]
            assert {k: v for k, v in loaded.items() if k != "params"} == saved | policy
            assert dst.lr_scheduler.last_epoch == 1
            torch.testing.assert_close(_trainable(dst), weights, rtol=0, atol=0)
            torch.testing.assert_close(snapshot(dst), moments, rtol=0, atol=0)

            # Different CPU AdamW kernels may round differently. Compare the actual next update
            # to the destination kernel on an independent copy of the source's named moments.
            ref = {name: p.clone() for name, p in weights.items()}
            oracle = torch.optim.AdamW(ref.values(), **policy)
            oracle.param_groups[0].update(saved | policy)
            for name, p in ref.items():
                oracle.state[p] = {k: v.clone() for k, v in moments[name].items()}

            def capture_gradients(opt, args, kwargs, dst=dst, ref=ref):
                for name, p in dst.module.named_parameters():
                    if p.requires_grad:
                        ref[name].grad = _full(p.grad).detach().clone()

            handle = dst.optimizer.register_step_pre_hook(capture_gradients)
            harness.train(dst, 1, first=2)
            handle.remove()
            oracle.step()
            expected = ref, {name: oracle.state[p] for name, p in ref.items()}
            actual = _trainable(dst), snapshot(dst)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            if source == target:
                torch.testing.assert_close(actual, uninterrupted, rtol=0, atol=0)
            labels.append(f"{kinds[source]}->{kinds[target]}")
    return labels


def _scenario_weight_sync(harness):
    import torch

    collected = {}
    for unwrapped in (False, True):
        engine = harness.build(unwrapped)
        harness.train(engine, 1)
        params, peft_config = engine.get_per_tensor_param(layered_summon=False, base_sync_done=True)
        params = [(name, tensor) for name, tensor in params]
        before = {name: tensor.clone() for name, tensor in params}
        with torch.no_grad():
            for parameter in engine.module.parameters():
                if parameter.requires_grad:
                    parameter.add_(1)
        private = all(torch.equal(before[name], tensor) for name, tensor in params)
        collected[unwrapped] = (dict(before), peft_config, private)
        del engine
    (left, left_config, _), (right, right_config, private) = collected[False], collected[True]

    def meta(values):
        return {
            "dtypes": sorted({str(v.dtype) for v in values.values()}),
            "devices": sorted({v.device.type for v in values.values()}),
            "shapes": {k: list(v.shape) for k, v in values.items()},
        }

    return {
        "names_equal": list(left) == list(right),
        "peft_config_equal": left_config == right_config,
        "meta": {"fsdp2": meta(left), "world1": meta(right)},
        "max_diff": _max_diff(left, right),
        # on GPU FSDP2's ``.cpu()`` always copies; on this CPU harness only world1 must prove it.
        "copies_are_private": private,
    }


def _scenario_ineligible(harness):
    fp32 = harness.build(True, model_dtype="float32")
    disabled = harness.build(False)
    return {
        "fp32_base_type": type(fp32.module).__name__,
        "disabled_type": type(disabled.module).__name__,
    }


def _main(name, root):
    _install_cpu_platform()
    kind, _, variant = name.partition(":")
    harness = _Harness(root, moe=variant.startswith("moe"))
    if kind == "train":
        result = _scenario_train(harness, variant)
    elif kind == "checkpoint":
        result = _scenario_checkpoint(harness)
    elif kind == "sft_export":
        result = _scenario_sft_export(harness)
    elif kind == "optimizer":
        result = _scenario_optimizer(harness)
    elif kind == "adamw":
        result = _scenario_adamw(harness)
    elif kind == "weight_sync":
        result = _scenario_weight_sync(harness)
    elif kind == "ineligible":
        result = _scenario_ineligible(harness)
    else:
        raise SystemExit(f"unknown scenario {name}")
    print("WORLD1_RESULT " + json.dumps(result), flush=True)
    import torch.distributed as dist

    dist.destroy_process_group()


if __name__ == "__main__":
    _main(sys.argv[1], sys.argv[2])
