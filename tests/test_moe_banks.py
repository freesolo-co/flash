"""One-rank native FSDP2, with a reduced Qwen hybrid and real PEFT expert adapters."""

from types import SimpleNamespace

import pytest

from flash.engine.worker.train.core.child import moe_policy as policy
from flash.engine.worker.train.core.child.options import RuntimeOptions


def _engine_config():
    path = f"/cache/models--Qwen--Qwen3.6-35B-A3B/snapshots/{policy.REVISION}"
    return SimpleNamespace(
        runtime=RuntimeOptions(
            algorithm="sft",
            total_steps=12,
            readiness_path="",
            local_expert_banks=True,
            gdn_model_type="qwen3_5_moe",
            lora_language_prefix="model.language_model",
            reentrant_checkpointing=True,
        ),
        engine_config=SimpleNamespace(
            strategy="fsdp2",
            reshard_after_forward=True,
            forward_only=False,
            offload_policy=False,
            forward_prefetch=False,
            wrap_policy={},
            mixed_precision=None,
            model_dtype="bfloat16",
            seed=42,
        ),
        model_config=SimpleNamespace(
            path=path,
            local_path=path,
            lora_rank=32,
            lora={},
            enable_activation_offload=False,
            lora_adapter_path=None,
            use_fused_kernels=True,
            fused_kernel_options={"impl_backend": "triton"},
            use_liger=False,
            enable_gradient_checkpointing=False,
        ),
        optimizer_config=SimpleNamespace(
            clip_grad=1.0,
            optimizer_impl="torch.optim",
            optimizer="AdamW",
            weight_decay=0,
            lr=1e-4,
            betas=[0.9, 0.999],
            override_optimizer_config={"eps": 1e-8},
            total_training_steps=12,
            lr_warmup_steps_ratio=0.03,
            lr_warmup_steps=-1,
        ),
        _is_lora=True,
        ulysses_sequence_parallel_size=1,
        use_remove_padding=True,
        _qat_enabled=False,
        _is_offload_param=False,
        _is_offload_optimizer=False,
        _chalk_active=False,
        _uses_fsdp2_cpu_offload_policy=False,
    )


@pytest.fixture
def identity(monkeypatch):
    monkeypatch.setenv("FLASH_CHECKPOINT_MODEL_ID", policy.MODEL)
    monkeypatch.setenv("FLASH_CHECKPOINT_MODEL_REVISION", policy.REVISION)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("_is_offload_param", True),
        ("_is_offload_optimizer", True),
        ("_qat_enabled", True),
        ("_chalk_active", True),
        ("_is_lora", False),
        ("use_remove_padding", False),
        ("ulysses_sequence_parallel_size", 2),
        ("model_config.lora", {"merge": True}),
        ("model_config.local_path", "other"),
        ("model_config.enable_activation_offload", True),
        ("model_config.lora_adapter_path", "adapter"),
        ("engine_config.strategy", "fsdp"),
        ("engine_config.mixed_precision", {"reduce_dtype": "bf16"}),
        ("engine_config.offload_policy", True),
        ("engine_config.forward_only", True),
        ("engine_config.forward_prefetch", True),
        ("engine_config.reshard_after_forward", False),
        ("optimizer_config.lr", 1e-3),
        ("optimizer_config.optimizer", "SGD"),
        ("optimizer_config.total_training_steps", 11),
    ],
)
def test_rank_recipe(identity, field, value):
    engine = _engine_config()
    assert policy._supported_engine(engine)
    parent, _, name = field.rpartition(".")
    setattr(getattr(engine, parent) if parent else engine, name, value)
    assert not policy._supported_engine(engine)


def test_rank_hardware(identity, monkeypatch):
    torch = pytest.importorskip("torch")
    engine = _engine_config()
    engine.device_mesh = SimpleNamespace(size=lambda: 1, ndim=1, device_type="cuda")
    model = SimpleNamespace(parameters=lambda: iter(()))
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    monkeypatch.setattr(torch.distributed, "get_backend_config", lambda: "cpu:gloo,cuda:nccl")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d: (9, 0))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda d: "NVIDIA H200")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d: (policy.MIN_BYTES, 140 * 2**30))
    monkeypatch.setattr(policy, "_pinned_stack", lambda t: True)
    monkeypatch.setattr(policy, "_supported_model", lambda m: True)
    assert policy.rank_device(engine, model) == torch.device("cuda", 0)
    for obj, key, wrong in [
        (torch.cuda, "get_device_name", lambda d: "H100"),
        (torch.cuda, "get_device_capability", lambda d: (8, 0)),
        (torch.distributed, "get_backend_config", lambda: "cpu:gloo"),
        (policy, "_pinned_stack", lambda t: False),
    ]:
        with monkeypatch.context() as patch:
            patch.setattr(obj, key, wrong)
            assert policy.rank_device(engine, model) is None
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d: (policy.MIN_BYTES - 1, 140 * 2**30))
    with pytest.raises(ValueError, match="memory"):
        policy.rank_device(engine, model)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    with pytest.raises(ValueError, match="one visible"):
        policy.rank_device(engine, model)


def _model(torch, transformers, peft):
    from flash.adapters.fused_experts import lora_target_parameters
    from flash.adapters.targets import resolve_lora_targeting

    torch.manual_seed(42)
    cfg = transformers.Qwen3_5MoeConfig(
        image_token_id=250,
        video_token_id=251,
        vision_start_token_id=252,
        vision_end_token_id=253,
        text_config={
            "vocab_size": 256,
            "hidden_size": 64,
            "num_hidden_layers": 40,
            "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 10,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "num_experts": 16,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 16,
            "shared_expert_intermediate_size": 16,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "use_cache": False,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000000.0,
                "mrope_section": [1, 1, 2],
            },
        },
        vision_config={
            "depth": 1,
            "hidden_size": 64,
            "out_hidden_size": 64,
            "num_heads": 4,
            "intermediate_size": 96,
            "num_position_embeddings": 64,
        },
    )
    cfg._experts_implementation = "grouped_mm"
    cfg._attn_implementation = "eager"
    net = transformers.Qwen3_5MoeForConditionalGeneration(cfg).bfloat16()
    target = resolve_lora_targeting(policy.MODEL, algorithm="sft", multimodal=False)
    lora = peft.LoraConfig(
        r=32,
        lora_alpha=64,
        target_modules=target.target_modules,
        exclude_modules=target.exclude_modules,
        target_parameters=lora_target_parameters(policy.MODEL),
        bias="none",
        task_type="CAUSAL_LM",
    )
    module = peft.get_peft_model(net, lora).bfloat16().train()
    module.enable_input_require_grads()
    module.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    return module


class _Config(dict):
    __getattr__ = dict.__getitem__


def _step(engine, torch, index):
    engine.optimizer_zero_grad()
    tokens = torch.arange(9).reshape(1, -1) + index + 3
    logits = engine.module(input_ids=tokens, use_cache=False).logits
    loss = torch.nn.functional.cross_entropy(
        logits[:, :-1].float().flatten(0, 1), tokens[:, 1:].flatten()
    )
    loss.backward()
    trainable = {k: v for k, v in engine.module.named_parameters() if v.requires_grad}
    grads = {k: v.grad.to_local().clone() for k, v in trainable.items()}
    assert len(grads) == 860
    norm = engine.optimizer_step()
    engine.lr_scheduler.step()
    weights = {k: v.to_local().detach().clone() for k, v in trainable.items()}
    moments = {
        k: {
            key: (val if key == "step" else val.to_local()).clone()
            for key, val in engine.optimizer.state[v].items()
        }
        for k, v in trainable.items()
    }
    assert len(engine.optimizer.state) == 860
    return loss.detach(), norm, grads, weights, moments, engine.lr_scheduler.state_dict()


def test_stack_versions(monkeypatch):
    torch = SimpleNamespace(__version__="2.10.0+cu128", version=SimpleNamespace(cuda="12.8"))
    versions = {
        "transformers": "5.12.1",
        "peft": "0.21.2",
        "triton": "3.6.0",
        "flash-attn": "2.8.3+cu128torch2.10",
    }
    monkeypatch.setattr(policy, "version", versions.__getitem__)
    assert policy._pinned_stack(torch)
    for package in versions:
        with monkeypatch.context() as patch:
            patch.setitem(versions, package, "0.0.0")
            assert not policy._pinned_stack(torch)
    torch.version.cuda = "12.9"
    assert not policy._pinned_stack(torch)


@pytest.fixture
def pinned_worker():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    peft = pytest.importorskip("peft")
    pytest.importorskip("verl")
    if (torch.__version__.split("+")[0], transformers.__version__, peft.__version__) != (
        "2.10.0",
        "5.12.1",
        "0.21.2",
    ):
        pytest.skip("requires pinned worker stack")
    with torch.random.fork_rng(devices=[]):
        yield torch, transformers, peft


def test_loaded_model_and_trainer_scope(pinned_worker, monkeypatch):
    pytest.importorskip("torchdata")
    from transformers import modeling_flash_attention_utils as fa

    from flash.engine.worker.train.core.child.moe_attention import text_stack
    from flash.engine.worker.train.sft.child import trainer

    def kernel(*, deterministic):
        pytest.fail("preflight should inspect the FA2 signature without running it")

    monkeypatch.setattr(fa, "lazy_import_flash_attention", lambda _: ((kernel, kernel), None))
    module = _model(*pinned_worker)
    monkeypatch.setattr(
        policy,
        "_TRAINABLE_ELEMENTS",
        sum(v.numel() for v in module.parameters() if v.requires_grad),
    )
    assert not policy._supported_model(module)  # eager
    module.config._attn_implementation = "flash_attention_2"
    assert policy._supported_model(module)
    text = text_stack(module)
    for obj, key, wrong in [
        (module.peft_config["default"], "lora_dropout", 0.1),
        (text.config, "num_experts_per_tok", 4),
        (text.config, "layer_types", ["full_attention"] * 40),
    ]:
        with monkeypatch.context() as patch:
            patch.setattr(obj, key, wrong)
            assert not policy._supported_model(module)
    hooks = len(text._forward_pre_hooks)
    engine = SimpleNamespace(module=module, local_expert_banks=None)
    instance = SimpleNamespace(engine=engine)

    def fit(current):
        assert current is instance
        if engine.local_expert_banks is None:
            assert len(text._forward_pre_hooks) == hooks
            return "stock"
        assert len(text._forward_pre_hooks) == hooks + 1
        with pytest.raises(ValueError, match="conflicting"):
            text(deterministic=False)
        raise RuntimeError("interrupted fit")

    monkeypatch.setattr(trainer, "fit_sft", fit)
    assert trainer.FlashSFTTrainer.fit(instance) == "stock"
    engine.local_expert_banks = object()
    with pytest.raises(RuntimeError, match="interrupted fit"):
        trainer.FlashSFTTrainer.fit(instance)
    assert len(text._forward_pre_hooks) == hooks
    module.gradient_checkpointing_disable()
    assert not policy._supported_model(module)


def test_fallback_only_before_mutation(pinned_worker, monkeypatch):
    from verl.utils import fsdp_utils
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

    from flash.engine.worker.train.core.child import moe_banks
    from flash.engine.worker.train.core.child.engine import FlashFSDPEngine

    torch, _, _ = pinned_worker
    module = _model(*pinned_worker)
    engine = object.__new__(FlashFSDPEngine)
    vars(engine).update(vars(_engine_config()))
    engine.device_mesh = object()
    device = torch.device("cpu")
    monkeypatch.setattr(policy, "rank_device", lambda *a: device)
    calls = []

    def stock(self, model):
        calls.append(model)
        return model

    def fail_wrap(model, kwargs, config):
        assert len(kwargs["ignored_params"]) == 80
        raise RuntimeError("wrapping failed")

    monkeypatch.setattr(FSDPEngineWithLMHead, "_build_fsdp_module", stock)
    monkeypatch.setattr(fsdp_utils, "apply_fsdp2", fail_wrap)
    # The reduced model has the wrong geometry. Stock sees the untouched parameters.
    params = list(module.parameters())
    assert engine._build_fsdp_module(module) is module
    assert engine.local_expert_banks is None
    assert list(module.parameters()) == params
    monkeypatch.setattr(moe_banks, "_GEOMETRY", (16, 64, 16))
    owners, _ = moe_banks._identify(module, device)
    with monkeypatch.context() as patch:
        patch.setitem(owners[0]._parameters, "down_proj", owners[1].down_proj)
        assert engine._build_fsdp_module(module) is module
        assert engine.local_expert_banks is None
    assert owners[0].down_proj is not owners[1].down_proj
    moe_banks._identify(module, device)
    with pytest.raises(RuntimeError, match="wrapping failed"):
        engine._build_fsdp_module(module)
    assert calls == [module, module]


def test_native_bank_placement_and_resume(tmp_path, identity, monkeypatch, pinned_worker):
    torch, transformers, peft = pinned_worker
    from torch import distributed as dist
    from verl.utils import fsdp_utils
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

    from flash.engine.worker.train.core.child import compact_checkpoint, moe_banks
    from flash.engine.worker.train.core.child.engine import FlashFSDPEngine

    def build(fast):
        module = _model(torch, transformers, peft)
        engine = object.__new__(FlashFSDPEngine)
        vars(engine).update(vars(_engine_config()))
        engine.engine_config = _Config(vars(engine.engine_config))
        engine.model_config.hf_config = module.config
        engine.device_mesh = mesh
        if not fast:
            engine.runtime = RuntimeOptions(algorithm="sft", total_steps=12, readiness_path="")
            assert not policy.valid_trainables(module)
        else:
            monkeypatch.setattr(
                policy,
                "_TRAINABLE_ELEMENTS",
                sum(v.numel() for v in module.parameters() if v.requires_grad),
            )
            assert policy.valid_trainables(module)
        engine.module = engine._build_fsdp_module(module)
        assert engine.module is module
        assert (engine.local_expert_banks is not None) == fast
        assert engine.world1_grads is None
        engine.optimizer = torch.optim.AdamW(module.parameters(), lr=1e-4, weight_decay=0.0)
        engine.lr_scheduler = engine._build_lr_scheduler(engine.optimizer)
        engine.checkpoint_manager = SimpleNamespace(
            model=module, rank=0, world_size=1, should_save_model=True
        )
        return engine

    def load(engine, path, *, state):
        engine.module.load_state_dict(state, strict=True)

    def compare(a, b):
        torch.testing.assert_close(a, b, rtol=0, atol=0)

    monkeypatch.setattr(fsdp_utils, "get_device_id", lambda: torch.device("cpu"))
    monkeypatch.setattr(FSDPEngineWithLMHead, "load_checkpoint", load)
    monkeypatch.setattr(policy, "rank_device", lambda *a: torch.device("cpu"))
    monkeypatch.setattr(moe_banks, "_GEOMETRY", (16, 64, 16))
    original_threads = torch.get_num_threads()
    dist.init_process_group("gloo", rank=0, world_size=1, init_method=(tmp_path / "rdz").as_uri())
    try:
        torch.set_num_threads(1)
        mesh = dist.init_device_mesh("cpu", (1,))
        with torch.random.fork_rng(devices=[]):
            stock = build(False)
            local = build(True)
            banks = local.local_expert_banks
            assert len(banks.params) == 80
            assert all(not p.requires_grad for p in banks.params.values())
            compare(_step(stock, torch, 0), _step(local, torch, 0))
            legacy = stock.module.state_dict()
            name = next(iter(banks.params))
            hooks = len(local.module._load_state_dict_pre_hooks)
            with pytest.raises(ValueError, match="checkpoint tensor"):
                local.load_checkpoint(tmp_path, state={**legacy, name: legacy[name].float()})
            assert len(local.module._load_state_dict_pre_hooks) == hooks
            local.load_checkpoint(tmp_path, state=legacy)
            with compact_checkpoint.saving(local.checkpoint_manager, tmp_path):
                partial = local.module.state_dict()
            assert len(partial) == 860
            assert all("lora_" in k for k in partial)
            checkpoint = tmp_path / "fixture.pt"
            torch.save(
                (partial, local.optimizer.state_dict(), local.lr_scheduler.state_dict()), checkpoint
            )
            resumed = build(True)
            state, optimizer, scheduler = torch.load(checkpoint, weights_only=False)
            with pytest.raises(RuntimeError, match="retained state mismatch"):
                resumed.load_checkpoint(tmp_path, state=dict(list(state.items())[1:]))
            assert len(resumed.module._load_state_dict_pre_hooks) == hooks
            resumed.load_checkpoint(tmp_path, state=state)
            resumed.optimizer.load_state_dict(optimizer)
            resumed.lr_scheduler.load_state_dict(scheduler)
            resumed.local_expert_banks.verify(resumed.module)
            assert len(resumed.module._load_state_dict_pre_hooks) == hooks
            compare(_step(stock, torch, 1), _step(resumed, torch, 1))
    finally:
        dist.destroy_process_group()
        torch.set_num_threads(original_threads)
