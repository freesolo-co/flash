"""Exercise frozen expert-bank selection through the real SFT launch boundary, offline."""

import json
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from flash.core.catalog import get_model
from flash.core.spec import EnvironmentSpec, GpuSpec, JobSpec, TrainSpec
from flash.engine.profiling import sft_workload
from flash.engine.profiling.workload_profile import sft_profile_input_digest
from flash.engine.worker.runtime.state import WorkerConfig, WorkerContext
from flash.engine.worker.train.core.child.launch import load_launch
from flash.engine.worker.train.core.child.options import RuntimeOptions
from flash.engine.worker.train.entry import sft_train, sft_train_runner

_MODEL = "Qwen/Qwen3.6-35B-A3B"
_REVISION = "345d467b117d1fd5eda9b879a5988de9ae5f47a7"
_GDN = "transformers.models.qwen3_5_moe.modeling_qwen3_5_moe"


class _Tokenizer:
    pad_token = eos_token = "!"
    all_special_ids = (ord("!"),)

    def apply_chat_template(self, messages, **kwargs):
        return "".join(message["content"] for message in messages)

    def __call__(self, texts, *, truncation=False, max_length=None):
        limit = max_length if truncation else None
        return {"input_ids": [list(map(ord, text[:limit])) for text in texts]}


@pytest.fixture(scope="module")
def sft_recipe(tmp_path_factory):
    # One long prompt + one answer token + EOS sets the realized budget, not the cap.
    env = SimpleNamespace(
        dataset=lambda: [{"prompt": "x" * 3607}] + [{"prompt": str(i)} for i in range(207)],
        prompt_messages=lambda row: [{"role": "user", "content": row["prompt"]}],
        sft_completion=lambda row: [{"role": "assistant", "content": "y"}],
    )
    spec = JobSpec(
        model=_MODEL,
        model_revision=_REVISION,
        environment=EnvironmentSpec(id="owner/project/env", resolved_sha="b" * 40),
        gpu=GpuSpec(type="H200", count=1),
        train=TrainSpec(epochs=1, batch_size=16, max_context_tokens=4096, max_steps=12),
        seed=42,
        workload_profile_producer_version="1.0.0",
    )
    version = spec.workload_profile_producer_version
    digest = sft_profile_input_digest(spec, tokenizer_revision=_REVISION, producer_version=version)
    spec = replace(spec, workload_profile_input_digest=digest)
    # The accepted quote is unpacked. A later worker probe proving GDN resets must
    # not silently turn the requested batch of 16 into a packed training batch.
    quoted = sft_workload.prepare_sft_workload(
        spec,
        env,
        tokenizer_loader=lambda *_: _Tokenizer(),
        producer_version=version,
        packing_support=lambda *_: ("gdn-hybrid", False),
    )
    spec = replace(spec, workload_profile=quoted.profile.to_dict())
    # An absolute run directory confines the worker's scratch cleanup to pytest's tree.
    root = tmp_path_factory.mktemp("moe-sft")
    config = WorkerConfig(spec=spec, seed=spec.seed, run_id=str(root), thinking=spec.thinking)
    context = WorkerContext(config, active_env=env)
    probe = {"name": "NVIDIA H200", "memory_gb": 141, "capability": [9, 0]}
    info = get_model(_MODEL)
    runner = sft_train_runner
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sft_train, "seed_training_rngs", lambda *_: None)
        patch.setattr(sft_train, "_probe_gpu_in_subprocess", lambda *a, **kw: probe)
        patch.setattr(runner._worker_perf, "gpu_diagnostics", dict)
        patch.setattr(runner._worker_heartbeat, "heartbeat", lambda *a, **kw: None)
        patch.setattr(runner, "liveness_heartbeat", lambda *a, **kw: nullcontext())
        patch.setattr(runner._worker_hf, "load_tokenizer", lambda *a, **kw: _Tokenizer())
        patch.setattr(runner._worker_hf, "prefetch_model", lambda *a, **kw: 0.0)
        patch.setattr(sft_workload, "probe_is_pure_attention", lambda *a, **kw: False)
        patch.setattr(sft_workload, "probe_is_gdn_hybrid", lambda *a, **kw: True)
        patch.setattr(sft_workload, "gdn_packing_contract_available", lambda *a, **kw: True)
        patch.setattr(sft_train, "_resolve_sft_vocab_size", lambda *_: info.vocab_size)
        patch.setattr(
            sft_train, "_model_arch_dims", lambda *a, **kw: (info.hidden_size, info.num_layers)
        )
        lora = SimpleNamespace(r=spec.train.lora_rank, lora_alpha=spec.train.lora_alpha)
        patch.setattr(runner._worker_adapter, "make_lora", lambda *a, **kw: lora)
        options = runner._resolve_sft_options(spec, context=context)
        data = runner._prepare_sft_data(options, context=context)
        model = runner._prepare_sft_model(options, data, context=context)
    return options, data, model


@pytest.fixture
def launch(monkeypatch, tmp_path, sft_recipe):
    options, data, model = sft_recipe
    spec = options.spec
    config = WorkerConfig(spec=spec, seed=spec.seed, thinking=spec.thinking)
    snapshot = tmp_path / "models--Qwen--Qwen3.6-35B-A3B" / "snapshots" / _REVISION
    monkeypatch.setattr(sft_train, "_cached_model_path", lambda *_: str(snapshot))
    monkeypatch.setattr(sft_train, "_restore_verl_resume", lambda *a, **kw: 0)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)

    def prepare(
        *, opt=None, probe=None, dataset=None, setup=None, caps=None, worker=None, pad=True
    ):
        worker_context = WorkerContext(replace(config, **(worker or {})), active_env=options.env)
        capabilities = sft_train._SftCapabilities(
            python_bin="python",
            caps={"capability": [9, 0], "gdn_boundary_resets": True} | (caps or {}),
            gdn_hybrid=True,
            gdn_module=_GDN,
        )
        child = sft_train._prepare_sft_child(
            replace(
                options,
                paths=replace(options.paths, workdir=str(tmp_path)),
                gpu_probe=options.gpu_probe | (probe or {}),
                **(opt or {}),
            ),
            replace(data, **(dataset or {})),
            replace(model, **(setup or {})),
            capabilities,
            pad,
            sft_train.gdn_reset_arch_from_caps(capabilities.caps, capabilities.gdn_module),
            context=worker_context,
        )
        argv = child.command[child.command.index("--flash-config") :]
        path = Path(argv[1])
        assert path == tmp_path / "runtime" / "launch.json"
        runtime, overrides = load_launch("sft", argv)
        return json.loads(path.read_text()), runtime, overrides

    return prepare


def test_pinned_sft_launch_selects_local_banks_without_chalk_or_unwrapping(sft_recipe, launch):
    options, data, model = sft_recipe
    assert options.effective_batch == 16
    assert options.gpu_probe["capability"] == [9, 0]
    assert data.profile.packing_mode == "exact-unpacked"
    assert data.profile.examples_per_update == model.train_batch_size == model.micro_batch == 1
    assert len(data.rows) == 208
    assert data.realized_max_length == 3609
    assert Path(data.train_file).is_file()
    assert model.target_modules == "all-linear"
    raw, runtime, overrides = launch()
    assert raw["local_expert_banks"] is True
    assert runtime.local_expert_banks is True
    assert runtime.chalk_kernels is runtime.fsdp_world1_unwrapped is False
    assert not runtime.chalk_layer_model
    assert runtime.reentrant_checkpointing is True
    assert runtime.total_steps == 12
    assert runtime.dp_cards == 1
    assert runtime.seed == 42
    assert runtime.gdn_model_type == "qwen3_5_moe"
    assert runtime.lora_language_prefix == "model.language_model"
    assert {
        f"data.train_files={sft_train._hydra_val(data.train_file)}",
        "data.train_batch_size=1",
        "data.micro_batch_size_per_gpu=1",
        "data.max_length=4096",
        "data.max_token_len_per_gpu=3609",
        "model.target_modules=all-linear",
        "model.fused_kernel_options.impl_backend=triton",
        "optim.lr_warmup_steps_ratio=0.03",
        "engine.strategy=fsdp2",
        "trainer.n_gpus_per_node=1",
    } <= set(overrides)


@pytest.mark.parametrize(
    "change",
    [
        {"opt": {"model_id": "Qwen/Qwen3.5-9B-Base"}},
        {"opt": {"model_revision": "a" * 40}},
        {"opt": {"learning_rate": 2e-4}},
        {"opt": {"effective_batch": 1}},
        {"worker": {"thinking": True}},
        {"worker": {"seed": 43}},
        {"dataset": {"multimodal": True}},
        {"dataset": {"max_length": 8192}},
        {"dataset": {"realized_max_length": 3608}},
        {"dataset": {"realized_max_length": 3610}},
        {"dataset": {"rows": [{}] * 207}},
        {"setup": {"train_batch_size": 16}},
        {"setup": {"token_budget_multiplier": 2}},
        {"setup": {"target_modules": ["q_proj"]}},
        {"setup": {"exclude_modules": None}},
        {"setup": {"warmstart_adapter": "adapter"}},
        {"setup": {"reentrant_gradient_checkpointing": False}},
        {"setup": {"lora_rank": 16}},
        {"setup": {"lora_alpha": 32}},
        {"setup": {"update_horizon": 13}},
        {"pad": False},
        {"caps": {"gdn_boundary_resets": False}},
        {"caps": {"capability": [8, 9]}},
        {"caps": {"capability": [10, 0]}},
        {"caps": {"capability": [9, False]}},
        {"probe": {"capability": None}},
        {"probe": {"capability": [10, 0]}},
        {"probe": {"capability": [9, False]}},
        {"probe": {"name": "NVIDIA H200X"}},
        {"probe": {"memory_gb": None}},
        {"probe": {"memory_gb": 0}},
        {"probe": {"memory_gb": True}},
        {"probe": {"memory_gb": "141"}},
        {"probe": {"memory_gb": float("inf")}},
        {"probe": {"memory_gb": float("nan")}},
    ],
)
def test_ineligible_parent_omits_flag_and_decodes_as_stock(launch, change):
    raw, runtime, _ = launch(**change)
    assert "local_expert_banks" not in raw
    assert runtime.local_expert_banks is False


def test_hydra_and_native_engine_keep_verified_recipe(launch, monkeypatch):
    pytest.importorskip("verl")
    pytest.importorskip("torchdata")
    from verl.workers.config import model as native_model

    from flash.engine.worker.train.core.child import moe_policy, upstream
    from flash.engine.worker.train.core.child.launch import configure
    from flash.engine.worker.train.sft.child.trainer import FlashSFTTrainer

    # The test uses a pinned local checkout, not a VCS-installed distribution.
    monkeypatch.setattr(upstream, "validate_upstream", lambda: None)
    _, runtime, overrides = launch()
    cfg = configure(runtime, overrides)
    assert cfg.model.runtime_options.local_expert_banks is True
    path = Path(cfg.model.path)
    path.mkdir(parents=True)
    (path / "config.json").write_text(
        json.dumps(
            {"model_type": "qwen3_5_moe", "architectures": ["Qwen3_5MoeForConditionalGeneration"]}
        )
    )
    monkeypatch.setattr(native_model, "hf_tokenizer", lambda *a, **kw: None)
    monkeypatch.setattr(native_model, "hf_processor", lambda *a, **kw: None)
    monkeypatch.setenv("FLASH_CHECKPOINT_MODEL_ID", _MODEL)
    monkeypatch.setenv("FLASH_CHECKPOINT_MODEL_REVISION", _REVISION)
    trainer = object.__new__(FlashSFTTrainer)
    trainer.config = cfg
    trainer._build_config()
    trainer.train_dataloader = range(208)
    trainer.training_client = SimpleNamespace(reset=lambda: None)
    trainer._init_engine()
    engine = SimpleNamespace(
        runtime=RuntimeOptions.decode(trainer.model_config.runtime_options),
        model_config=trainer.model_config,
        engine_config=trainer.engine_config.native_config(),
        optimizer_config=trainer.optimizer_config,
        _chalk_active=False,
        _is_lora=True,
        _qat_enabled=False,
        _is_offload_param=False,
        _is_offload_optimizer=False,
        _uses_fsdp2_cpu_offload_policy=False,
        ulysses_sequence_parallel_size=trainer.engine_config.ulysses_sequence_parallel_size,
        use_remove_padding=trainer.model_config.use_remove_padding,
    )
    assert engine.runtime.local_expert_banks is True
    assert moe_policy._supported_engine(engine)
    changed = configure(runtime, [*overrides, "data.max_token_len_per_gpu=3610"])
    assert changed.model.runtime_options.local_expert_banks is False
    with pytest.raises(ValueError, match="exactly one GPU"):
        configure(runtime, [*overrides, "trainer.nnodes=2"])


def test_snapshot_must_match_even_with_a_pinned_revision(launch, monkeypatch):
    monkeypatch.setattr(sft_train, "_cached_model_path", lambda *_: f"/other/snapshots/{_REVISION}")
    raw, runtime, _ = launch()
    assert "local_expert_banks" not in raw
    assert runtime.local_expert_banks is False


def test_changed_warmup_is_not_eligible(launch, monkeypatch):
    recipe = sft_train_runner.RECIPE
    changed = replace(recipe, sft=replace(recipe.sft, warmup_frac=0.04))
    monkeypatch.setattr(sft_train_runner, "RECIPE", changed)
    raw, runtime, _ = launch()
    assert "local_expert_banks" not in raw
    assert runtime.local_expert_banks is False


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"opt": {"gpu_count": 2}}, "exactly one GPU"),
        ({"probe": {"memory_gb": 117}}, "memory budget"),
    ],
)
def test_unsafe_pinned_allocation_fails_before_launch(launch, tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        launch(**change)
    assert not (tmp_path / "runtime" / "launch.json").exists()


_VALID = {
    "algorithm": "sft",
    "total_steps": 12,
    "readiness_path": "ready",
    "reentrant_checkpointing": True,
    "local_expert_banks": True,
}


@pytest.mark.parametrize("fields", [{}, {"local_expert_banks": False}])
def test_stock_launch_defaults_to_disabled(fields):
    stock = {"algorithm": "sft", "total_steps": 1, "readiness_path": "ready"}
    assert RuntimeOptions.decode(stock | fields).local_expert_banks is False


@pytest.mark.parametrize("bad", [None, 0, 1, 1.0, "false", "true", [], {}])
def test_local_expert_banks_requires_a_boolean(bad):
    with pytest.raises(ValueError, match="local_expert_banks"):
        RuntimeOptions.decode(_VALID | {"local_expert_banks": bad})


@pytest.mark.parametrize(
    "change",
    [
        {"algorithm": "grpo"},
        {"chalk_kernels": True},
        {"chalk_kernels": True, "chalk_layer_model": _MODEL},
        {"fsdp_world1_unwrapped": True},
        {"multimodal": True},
        {"dp_cards": 2},
        {"dp_cards": True},
        {"dp_cards": 1.0},
        {"reentrant_checkpointing": False},
        {"kl_ref_adapter": True},
    ],
)
def test_child_rejects_incompatible_bank_requests(change):
    with pytest.raises(ValueError, match="local_expert_banks"):
        RuntimeOptions.decode(_VALID | change)
