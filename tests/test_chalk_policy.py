"""Worker policy, including the real parent launch files and child option decoder."""

from types import SimpleNamespace

import pytest

from flash._internal.diagnostics import SECRET_ENV_KEYS_ENV
from flash.core.catalog import get_model
from flash.core.spec import CHALK_TRAINING_ENV, EnvironmentSpec, JobSpec
from flash.engine.worker.train.core.child.launch import load_launch
from flash.engine.worker.train.core.child.options import RuntimeOptions
from flash.engine.worker.train.entry.chalk_policy import chalk_training_enabled

_SFT = "Qwen/Qwen3.5-9B-Base"
_GRPO = "Qwen/Qwen3.5-0.8B-Base"
_GDN = "transformers.models.qwen3_5.modeling_qwen3_5"


@pytest.fixture
def opt_in(monkeypatch):
    monkeypatch.setenv(CHALK_TRAINING_ENV, "1")
    monkeypatch.delenv(SECRET_ENV_KEYS_ENV, raising=False)


def _enabled(**changes):
    request = {
        "algorithm": "sft",
        "model_id": _SFT,
        "model_revision": get_model(_SFT).managed_revision,
        "gdn_reset_arch": "qwen3_5",
        "device_capability": (9, 0),
        "world_size": 1,
        "multimodal": False,
        "lora_rank": 32,
        "lora_alpha": 64,
        "warmstart_adapter": None,
        "reentrant_checkpointing": True,
        "thinking": False,
    }
    return chalk_training_enabled(**(request | changes))


@pytest.mark.parametrize("algorithm", ["sft", "grpo"])
@pytest.mark.parametrize(
    "key",
    ["FLASH_CHALK_TRAINING", "Flash_Chalk_Training", "FLASH_VERL_PYTHON", "Flash_Verl_Python"],
)
def test_user_secrets_cannot_select_training_kernels(monkeypatch, algorithm, key):
    from flash.providers._lifecycle.net.worker import build_worker_env
    from flash.schema.fields import ConfigError, _environment_secrets

    monkeypatch.delenv(CHALK_TRAINING_ENV, raising=False)
    with pytest.raises(ConfigError, match="platform-managed"):
        _environment_secrets([key], algorithm)
    spec = JobSpec(
        model=_SFT if algorithm == "sft" else _GRPO,
        algorithm=algorithm,
        environment=EnvironmentSpec(id="owner/project/env", secrets=(key,)),
    )
    assert key not in build_worker_env(spec, runtime_secrets={key: "1"})
    monkeypatch.setenv(CHALK_TRAINING_ENV, "1")
    monkeypatch.setenv(SECRET_ENV_KEYS_ENV, f"OTHER,{key}")
    assert not _enabled()


@pytest.mark.parametrize("value", [None, "", "0", "false", "true", " 1"])
def test_worker_switch_requires_literal_one(monkeypatch, value):
    if value is None:
        monkeypatch.delenv(CHALK_TRAINING_ENV, raising=False)
    else:
        monkeypatch.setenv(CHALK_TRAINING_ENV, value)
    assert not _enabled()


@pytest.mark.usefixtures("opt_in")
@pytest.mark.parametrize(
    "change",
    [
        {"algorithm": "grpo"},
        {"algorithm": "custom"},
        {"model_id": _GRPO, "model_revision": get_model(_GRPO).managed_revision},
        {"model_id": "Qwen/Qwen3.5-9B"},
        {"model_id": "Qwen/Qwen3.5-35B-A3B"},
        {"model_id": "Qwen/Qwen3.5-4B"},
        {"model_revision": ""},
        {"model_revision": "main"},
        {"model_revision": "a" * 40},
        {"gdn_reset_arch": None},
        {"gdn_reset_arch": "qwen3_5_moe"},
        {"device_capability": None},
        {"device_capability": (8, 9)},
        {"device_capability": (10, 0)},
        {"world_size": True},
        {"world_size": 2},
        {"multimodal": True},
        {"lora_rank": 0},
        {"lora_rank": 16},
        {"lora_alpha": 32},
        {"reentrant_checkpointing": False},
        {"thinking": True},
        {"warmstart_adapter": "adapter"},
        {"multi_turn": True},
        {"rollout_mode": "april"},
    ],
)
def test_unsupported_training_stays_on_stock_path(change):
    assert _enabled()
    assert not _enabled(**change)


def test_old_launch_defaults_to_stock_training():
    options = RuntimeOptions.decode({"algorithm": "sft", "total_steps": 1, "readiness_path": "a"})
    assert options.chalk_kernels is False
    assert options.fsdp_world1_unwrapped is False


@pytest.mark.parametrize("name", ["chalk_kernels", "fsdp_world1_unwrapped"])
@pytest.mark.parametrize("bad", [None, 0, 1, "false", "true", [], {}])
def test_child_rejects_non_boolean_flags(name, bad):
    with pytest.raises(ValueError, match=name):
        RuntimeOptions.decode(
            {"algorithm": "sft", "total_steps": 1, "readiness_path": "a", name: bad}
        )


@pytest.mark.usefixtures("opt_in")
@pytest.mark.parametrize(("batch", "enabled"), [(1, True), (2, False)])
def test_sft_uses_realized_width_in_child_launch(
    monkeypatch, tmp_path, worker_context, batch, enabled
):
    from flash.engine.worker.train.entry import sft_train, sft_train_runner

    monkeypatch.setattr(sft_train, "_cached_model_path", lambda *_: str(tmp_path))
    monkeypatch.setattr(sft_train, "_restore_verl_resume", lambda *a, **kw: 0)
    options = SimpleNamespace(
        model_id=_SFT,
        model_revision=get_model(_SFT).managed_revision,
        spec=None,
        gpu_count=2,
        paths=SimpleNamespace(
            workdir=str(tmp_path), local_dir=str(tmp_path), export_root=str(tmp_path)
        ),
        save_at_steps=(),
        learning_rate=1e-5,
    )
    data = SimpleNamespace(
        rows=[{}, {}],
        train_file="data",
        max_length=64,
        realized_max_length=64,
        multimodal=False,
        processor=None,
    )
    model = SimpleNamespace(
        train_batch_size=batch,
        micro_batch=1,
        token_budget_multiplier=1,
        lora_rank=32,
        lora_alpha=64,
        target_modules="all-linear",
        exclude_modules="text-only",
        warmstart_adapter=None,
        save_freq=1,
        loop_epochs=1,
        gradient_checkpointing=True,
        reentrant_gradient_checkpointing=True,
        update_horizon=1,
    )
    caps = sft_train_runner._SftCapabilities(
        python_bin="python",
        caps={"capability": [9, 0], "gdn_boundary_resets": True},
        gdn_hybrid=True,
        gdn_module=_GDN,
    )
    child = sft_train_runner._prepare_sft_child(
        options, data, model, caps, True, "qwen3_5", context=worker_context
    )
    assert child.world_size == batch
    assert CHALK_TRAINING_ENV not in child.child_env
    runtime, _ = load_launch("sft", child.command[child.command.index("--flash-config") :])
    assert runtime.chalk_kernels is enabled
    assert runtime.fsdp_world1_unwrapped is enabled


@pytest.mark.usefixtures("opt_in")
@pytest.mark.parametrize(
    ("change", "enabled"),
    [
        ({}, True),
        ({"multi_turn": True}, False),
        ({"rollout_mode": "sync"}, False),
        ({"reentrant_checkpointing": False}, False),
        ({"kl_coef": 0.1}, False),
        ({"stop_sequences": ["test"]}, False),
        ({"structured_outputs": {}}, False),
        ({"dp_cards": 2}, False),
        ({"multimodal": True}, False),
        ({"model_revision": ""}, False),
        ({"warmstart_adapter": "adapter"}, False),
    ],
)
def test_grpo_parent_to_child(monkeypatch, tmp_path, worker_context, change, enabled):
    from flash.engine.worker.train.entry import rl_train

    monkeypatch.setattr(
        rl_train, "_build_verl_training_cfg", lambda *a, **kw: {"max_token_len_per_gpu": 64}
    )
    monkeypatch.setattr(rl_train, "_announce_training", lambda *a, **kw: (0, 0))
    monkeypatch.setattr(rl_train, "build_verl_overrides", lambda cfg: [])
    inp = {
        "model_id": _GRPO,
        "model_revision": get_model(_GRPO).managed_revision,
        "dp_cards": 1,
        "lora_rank": 32,
        "lora_alpha": 64,
        "warmstart_adapter": "",
        "kl_coef": 0,
        "reentrant_checkpointing": True,
        "multimodal": False,
        "per_turn_credit": False,
        "mask_truncated_completions": True,
        "stop_sequences": [],
        "image_pad_token_id": None,
        "structured_outputs": None,
        "save_at_steps": [],
        "steps": 1,
        "multi_turn": False,
        "rollout_mode": "april",
    } | change
    path = str(tmp_path / "flash_grpo_launch_config.json")
    files = {
        "readiness_path": "ready",
        "launch_config_path": path,
        "train_pq": "train",
        "val_pq": "val",
        "reward_py": "reward",
        "local_dir": str(tmp_path),
    }
    rl_train._configure_rl_child(
        inp=inp,
        files=files,
        model_path_for_verl="model",
        t_start=0,
        gdn_hybrid=True,
        gdn_module=_GDN,
        caps={"capability": [9, 0], "gdn_boundary_resets": True},
        context=worker_context,
    )
    runtime, _ = load_launch("grpo", ["--flash-config", path])
    assert runtime.chalk_kernels is enabled
    assert runtime.fsdp_world1_unwrapped is enabled
    assert runtime.rollout_mode == inp["rollout_mode"]
    assert runtime.multi_turn is inp["multi_turn"]
