"""Worker policy, including the real parent launch files and child option decoder."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from flash.core.catalog import get_model
from flash.core.spec import EnvironmentSpec, JobSpec
from flash.engine.worker.train.core.child.launch import load_launch
from flash.engine.worker.train.core.child.options import RuntimeOptions
from flash.engine.worker.train.entry.chalk_policy import chalk_training_profile

_SFT = "Qwen/Qwen3.5-9B-Base"
_GRPO = "Qwen/Qwen3.5-0.8B-Base"
_MOE = "Qwen/Qwen3.6-35B-A3B"
_MODELS = (
    _SFT,
    _GRPO,
    "Qwen/Qwen3.5-0.8B",
    "Qwen/Qwen3.5-4B",
    "Qwen/Qwen3.5-9B",
    _MOE,
)
_HUB_REVISIONS = {
    "Qwen/Qwen3.5-9B": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
    _MOE: "345d467b117d1fd5eda9b879a5988de9ae5f47a7",
}


def _arch(model_id):
    return "qwen3_5_moe" if get_model(model_id).is_moe else "qwen3_5"


def _gdn(model_id):
    arch = _arch(model_id)
    return f"transformers.models.{arch}.modeling_{arch}"


def _profile(**changes):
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
    return chalk_training_profile(**(request | changes))


@pytest.mark.parametrize("algorithm", ["sft", "grpo"])
@pytest.mark.parametrize(
    "key",
    ["FLASH_VERL_PYTHON", "Flash_Verl_Python"],
)
def test_user_secrets_cannot_override_training_interpreter(algorithm, key):
    from flash.providers._lifecycle.net.worker import build_worker_env
    from flash.schema.fields import ConfigError, _environment_secrets

    with pytest.raises(ConfigError, match="platform-managed"):
        _environment_secrets([key], algorithm)
    spec = JobSpec(
        model=_SFT if algorithm == "sft" else _GRPO,
        algorithm=algorithm,
        environment=EnvironmentSpec(id="owner/project/env", secrets=(key,)),
    )
    assert key not in build_worker_env(spec, runtime_secrets={key: "1"})


@pytest.mark.parametrize("value", [None, "0", "1"])
def test_automatic_selection_ignores_environment(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("FLASH_CHALK_TRAINING", raising=False)
    else:
        monkeypatch.setenv("FLASH_CHALK_TRAINING", value)
    assert _profile() == "full"
    assert not _profile(world_size=2)


@pytest.mark.parametrize(
    "change",
    [
        {"algorithm": "custom"},
        {"model_id": _GRPO},
        {"model_id": "Qwen/Qwen3.5-9B"},
        {"model_id": "Qwen/Qwen3.5-35B-A3B"},
        {"model_id": "Qwen/Qwen3.5-4B"},
        {"model_revision": ""},
        {"model_revision": "main"},
        {"model_revision": "a" * 40},
        {"gdn_reset_arch": None},
        {"gdn_reset_arch": "qwen3_5_moe"},
        {"device_capability": None},
        {"world_size": True},
        {"world_size": 2},
        {"multimodal": True},
        {"lora_rank": 0},
        {"warmstart_adapter": "adapter"},
        {"multi_turn": True},
        {"rollout_mode": "april"},
    ],
)
def test_unsupported_training_stays_on_stock_path(change):
    assert _profile() == "full"
    assert not _profile(**change)


def test_small_base_sft_requires_the_qualified_revision_and_recipe():
    small = {"model_id": _GRPO, "model_revision": get_model(_GRPO).managed_revision}
    assert _profile(**small) == "full"
    assert _profile(**small, lora_rank=16) == "layers"
    assert _profile(**small, thinking=True) == "layers"
    assert _profile(**small, device_capability=(8, 9)) == "layers"
    assert not _profile(model_id=_GRPO, model_revision="main")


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


@pytest.mark.parametrize("model_id", _MODELS)
@pytest.mark.parametrize(("batch", "enabled"), [(1, True), (2, False)])
def test_sft_uses_realized_width_in_child_launch(
    monkeypatch, tmp_path, worker_context, model_id, batch, enabled
):
    from flash.engine.worker.train.entry import sft_train, sft_train_runner

    monkeypatch.setattr(sft_train, "_cached_model_path", lambda *_: str(tmp_path))
    monkeypatch.setattr(sft_train, "_restore_verl_resume", lambda *a, **kw: 0)
    options = SimpleNamespace(
        model_id=model_id,
        model_revision=get_model(model_id).managed_revision or _HUB_REVISIONS[model_id],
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
        gdn_module=_gdn(model_id),
    )
    if model_id == _MOE:
        # Reject a two-card allocation even when the realized width would be one.
        with pytest.raises(ValueError, match="exactly one GPU"):
            sft_train_runner._prepare_sft_child(
                options, data, model, caps, True, _arch(model_id), context=worker_context
            )
        options.gpu_count = 1
    child = sft_train_runner._prepare_sft_child(
        options, data, model, caps, True, _arch(model_id), context=worker_context
    )
    assert child.world_size == min(batch, options.gpu_count)
    assert "FLASH_CHALK_TRAINING" not in child.child_env
    runtime, _ = load_launch("sft", child.command[child.command.index("--flash-config") :])
    enabled = enabled and model_id != _MOE
    assert runtime.chalk_kernels is enabled
    full = enabled and model_id in (_SFT, _GRPO)
    assert runtime.fsdp_world1_unwrapped is full
    assert runtime.chalk_layer_model == (model_id if enabled and not full else "")


@pytest.mark.parametrize(
    ("change", "enabled"),
    [
        ({}, True),
        *(
            (
                {
                    "model_id": model_id,
                    "model_revision": get_model(model_id).managed_revision
                    or _HUB_REVISIONS[model_id],
                },
                model_id != _MOE,
            )
            for model_id in _MODELS
            if model_id != _GRPO
        ),
        ({"multi_turn": True}, False),
        ({"rollout_mode": "sync"}, True),
        ({"reentrant_checkpointing": False}, True),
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
        gdn_module=_gdn(inp["model_id"]),
        caps={"capability": [9, 0], "gdn_boundary_resets": True},
        context=worker_context,
    )
    runtime, _ = load_launch("grpo", ["--flash-config", path])
    assert runtime.chalk_kernels is enabled
    assert runtime.fsdp_world1_unwrapped is (not change)
    assert runtime.chalk_layer_model == (inp["model_id"] if enabled and change else "")
    assert runtime.rollout_mode == inp["rollout_mode"]
    assert runtime.multi_turn is inp["multi_turn"]


@pytest.mark.parametrize("algorithm", ["sft", "grpo"])
@pytest.mark.parametrize("model_id", _MODELS)
def test_catalog_training_profiles(monkeypatch, algorithm, model_id):
    from flash.runner.lifecycle.preparation import _resolve_model_revision

    model = get_model(model_id)
    hub = Mock()
    hub.HfApi.return_value.model_info.return_value.sha = (
        model.managed_revision or _HUB_REVISIONS[model_id]
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    submitted = _resolve_model_revision(JobSpec(model=model_id, algorithm=algorithm), required=True)
    request = {
        "algorithm": algorithm,
        "model_id": model_id,
        "model_revision": submitted.model_revision,
        "rollout_mode": "april" if algorithm == "grpo" else "sync",
        "gdn_reset_arch": "qwen3_5_moe" if model.is_moe else "qwen3_5",
    }
    full = model_id == _GRPO or (algorithm == "sft" and model_id == _SFT)
    expected = None if model_id == _MOE else ("full" if full else "layers")
    assert _profile(**request) == expected
    for change in (
        {"model_revision": ""},
        {"model_revision": "a" * 40},
        {"model_revision": "main"},
        {"world_size": 2},
        {"multimodal": True},
        {"device_capability": (7, 5)},
        {"gdn_reset_arch": "qwen3_5" if model.is_moe else "qwen3_5_moe"},
    ):
        assert _profile(**(request | change)) is None
    for change in (
        {"device_capability": (8, 0)},
        {"device_capability": (10, 0)},
        {"lora_alpha": 32},
        {"reentrant_checkpointing": False},
    ):
        assert _profile(**(request | change)) == (None if model_id == _MOE else "layers")


@pytest.mark.parametrize("fields", [{}, {"chalk_kernels": True, "fsdp_world1_unwrapped": True}])
def test_layer_request_must_keep_fsdp(fields):
    with pytest.raises(ValueError, match="layer-only"):
        RuntimeOptions("sft", 1, "ready", chalk_layer_model=_SFT, **fields)
