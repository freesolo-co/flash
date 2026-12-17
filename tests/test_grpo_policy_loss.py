"""[train] policy_loss / loss_agg_mode: schema, spec round trip, verl rendering, and loss math."""

from __future__ import annotations

import importlib.util

import pytest

import flash.engine.worker.train.rl.launch.verl_config as rl_verl
from flash.core.policy_loss import (
    DEFAULT_LOSS_AGG_MODE,
    FLASH_IMPORTANCE_SAMPLING,
    LOSS_AGG_MODES,
    POLICY_LOSSES,
    resolve_policy_loss,
)
from flash.core.spec import JobSpec, TrainSpec
from flash.schema import TRAIN_KEY_MIN_VERSIONS, ConfigError, spec_from_dict
from tests.test_rl_train import _overrides_cfg

_HAS_VERL = (
    importlib.util.find_spec("verl") is not None and importlib.util.find_spec("torch") is not None
)
needs_verl = pytest.mark.skipif(not _HAS_VERL, reason="requires torch and the pinned upstream Verl")


def _raw(algorithm: str = "grpo", **train) -> dict:
    return {
        "model": "Qwen/Qwen3.5-9B-Base",
        "algorithm": algorithm,
        "environment": {"id": "github:owner/repo@main:env/environment.py"},
        "gpu": {},
        "train": dict(train),
    }


def _overrides(**cfg) -> dict[str, str]:
    return dict(
        value.split("=", 1) for value in rl_verl.build_verl_overrides(_overrides_cfg(**cfg))
    )


# ---------------------------------------------------------------------------------------------
# schema + spec


@pytest.mark.parametrize("name", sorted(POLICY_LOSSES))
def test_every_policy_loss_parses_and_survives_the_worker_round_trip(name):
    spec = spec_from_dict(_raw(policy_loss=name), run_id="r")
    assert spec.train.policy_loss == name
    assert JobSpec.from_dict(spec.to_dict()).train.policy_loss == name
    assert JobSpec.from_json(spec.to_json()).train.policy_loss == name


@pytest.mark.parametrize("mode", LOSS_AGG_MODES)
def test_every_loss_agg_mode_parses_and_round_trips(mode):
    spec = spec_from_dict(_raw(loss_agg_mode=mode), run_id="r")
    assert spec.train.loss_agg_mode == mode
    assert JobSpec.from_dict(spec.to_dict()).train.loss_agg_mode == mode


def test_policy_loss_names_are_case_and_whitespace_insensitive():
    spec = spec_from_dict(_raw(policy_loss="  GSPO ", loss_agg_mode="Token-Mean"), run_id="r")
    assert (spec.train.policy_loss, spec.train.loss_agg_mode) == ("gspo", "token-mean")


@pytest.mark.parametrize(
    ("train", "fragment"),
    [
        ({"policy_loss": "grpo"}, 'train.policy_loss must be one of "ppo"'),
        ({"policy_loss": "vanilla"}, "train.policy_loss must be one of"),
        ({"policy_loss": "dro"}, "train.policy_loss must be one of"),
        ({"policy_loss": 1}, "train.policy_loss must be one of"),
        ({"policy_loss": ["ppo"]}, "train.policy_loss must be one of"),
        ({"loss_agg_mode": "token-sum"}, 'train.loss_agg_mode must be one of "seq-mean-token'),
        ({"loss_agg_mode": "mean"}, "train.loss_agg_mode must be one of"),
        ({"loss_agg_mode": True}, "train.loss_agg_mode must be one of"),
        # sapo hard-codes its aggregation in verl; any other authored value would be ignored.
        ({"policy_loss": "sapo", "loss_agg_mode": "token-mean"}, "always aggregates"),
    ],
)
def test_unknown_or_conflicting_values_are_a_config_error(train, fragment):
    with pytest.raises(ConfigError, match=fragment):
        spec_from_dict(_raw(**train), run_id="r")


def test_sapo_accepts_its_own_aggregation_spelled_out():
    spec = spec_from_dict(_raw(policy_loss="sapo", loss_agg_mode="seq-mean-token-mean"), run_id="r")
    assert spec.train.loss_agg_mode == "seq-mean-token-mean"


@pytest.mark.parametrize("key", ["policy_loss", "loss_agg_mode"])
def test_keys_are_rejected_on_sft_and_custom(key):
    value = "gspo" if key == "policy_loss" else "token-mean"
    with pytest.raises(ConfigError, match=f"train.{key} only applies to grpo"):
        spec_from_dict(_raw("sft", **{key: value}), run_id="r")
    custom = _raw("custom", **{key: value})
    custom["custom"] = {"file": "algorithm.py"}
    with pytest.raises(ConfigError):
        spec_from_dict(custom, run_id="r")


def test_unset_keys_are_omitted_so_existing_preparation_digests_are_unchanged():
    spec = spec_from_dict(_raw(), run_id="r")
    assert spec.train.policy_loss is None
    assert spec.train.loss_agg_mode is None
    for payload in (spec.to_dict(), spec.to_internal_dict()):
        assert "policy_loss" not in payload["train"]
        assert "loss_agg_mode" not in payload["train"]
    authored = spec_from_dict(_raw(policy_loss="cispo"), run_id="r").to_dict()["train"]
    assert authored["policy_loss"] == "cispo"
    assert "loss_agg_mode" not in authored


def test_keys_are_published_in_the_train_schema_metadata():
    assert TRAIN_KEY_MIN_VERSIONS["policy_loss"] == "1.5.48"
    assert TRAIN_KEY_MIN_VERSIONS["loss_agg_mode"] == "1.5.48"


def test_direct_trainspec_construction_validates_too():
    with pytest.raises(ValueError, match=r"train\.policy_loss"):
        TrainSpec(policy_loss="reinforce")
    assert TrainSpec(policy_loss="CISPO").policy_loss == "cispo"


# ---------------------------------------------------------------------------------------------
# resolution + verl rendering


def test_resolution_defaults_keep_the_historical_recipe():
    assert resolve_policy_loss(None, None)[::2] == ("ppo", DEFAULT_LOSS_AGG_MODE)
    assert resolve_policy_loss("gspo", None)[2] == "seq-mean-token-mean"
    assert resolve_policy_loss("gspo", "token-mean")[2] == "token-mean"
    assert resolve_policy_loss("sapo", None)[2] == "seq-mean-token-mean"
    assert resolve_policy_loss("cispo", None)[2] == DEFAULT_LOSS_AGG_MODE


def test_default_and_explicit_ppo_render_the_exact_pre_existing_overrides():
    baseline = rl_verl.build_verl_overrides(_overrides_cfg())
    assert not any(".policy_loss." in item or "clip_ratio" in item for item in baseline)
    assert rl_verl.build_verl_overrides(_overrides_cfg(policy_loss="ppo")) == baseline
    assert rl_verl.build_verl_overrides(_overrides_cfg(policy_loss=None)) == baseline


EXPECTED_ACTOR = {
    "importance_sampling": (FLASH_IMPORTANCE_SAMPLING, None, None),
    "cispo": ("cispo", "10.0", "0.2"),
    "gspo": ("gspo", "0.0003", "0.0004"),
    "sapo": ("sapo", None, None),
    "clip_cov": ("clip_cov", None, None),
    "kl_cov": ("kl_cov", None, None),
}


def test_expected_table_covers_every_non_default_loss():
    assert set(EXPECTED_ACTOR) == set(POLICY_LOSSES) - {"ppo"}


@pytest.mark.parametrize("name", sorted(EXPECTED_ACTOR))
def test_each_policy_loss_renders_its_verl_actor_keys(name):
    loss_mode, low, high = EXPECTED_ACTOR[name]
    agg = resolve_policy_loss(name, None)[2]
    overrides = _overrides(policy_loss=name, loss_agg_mode=agg)
    assert overrides["actor_rollout_ref.actor.policy_loss.loss_mode"] == loss_mode
    assert overrides.get("actor_rollout_ref.actor.clip_ratio_low") == low
    assert overrides.get("actor_rollout_ref.actor.clip_ratio_high") == high
    assert overrides["actor_rollout_ref.actor.loss_agg_mode"] == agg
    # the objective around the loss is unchanged: GRPO advantages without std normalization.
    assert overrides["algorithm.adv_estimator"] == "grpo"
    assert overrides["algorithm.norm_adv_by_std_in_grpo"] == "False"


@pytest.mark.parametrize("name", sorted(POLICY_LOSSES))
@pytest.mark.parametrize(
    ("cfg", "bypass"),
    [
        ({}, True),
        # fp8 kv, fused-expert MoE and vision keep the old-log-prob recompute (decoupled mode).
        ({"fp8_kv": True}, False),
        ({"multimodal": True}, False),
        ({"target_parameters": ["mlp.experts.gate_up_proj"]}, False),
        ({"ppo_epochs": 2}, False),
    ],
)
def test_policy_loss_leaves_bypass_and_rollout_correction_untouched(name, cfg, bypass):
    """the loss choice must not change WHICH old log-prob the ratio uses or the TIS correction."""
    overrides = _overrides(
        policy_loss=name, loss_agg_mode=resolve_policy_loss(name, None)[2], **cfg
    )
    assert overrides["algorithm.rollout_correction.rollout_is"] == "token"
    assert overrides["algorithm.rollout_correction.rollout_is_threshold"] == "2.0"
    assert overrides["actor_rollout_ref.rollout.calculate_log_probs"] == "True"
    assert (overrides.get("algorithm.rollout_correction.bypass_mode") == "True") is bypass


@pytest.mark.parametrize("multi_turn", [False, True])
@pytest.mark.parametrize("name", ["gspo", "cispo", "importance_sampling"])
def test_multi_turn_keeps_its_agent_loop_with_any_loss(name, multi_turn):
    overrides = _overrides(policy_loss=name, multi_turn=multi_turn)
    loop = overrides.get("actor_rollout_ref.rollout.agent.default_agent_loop")
    assert loop == ("flash_grpo_multi_turn" if multi_turn else None)
    assert (
        overrides["actor_rollout_ref.actor.policy_loss.loss_mode"]
        == POLICY_LOSSES[name].verl_loss_mode
    )


def _training_cfg(**inp_over):
    inp = {
        "lora_rank": 32,
        "lora_alpha": 64,
        "lr": 1e-5,
        "group_size": 8,
        "prompts_per_step": 16,
        "mask_truncated_completions": True,
        "max_prompt_len": 3072,
        "max_completion": 1024,
        "max_response_len": 1024,
        "multi_turn": False,
        "engine_len": 4096,
        "temperature": 1.0,
        "top_p": 0.95,
        "kl_coef": 0.0,
        "stop_sequences": (),
        "structured_outputs": None,
        "seed": 42,
        "ppo_epochs": 1,
        "steps": 60,
        "warmstart_adapter": "",
        "model_id": "Qwen/Qwen3.5-9B-Base",
        "verl_total_epochs": 2,
        "save_freq": 20,
        "ckpt_to_keep": 1,
        **inp_over,
    }
    return rl_verl._build_verl_training_cfg(
        inp,
        ce_backend="torch",
        train_files="/w/t.parquet",
        val_files="/w/v.parquet",
        model_path="Qwen/Qwen3.5-9B-Base",
        thinking=False,
        loggers=["console"],
        fp8_kv=False,
        enforce_eager=False,
        attention_backend=None,
        mm_encoder_attn_backend=None,
        reward_path="/w/r.py",
        local_dir="/w/ckpt",
        project_name="flash",
        experiment_name="flash-rl-run123",
    )


def test_training_cfg_carries_the_resolved_loss_into_the_overrides():
    cfg = _training_cfg(policy_loss="gspo", loss_agg_mode=None)
    assert (cfg["policy_loss"], cfg["loss_agg_mode"]) == ("gspo", "seq-mean-token-mean")
    rendered = dict(item.split("=", 1) for item in rl_verl.build_verl_overrides(cfg))
    assert rendered["actor_rollout_ref.actor.policy_loss.loss_mode"] == "gspo"
    assert rendered["actor_rollout_ref.actor.loss_agg_mode"] == "seq-mean-token-mean"
    legacy = _training_cfg()
    assert (legacy["policy_loss"], legacy["loss_agg_mode"]) == ("ppo", DEFAULT_LOSS_AGG_MODE)


def test_run_notes_record_the_loss_that_trained():
    from types import SimpleNamespace

    inp = {
        "epochs": 1,
        "group_size": 8,
        "prompts_per_step": 16,
        "max_completion": 1024,
        "engine_len": 4096,
        "kl_coef": 0.0,
        "stop_sequences": (),
        "structured_outputs": None,
        "temperature": 1.0,
        "top_p": 0.95,
        "ppo_epochs": 1,
        "verl_total_epochs": 1,
        "seed": 42,
        "policy_loss": "cispo",
        "loss_agg_mode": "token-mean",
    }
    context = SimpleNamespace(config=SimpleNamespace(thinking=False))
    notes = rl_verl._build_verl_train_notes(
        inp, steps_run=1, retained_prompts=16, reward_history=[], loss_curve=[], context=context
    )
    assert notes["grpo_recipe"]["policy_loss"] == "cispo"
    assert notes["grpo_recipe"]["loss_agg_mode"] == "token-mean"


# ---------------------------------------------------------------------------------------------
# upstream verl: config acceptance, registry, loss math (skipped without torch + pinned verl)


@needs_verl
@pytest.mark.parametrize("name", sorted(POLICY_LOSSES))
def test_upstream_verl_accepts_each_rendered_actor_config(name):
    from verl.utils.config import omega_conf_to_dataclass, validate_config

    from flash.engine.worker.train.core.child.launch import configure
    from flash.engine.worker.train.core.child.options import RuntimeOptions

    agg = resolve_policy_loss(name, None)[2]
    overrides = rl_verl.build_verl_overrides(_overrides_cfg(policy_loss=name, loss_agg_mode=agg))
    config = configure(RuntimeOptions("grpo", 10, "ready"), overrides)
    validate_config(config, use_reference_policy=False, use_critic=False)
    actor = omega_conf_to_dataclass(config.actor_rollout_ref.actor)
    entry = POLICY_LOSSES[name]
    assert actor.policy_loss.loss_mode == entry.verl_loss_mode
    assert actor.loss_agg_mode == agg
    assert actor.clip_ratio_low == (entry.clip_ratio_low if entry.clip_ratio_low else 0.2)
    assert actor.clip_ratio_high == (entry.clip_ratio_high if entry.clip_ratio_high else 0.2)


@needs_verl
def test_actor_worker_registers_every_flash_loss_in_its_own_process(monkeypatch):
    import sys
    from types import SimpleNamespace

    import verl.trainer.ppo.core_algos as core_algos
    from verl.workers.engine_workers import ActorRolloutRefWorker

    import flash.engine.worker.train.core.child.worker as child_worker

    # a fresh actor process: neither the module nor the registry entry exists yet.
    monkeypatch.delitem(core_algos.POLICY_LOSS_REGISTRY, FLASH_IMPORTANCE_SAMPLING, raising=False)
    monkeypatch.delitem(
        sys.modules, "flash.engine.worker.train.rl.child.policy_losses", raising=False
    )
    monkeypatch.setattr(child_worker, "initialize_process", lambda *a, **k: None)
    monkeypatch.setattr(ActorRolloutRefWorker, "__init__", lambda self, *a, **k: None)
    config = SimpleNamespace(model=SimpleNamespace(runtime_options={}))
    child_worker.FlashActorRolloutWorker(config, role="actor_rollout")
    for entry in POLICY_LOSSES.values():
        assert callable(core_algos.get_policy_loss_fn(entry.verl_loss_mode))


def _loss_inputs(seed=0, rows=3, width=6):
    import torch

    generator = torch.Generator().manual_seed(seed)
    old = -torch.rand(rows, width, generator=generator, dtype=torch.float64) * 3
    log_prob = (
        old + 0.4 * torch.randn(rows, width, generator=generator, dtype=torch.float64)
    ).requires_grad_()
    advantages = torch.randn(rows, 1, generator=generator, dtype=torch.float64).expand(rows, width)
    mask = torch.ones(rows, width, dtype=torch.bool)
    mask[0, 4:] = False
    mask[2, 1:] = False
    return old, log_prob, advantages, mask


def _config():
    from types import SimpleNamespace

    return SimpleNamespace(global_batch_info={})


@needs_verl
@pytest.mark.parametrize("agg", ["token-mean", "seq-mean-token-mean", "seq-mean-token-sum-norm"])
def test_importance_sampling_loss_matches_the_reference_formula(agg):
    import torch
    from verl.trainer.ppo.core_algos import get_policy_loss_fn

    import flash.engine.worker.train.rl.child.policy_losses  # noqa: F401

    old, log_prob, advantages, mask = _loss_inputs()
    loss, metrics = get_policy_loss_fn(FLASH_IMPORTANCE_SAMPLING)(
        old_log_prob=old,
        log_prob=log_prob,
        advantages=advantages,
        response_mask=mask,
        loss_agg_mode=agg,
        config=_config(),
    )
    (grad,) = torch.autograd.grad(loss, log_prob)

    # reference: per-token -(pi/pi_old) * A, reduced by hand for each aggregation.
    reference_log_prob = log_prob.detach().clone().requires_grad_()
    per_token = -(torch.exp(reference_log_prob - old) * advantages) * mask
    lengths = mask.sum(-1)
    if agg == "token-mean":
        reference = per_token.sum() / mask.sum()
    elif agg == "seq-mean-token-mean":
        reference = (per_token.sum(-1) / lengths).mean()
    else:
        reference = per_token.sum(-1).mean() / mask.shape[-1]
    (reference_grad,) = torch.autograd.grad(reference, reference_log_prob)
    torch.testing.assert_close(loss, reference)
    torch.testing.assert_close(grad, reference_grad)
    # d/dlogpi of -(pi/pi_old) A is -(pi/pi_old) A: unclipped, so every token carries its ratio.
    if agg == "token-mean":
        expected = -(torch.exp(log_prob.detach() - old) * advantages) * mask / mask.sum()
        torch.testing.assert_close(grad, expected)
    expected_kl = ((old - log_prob.detach()) * mask).sum() / mask.sum()
    assert metrics["actor/ppo_kl"] == pytest.approx(expected_kl.item())


@needs_verl
def test_importance_sampling_loss_applies_rollout_correction_weights():
    import torch
    from verl.trainer.ppo.core_algos import get_policy_loss_fn

    import flash.engine.worker.train.rl.child.policy_losses  # noqa: F401

    old, log_prob, advantages, mask = _loss_inputs(seed=3)
    weights = torch.rand_like(old) * 2
    loss_fn = get_policy_loss_fn(FLASH_IMPORTANCE_SAMPLING)
    weighted, _ = loss_fn(
        old_log_prob=old,
        log_prob=log_prob,
        advantages=advantages,
        response_mask=mask,
        loss_agg_mode="token-mean",
        config=_config(),
        rollout_is_weights=weights,
    )
    expected = (-(torch.exp(log_prob - old) * advantages) * weights * mask).sum() / mask.sum()
    torch.testing.assert_close(weighted, expected)


@needs_verl
def test_on_policy_gradients_agree_and_off_policy_clipping_differs():
    """at ratio 1 every loss's gradient is -A * grad log pi (up to aggregation); off-policy they part.

    this is the property that makes the choice meaningful under bypass mode, where the ratio is
    pi_train / pi_rollout rather than exactly 1.
    """
    import torch
    from verl.trainer.ppo.core_algos import get_policy_loss_fn
    from verl.workers.config import ActorConfig, PolicyLossConfig

    import flash.engine.worker.train.rl.child.policy_losses  # noqa: F401

    def grad_for(name, old, log_prob, advantages, mask):
        entry = POLICY_LOSSES[name]
        config = ActorConfig(
            strategy="fsdp",
            rollout_n=1,
            ppo_micro_batch_size_per_gpu=1,
            clip_ratio_low=entry.clip_ratio_low or 0.2,
            clip_ratio_high=entry.clip_ratio_high or 0.2,
            policy_loss=PolicyLossConfig(loss_mode=entry.verl_loss_mode),
        )
        leaf = log_prob.detach().clone().requires_grad_()
        loss, _ = get_policy_loss_fn(entry.verl_loss_mode)(
            old_log_prob=old,
            log_prob=leaf,
            advantages=advantages,
            response_mask=mask,
            loss_agg_mode="token-mean",
            config=config,
        )
        return torch.autograd.grad(loss, leaf)[0]

    old, log_prob, advantages, mask = _loss_inputs(seed=7)
    on_policy = {
        name: grad_for(name, old, old.clone(), advantages, mask)
        for name in ("ppo", "importance_sampling", "cispo", "gspo")
    }
    reference = -advantages * mask / mask.sum()
    for name in ("ppo", "importance_sampling", "cispo", "gspo"):
        torch.testing.assert_close(on_policy[name], reference)
    off_policy = {
        name: grad_for(name, old, log_prob, advantages, mask)
        for name in ("ppo", "importance_sampling", "cispo")
    }
    # cispo never zeroes a token's gradient; ppo-clip zeroes the clipped ones.
    assert (off_policy["cispo"][mask] != 0).all()
    assert (off_policy["ppo"][mask] == 0).any()
    assert not torch.allclose(off_policy["importance_sampling"], off_policy["cispo"])


# ---------------------------------------------------------------------------------------------
# loss_horizon


def test_loss_horizon_parses_round_trips_and_is_omitted_when_unset():
    spec = spec_from_dict(_raw(loss_horizon=" Max_Response "), run_id="r")
    assert spec.train.loss_horizon == "max_response"
    assert JobSpec.from_dict(spec.to_dict()).train.loss_horizon == "max_response"
    assert JobSpec.from_json(spec.to_json()).train.loss_horizon == "max_response"
    unset = spec_from_dict(_raw(), run_id="r")
    assert unset.train.loss_horizon is None
    for payload in (unset.to_dict(), unset.to_internal_dict()):
        assert "loss_horizon" not in payload["train"]
    assert TRAIN_KEY_MIN_VERSIONS["loss_horizon"] == "1.5.67"


@pytest.mark.parametrize(
    ("train", "match"),
    [
        ({"loss_horizon": "constant"}, "train.loss_horizon must be one of"),
        ({"loss_horizon": "max_response", "loss_agg_mode": "token-mean"}, "only applies to"),
        ({"loss_horizon": "max_response", "policy_loss": "gspo"}, "only applies to"),
        ({"loss_horizon": "max_response", "policy_loss": "sapo"}, "only applies to"),
    ],
)
def test_loss_horizon_rejects_values_the_aggregation_would_ignore(train, match):
    with pytest.raises((ConfigError, ValueError), match=match):
        spec_from_dict(_raw(**train), run_id="r")


def test_loss_horizon_is_rejected_on_sft():
    with pytest.raises(ConfigError, match=r"train\.loss_horizon only applies to grpo"):
        spec_from_dict(_raw("sft", loss_horizon="max_response"), run_id="r")


def test_micro_batch_horizon_renders_the_pre_existing_overrides():
    baseline = rl_verl.build_verl_overrides(_overrides_cfg())
    assert not any("loss_scale_factor" in item for item in baseline)
    assert rl_verl.build_verl_overrides(_overrides_cfg(loss_horizon="micro_batch")) == baseline


def test_max_response_horizon_pins_verls_loss_scale_factor_to_the_response_cap():
    cfg = _overrides_cfg(loss_horizon="max_response")
    overrides = dict(value.split("=", 1) for value in rl_verl.build_verl_overrides(cfg))
    assert overrides["actor_rollout_ref.actor.loss_scale_factor"] == str(cfg["max_response_len"])
    assert overrides["actor_rollout_ref.actor.loss_agg_mode"] == "seq-mean-token-sum-norm"
