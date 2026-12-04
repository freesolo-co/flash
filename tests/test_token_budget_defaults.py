"""Memory-checked token budgets and the single-epoch old_log_prob bypass (perf A/B 2026-12-03)."""

from types import SimpleNamespace

import pytest

from flash.engine.plan.vram import grpo_update_peak_gb, sft_gc_on_peak_gb
from flash.engine.worker.train.entry.sft_token_budget import sft_token_budget_multiplier
from flash.engine.worker.train.rl.launch import verl_config


def _rl_inp(model="Qwen/Qwen3.5-9B", engine_len=1024):
    return {"model_id": model, "engine_len": engine_len, "lora_rank": 32, "group_size": 8}


@pytest.mark.parametrize(
    ("model", "gpu", "engine_len", "expected"),
    [
        ("Qwen/Qwen3.5-9B", "H100", 1024, 4),  # the measured A/B shape: -20% step time
        ("Qwen/Qwen3.5-4B", "H100", 1024, 4),  # measured: -48%
        ("Qwen/Qwen3.8-27B", "B200", 1024, 4),
        ("Qwen/Qwen3.5-4B", "H100", 8192, 2),
        ("Qwen/Qwen3.5-9B", "H100", 32768, 1),  # long context keeps one sequence per micro-batch
    ],
)
def test_rl_token_budget_scales_only_where_the_update_fits(model, gpu, engine_len, expected):
    got = verl_config.resolve_rl_token_budget_multiplier(
        _rl_inp(model, engine_len), gpu_type=gpu, sleep_unsupported=False
    )
    assert got == expected


@pytest.mark.parametrize(
    ("gpu", "sleep_unsupported"), [("", False), ("H100", True), ("not-a-gpu", False)]
)
def test_rl_token_budget_falls_back_to_one_sequence(gpu, sleep_unsupported):
    assert (
        verl_config.resolve_rl_token_budget_multiplier(
            _rl_inp(), gpu_type=gpu, sleep_unsupported=sleep_unsupported
        )
        == 1
    )


def test_update_peak_grows_with_the_token_budget():
    one, four = (grpo_update_peak_gb(9.0, 1024 * k) for k in (1, 4))
    assert four > one
    # uncapped logits: a long budget is priced at its full vocabulary projection.
    assert grpo_update_peak_gb(9.0, 4 * 32768) > 80


def _sft_options(model="Qwen/Qwen3.5-9B"):
    return SimpleNamespace(model_id=model, model_revision="a" * 40)


@pytest.mark.parametrize(
    ("model", "seq_len", "card", "expected"),
    [
        ("Qwen/Qwen3.5-9B", 1024, 80.0, 4),
        ("Qwen/Qwen3.6-35B-A3B", 1024, 141.0, 4),
        ("Qwen/Qwen3.5-9B", 8192, 80.0, 2),
        ("Qwen/Qwen3.5-9B", 32768, 80.0, 1),
    ],
)
def test_sft_token_budget_multiplier(model, seq_len, card, expected):
    from flash.core.catalog import MODELS

    info = MODELS[model]
    got = sft_token_budget_multiplier(
        _sft_options(model),
        seq_len=seq_len,
        micro_batch=4,
        gradient_checkpointing=True,
        card_vram_gb=card,
        active_params_b=getattr(info, "active_params_b", None),
        lora_rank=32,
        vocab=info.vocab_size,
        fused_ce=True,
    )
    assert got == expected


@pytest.mark.parametrize(
    ("model", "checkpointing", "card"),
    [("Qwen/Qwen3.5-9B", False, 80.0), ("Qwen/Qwen3.5-9B", True, 0.0), ("org/private", True, 80)],
)
def test_sft_token_budget_needs_checkpointing_a_card_and_a_catalog_size(model, checkpointing, card):
    got = sft_token_budget_multiplier(
        _sft_options(model),
        seq_len=1024,
        micro_batch=4,
        gradient_checkpointing=checkpointing,
        card_vram_gb=card,
        active_params_b=None,
        lora_rank=32,
        vocab=248_320,
        fused_ce=True,
    )
    assert got == 1


def test_sft_gc_on_peak_counts_every_packed_sequence():
    assert sft_gc_on_peak_gb(9.0, 1024, 16) > sft_gc_on_peak_gb(9.0, 1024, 4)


@pytest.mark.parametrize(("epochs", "bypass"), [(1, True), (2, False)])
def test_old_log_prob_bypass_only_with_one_update_per_rollout(epochs, bypass):
    overrides = verl_config._bypass_old_log_prob_overrides({"ppo_epochs": epochs})
    assert ("algorithm.rollout_correction.bypass_mode=True" in overrides) is bypass


def test_bypass_still_reports_entropy_from_the_update():
    overrides = verl_config._bypass_old_log_prob_overrides({"ppo_epochs": 1})
    assert "actor_rollout_ref.actor.calculate_entropy=True" in overrides


@pytest.mark.parametrize(
    "unmeasured",
    [{"fp8_kv": True}, {"target_parameters": ["mlp.experts.gate_up_proj"]}, {"multimodal": True}],
)
def test_bypass_stays_off_where_the_rollout_gap_was_not_measured(unmeasured):
    assert verl_config._bypass_old_log_prob_overrides({"ppo_epochs": 1, **unmeasured}) == []


def test_update_entropy_stands_in_for_the_skipped_old_log_prob_entropy():
    from flash.engine.worker.train.rl.child.metrics import _metric_line

    bypass = _metric_line({"step": 3, "data": {"actor/entropy_loss": 0.42, "actor/pg_loss": 0.1}})
    assert "actor/entropy:0.42" in bypass
    both = _metric_line({"step": 3, "data": {"actor/entropy": 0.5, "actor/entropy_loss": 0.42}})
    assert "actor/entropy:0.5" in both
    assert "actor/entropy:0.42" not in both


def test_thinking_raises_the_grpo_update_estimate_like_the_planner():
    from flash.engine.plan.vram import grpo_update_peak_gb

    plain = grpo_update_peak_gb(9.0, 8192)
    assert grpo_update_peak_gb(9.0, 8192, thinking=True) > plain


def _moe_multiplier(**kw):
    from types import SimpleNamespace

    from flash.core.catalog import MODELS
    from flash.engine.worker.train.entry.sft_token_budget import sft_token_budget_multiplier

    model = "Qwen/Qwen3.6-35B-A3B"
    args = {
        "seq_len": 11_000,
        "micro_batch": 4,
        "gradient_checkpointing": True,
        "card_vram_gb": 141,
        "active_params_b": MODELS[model].active_params_b,
        "lora_rank": 32,
        "vocab": 248_320,
        "fused_ce": True,
        **kw,
    }
    return sft_token_budget_multiplier(SimpleNamespace(model_id=model), **args)


def test_moe_sft_budget_counts_every_expert_adapter():
    """Without catalog geometry the 35B-A3B estimate dropped ~30 GB of expert adapters and chose
    4x at 112.6 GB on a 141 GB H200; counted, 4x is 142.3 GB and no larger budget fits."""
    assert _moe_multiplier() == 1


def test_moe_sft_budget_stays_planned_on_an_unverified_revision():
    assert _moe_multiplier(seq_len=1024, model_revision="f" * 40) == 1
    assert _moe_multiplier(seq_len=1024) == 4


def _gc_off_multiplier(model, *, seq_len, card_vram_gb, **kw):
    from types import SimpleNamespace

    from flash.core.catalog import MODELS
    from flash.engine.worker.train.entry.sft_token_budget import sft_token_budget_multiplier

    info = MODELS[model]
    args = {
        "seq_len": seq_len,
        "micro_batch": 4,
        "gradient_checkpointing": False,
        "card_vram_gb": card_vram_gb,
        "active_params_b": getattr(info, "active_params_b", None) or None,
        "lora_rank": 16,
        "vocab": 248_320,
        "fused_ce": True,
        "hidden": 4096,
        "num_layers": 32,
        **kw,
    }
    return sft_token_budget_multiplier(SimpleNamespace(model_id=model), **args)


def test_short_rows_without_checkpointing_pack_micro_batches():
    """Prod 2026-12-04: 38-token rows left checkpointing off and ran 8 forwards of ~52 tokens per
    step (~2.8 s on a 9B H100); the token budget now packs them."""
    assert _gc_off_multiplier("Qwen/Qwen3.5-9B", seq_len=38, card_vram_gb=80) == 4


def test_long_rows_without_checkpointing_stay_inside_margin_and_headroom():
    from flash.engine.plan.vram import sft_gc_off_peak_gb
    from flash.engine.worker.train.entry.sft_token_budget import SFT_TOKEN_BUDGET_HEADROOM

    for seq_len in (38, 256, 512, 1024, 2048):
        k = _gc_off_multiplier("Qwen/Qwen3.5-9B", seq_len=seq_len, card_vram_gb=80)
        if k > 1:
            from flash.core.catalog import MODELS

            peak = sft_gc_off_peak_gb(
                MODELS["Qwen/Qwen3.5-9B"].params_b,
                active_params_b=None,
                seq_len=seq_len,
                hidden=4096,
                num_layers=32,
                batch=4 * k,
                lora_rank=16,
                model_info=MODELS["Qwen/Qwen3.5-9B"],
            )
            assert peak <= min(SFT_TOKEN_BUDGET_HEADROOM * 80, 80 - 8.0)
    assert _gc_off_multiplier("Qwen/Qwen3.5-9B", seq_len=2048, card_vram_gb=80) == 1


def test_without_checkpointing_unknown_geometry_keeps_one_micro_batch():
    assert _gc_off_multiplier("Qwen/Qwen3.5-9B", seq_len=38, card_vram_gb=80, hidden=None) == 1
    assert _gc_off_multiplier("Qwen/Qwen3.5-9B", seq_len=38, card_vram_gb=80, num_layers=0) == 1
