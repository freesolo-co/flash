"""Learning-rate defaults: the recipe values and that an authored learning_rate still wins."""

from __future__ import annotations

from dataclasses import replace

from flash.core.spec import TrainSpec
from flash.engine.plan.recipe import RECIPE
from flash.engine.worker.train.rl.launch.inputs import _resolve_grpo_options


def test_recipe_learning_rate_defaults() -> None:
    # sweep-backed (2026-12-16, Qwen3.5-9B-Base, rank 32 / alpha 64): see recipe.py comments.
    assert RECIPE.rl.learning_rate == 4e-5
    assert RECIPE.sft.learning_rate == 1e-4
    assert RECIPE.sft.warmup_frac == 0.03


def test_grpo_learning_rate_falls_back_to_recipe_and_honors_override(
    worker_context, monkeypatch
) -> None:
    monkeypatch.setattr(worker_context, "config", replace(worker_context.config, spec=None))
    unset = _resolve_grpo_options(None, RECIPE.rl, False, context=worker_context)
    assert unset["learning_rate"] == RECIPE.rl.learning_rate
    authored = _resolve_grpo_options(
        TrainSpec(learning_rate=1e-5), RECIPE.rl, False, context=worker_context
    )
    assert authored["learning_rate"] == 1e-5
