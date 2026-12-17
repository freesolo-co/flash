from __future__ import annotations

from dataclasses import replace

from flash.core.spec import TrainSpec
from flash.engine.plan.recipe import RECIPE
from flash.engine.worker.train.rl.launch.inputs import _resolve_grpo_options


def test_learning_rate_defaults_and_authored_override(worker_context, monkeypatch) -> None:
    assert (RECIPE.rl.learning_rate, RECIPE.sft.learning_rate, RECIPE.sft.warmup_frac) == (
        4e-5,
        1e-4,
        0.03,
    )
    monkeypatch.setattr(worker_context, "config", replace(worker_context.config, spec=None))
    unset = _resolve_grpo_options(None, RECIPE.rl, False, context=worker_context)
    assert unset["learning_rate"] == 4e-5
    authored = _resolve_grpo_options(
        TrainSpec(learning_rate=1e-5), RECIPE.rl, False, context=worker_context
    )
    assert authored["learning_rate"] == 1e-5
