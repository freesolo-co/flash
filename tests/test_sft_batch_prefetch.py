"""Packed batches retain ordering with a bounded, persistent producer pool."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from flash.engine.worker.train.core.child.options import RuntimeOptions
from tests.test_verl_child_plugins import _sft_recipe


@pytest.mark.parametrize("workers", [0, 2])
def test_restored_iterator_preserves_training_rng(monkeypatch, workers):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchdata")
    recipe = _sft_recipe(monkeypatch)

    def loader():
        config = SimpleNamespace(
            model=SimpleNamespace(runtime_options=RuntimeOptions("sft", 9, "ready").encode()),
            data=SimpleNamespace(train_batch_size=4, pad_mode="right", num_workers=workers),
        )
        return recipe.FlashSFTTrainer(config).train_dataloader

    with torch.random.fork_rng(devices=[]):
        original = loader()
        batches = iter(original)
        assert next(batches) == [0, 1, 2, 3]
        state = original.state_dict()
        rng = torch.get_rng_state()
        expected = next(batches)
        sample = torch.rand(8)

        resumed = loader()
        torch.set_rng_state(rng)
        resumed.load_state_dict(state)
        assert next(iter(resumed)) == expected == [4, 5, 6, 7]
        assert torch.equal(torch.get_rng_state(), rng)
        assert torch.equal(torch.rand(8), sample)


@pytest.mark.parametrize("workers", [0, 2])
def test_mid_epoch_resume_requires_matching_loader_cursor(monkeypatch, workers):
    pytest.importorskip("torchdata")
    config = SimpleNamespace(
        model=SimpleNamespace(runtime_options=RuntimeOptions("sft", 9, "ready").encode()),
        data=SimpleNamespace(train_batch_size=4, pad_mode="right", num_workers=workers),
    )
    loader = _sft_recipe(monkeypatch).FlashSFTTrainer(config).train_dataloader
    batches = iter(loader)
    next(batches)
    stale = loader.state_dict()
    next(batches)
    correct = loader.state_dict()
    inconsistent = deepcopy(correct)
    sampler = inconsistent["_snapshot"]["_main_snapshot"] if workers else inconsistent
    sampler["_sampler_iter_state"]["samples_yielded"] = 4
    for state in (None, {}, stale, inconsistent, {**correct, "_iterator_finished": True}):
        recipe = _sft_recipe(monkeypatch, resume_step=2, loader_state=state)
        with pytest.raises(RuntimeError, match="SFT dataloader cursor"):
            recipe.FlashSFTTrainer(config)
    # At step 5 the same two batches have been consumed in the next epoch.
    recipe = _sft_recipe(monkeypatch, resume_step=5, loader_state=correct)
    assert list(recipe.FlashSFTTrainer(config).train_dataloader) == [[8, 9]]


@pytest.mark.parametrize("workers", [0, 2, 4])
def test_prefetch_pool_is_bounded_and_zero_workers_supported(monkeypatch, workers):
    pytest.importorskip("torchdata")
    recipe = _sft_recipe(monkeypatch)
    trainer = recipe.FlashSFTTrainer(
        SimpleNamespace(
            model=SimpleNamespace(runtime_options=RuntimeOptions("sft", 9, "ready").encode()),
            data=SimpleNamespace(train_batch_size=4, pad_mode="right", num_workers=workers),
        )
    )
    loader = trainer.train_dataloader
    assert loader.drop_last is False
    assert loader.batch_size == 4
    assert loader.num_workers == workers
    assert loader.persistent_workers is bool(workers)
    assert loader.prefetch_factor == (2 if workers else None)
