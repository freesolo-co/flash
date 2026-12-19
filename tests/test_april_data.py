"""APRIL prompt supply: resumes and epoch boundaries keep Flash's rollout identities exact."""

from __future__ import annotations

import importlib
import random
import sys
import types
from types import SimpleNamespace

import pytest

from flash.engine.worker.train.core.child.april_data import (
    discard_restored_rollouts,
    distinct_step_batch,
)
from flash.engine.worker.train.rl.rollout.identity import PartialRolloutIdentityLedger

GROUP = 4


class Loader:
    """Upstream async fetch: one prompt per call, a reshuffled epoch restarts mid-batch."""

    def __init__(self, size, seed=0, start=0):
        self.size, self.rng, self.order = size, random.Random(seed), []
        self.epochs = 0
        self._refill()
        self.order = self.order[start:]

    def _refill(self):
        self.order = list(range(self.size))
        self.rng.shuffle(self.order)
        self.epochs += 1

    def fetch(self):
        if not self.order:
            self._refill()
        return {"index": [self.order.pop(0)]}


class Trainer:
    def __init__(self, size, seed=0, start=0):
        self.loader = Loader(size, seed, start)
        self.train_dataset = range(size)
        self.global_steps = 1

    def _fetch_one_gen_batch(self):
        return self.loader.fetch()


def concat(chunks):
    return {"index": [i for c in chunks for i in c["index"]]}


def assign(batch, step):
    batch["global_steps"] = step


def upstream_batch(trainer, n):
    """The pinned verl _next_train_batch with gen_batch_size=1 (no distinctness)."""
    batch = concat([trainer._fetch_one_gen_batch() for _ in range(n)])
    assign(batch, trainer.global_steps)
    return batch


def register(ledger, batch):
    step = batch["global_steps"]
    return ledger.register(
        {"optimizer_step": step, "sample_index": i, "rollout_ordinal": o, "validate": False}
        for i in batch["index"]
        for o in range(GROUP)
    )


def run_steps(trainer, ledger, make_batch, prompts, steps):
    """Fresh-run order: warm-up and first batch at step 1, then one batch per step."""
    register(ledger, make_batch(trainer, prompts))
    for step in range(1, steps + 1):
        trainer.global_steps = step
        register(ledger, make_batch(trainer, prompts))
        ledger.seal(step - 1) if step > 1 else None


def ours(trainer, n):
    return distinct_step_batch(trainer, n, concat=concat, assign_step=assign)


def test_upstream_fetch_repeats_an_example_across_an_epoch_boundary():
    """Reproduces "248 unique identities in 256 entries" with the unmodified upstream fetch."""
    failures = []
    for seed in range(50):
        trainer = Trainer(size=40, seed=seed, start=30)  # 10 prompts left in the epoch
        ledger = PartialRolloutIdentityLedger(16, GROUP, inflight_batches=2)
        try:
            run_steps(trainer, ledger, upstream_batch, 16, steps=12)
        except ValueError as error:
            failures.append(str(error))
    assert failures, "upstream fetch never repeated an example; the regression scenario is wrong"
    assert all("unique identities" in f or "overlapping" in f for f in failures)


@pytest.mark.parametrize("seed", range(25))
@pytest.mark.parametrize(("size", "prompts", "start"), [(40, 16, 30), (33, 16, 0), (64, 32, 50)])
def test_every_submission_step_gets_distinct_examples_across_epochs(seed, size, prompts, start):
    trainer = Trainer(size=size, seed=seed, start=start)
    ledger = PartialRolloutIdentityLedger(prompts, GROUP, inflight_batches=2)
    run_steps(trainer, ledger, ours, prompts, steps=20)
    assert trainer.loader.epochs > 3


def test_a_skipped_repeat_is_replaced_by_the_next_prompt():
    trainer = Trainer(size=4)
    trainer.loader.order = [0, 1]
    trainer.loader.rng = SimpleNamespace(shuffle=lambda order: order.sort(reverse=True))
    first = ours(trainer, 2)
    second = ours(trainer, 2)  # next epoch is [3, 2, 1, 0]; same step, so 0/1 may not repeat
    assert first["index"] == [0, 1]
    assert second["index"] == [3, 2]
    assert second["global_steps"] == 1


def test_a_new_step_may_revisit_examples():
    trainer = Trainer(size=4)
    ours(trainer, 4)
    trainer.global_steps = 2
    assert sorted(ours(trainer, 4)["index"]) == [0, 1, 2, 3]


def test_a_step_that_cannot_be_filled_fails_instead_of_looping():
    trainer = Trainer(size=4)
    ours(trainer, 4)
    with pytest.raises(RuntimeError, match="could not draw 1 distinct prompts for step 1"):
        ours(trainer, 1)


class FakeQueue:
    def __init__(self, items):
        self.items = dict(items)
        self.cleared = []

    def kv_list(self, partition_id):
        return {partition_id: dict(self.items)} if self.items else {}

    def kv_clear(self, keys, partition_id):
        self.cleared.append((sorted(keys), partition_id))
        for key in keys:
            self.items.pop(key)


@pytest.fixture
def queue(monkeypatch):
    def install(items):
        fake = FakeQueue(items)
        module = types.ModuleType("transfer_queue")
        module.kv_list, module.kv_clear = fake.kv_list, fake.kv_clear
        monkeypatch.setitem(sys.modules, "transfer_queue", module)
        return fake

    return install


def test_resume_discards_restored_prompts_and_trajectories(queue, capsys):
    fake = queue(
        {
            "a": {"is_prompt": True, "status": "running"},
            "b": {"is_prompt": True, "status": "finish"},
            "a_0": {"status": "finish"},
            "b_0": {"status": "finish"},
            "b_1": {"status": "finish"},
        }
    )
    trainer = SimpleNamespace(global_steps=52, _restored_tq_prompt_count=2)
    assert discard_restored_rollouts(trainer) == (2, 3)
    assert trainer._restored_tq_prompt_count == 0
    assert fake.items == {}
    assert fake.cleared == [(["a", "a_0", "b", "b_0", "b_1"], "train")]
    assert "APRIL resume at step 52: discarded 2 in-flight prompt groups and 3 rollouts" in (
        capsys.readouterr().out
    )


def test_fresh_run_has_nothing_to_discard(queue, capsys):
    fake = queue({})
    trainer = SimpleNamespace(global_steps=0, _restored_tq_prompt_count=0)
    assert discard_restored_rollouts(trainer) == (0, 0)
    assert fake.cleared == []
    assert capsys.readouterr().out == ""


def test_resume_after_discard_registers_whole_batches():
    """Reproduces "96 unique identities in 96 entries; expected exactly 128": upstream re-issued
    the restored in-flight groups as a partial batch and topped up the warm-up partially."""
    prompts, restored = 16, 4
    ledger = PartialRolloutIdentityLedger(prompts, GROUP, inflight_batches=2)
    trainer = Trainer(size=200, start=120)
    trainer.global_steps = 53
    partial = upstream_batch(trainer, prompts - restored)
    with pytest.raises(ValueError, match="expected exactly 64"):
        register(ledger, partial)
    # after the discard, verl's warm-up asks for a whole batch (restored count is 0)
    register(ledger, ours(trainer, prompts))
    register(ledger, ours(trainer, prompts))
    for step in range(54, 60):
        trainer.global_steps = step
        register(ledger, ours(trainer, prompts))
        ledger.seal(step - 1)


def _stub_trainer_module(monkeypatch):
    """Import the real trainer module against CPU stand-ins for verl."""

    class Base:
        def __init__(self, config):
            self.config = config

        def on_sample_begin(self):
            self.events.append("begin")
            return "begun"

        def on_sample_end(self):
            self.events.append("end")
            return "ended"

        def _load_checkpoint(self):
            self.loaded = True
            return "loaded"

        def _next_train_batch(self, num_prompts=None):
            return ("upstream", num_prompts)

    tu = SimpleNamespace(
        concat_tensordict=concat,
        assign_non_tensor_data=lambda batch, key, value: batch.__setitem__(key, value),
    )
    stubs = {
        "omegaconf": {"OmegaConf": SimpleNamespace()},
        "verl.trainer.ppo.utils": {"Role": SimpleNamespace()},
        "verl.trainer.ppo.v1.trainer_colocate_async": {"PPOTrainerColocateAsync": Base},
        "verl.trainer.ppo.v1.trainer_sync": {"PPOTrainerSync": Base},
        "flash.engine.worker.train.core.child.replay": {
            "BoundedReplayBuffer": object,
            "BoundedReplayBufferAsync": object,
        },
        "flash.engine.worker.train.core.child.tracking": {"publish_tracking_link": lambda _: None},
        "verl.utils": {"tensordict_utils": tu},
        "verl.utils.tensordict_utils": vars(tu),
    }
    for name, attrs in stubs.items():
        for depth in range(1, len(name.split("."))):  # parent packages only
            package = ".".join(name.split(".")[:depth])
            if package not in sys.modules and not package.startswith("flash"):
                module = types.ModuleType(package)
                module.__path__ = []
                monkeypatch.setitem(sys.modules, package, module)
        module = types.ModuleType(name)
        module.__path__ = []
        vars(module).update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    name = "flash.engine.worker.train.core.child.trainer"
    # placeholder first so monkeypatch removes the stub-built module after the test
    monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules.pop(name)
    return importlib.import_module(name)


class Data(dict):
    def __getattr__(self, name):
        return self[name]


@pytest.mark.parametrize("name", ["FlashSyncTrainer", "FlashColocateAsyncTrainer"])
def test_generation_timers_preserve_hooks_and_accumulate_per_step(monkeypatch, name):
    module = _stub_trainer_module(monkeypatch)
    cls = getattr(module, name)
    trainer = cls.__new__(cls)
    trainer.events = []
    ticks = iter([1.0, 3.0, 3.25, 10.0, 11.0, 11.5, 25.0, 27.0, 27.5])
    monkeypatch.setattr(module, "monotonic", lambda: next(ticks))
    trainer.timing_raw = {"gen": 3.75}
    for _ in range(2):
        assert trainer.on_sample_begin() == "begun"
        assert trainer.on_sample_end() == "ended"
    assert trainer.events == ["begin", "end"] * 2
    assert trainer.timing_raw == {"gen": 3.75, "gen_sample": 3.0, "gen_finalize": 0.75}
    trainer.timing_raw = {}
    trainer.on_sample_begin()
    trainer.on_sample_end()
    assert trainer.timing_raw == {"gen_sample": 2.0, "gen_finalize": 0.5}


def test_colocate_async_trainer_uses_the_april_supply(monkeypatch, queue):
    module = _stub_trainer_module(monkeypatch)
    fake = queue({"p": {"is_prompt": True, "status": "pending"}})
    trainer = module.FlashColocateAsyncTrainer.__new__(module.FlashColocateAsyncTrainer)
    trainer.config = SimpleNamespace(data=Data(train_batch_size=3, gen_batch_size=1))
    trainer.global_steps = 7
    trainer.train_dataset = range(10)
    trainer.loader = Loader(10)
    trainer._fetch_one_gen_batch = trainer.loader.fetch
    assert trainer._load_checkpoint() == "loaded"
    assert fake.items == {}
    assert trainer._restored_tq_prompt_count == 0
    batch = trainer._next_train_batch()
    assert len(set(batch["index"])) == 3
    assert batch["global_steps"] == 7
    assert len(trainer._next_train_batch(2)["index"]) == 2
    trainer.config.data["gen_batch_size"] = 3
    assert trainer._next_train_batch(3) == ("upstream", 3)
