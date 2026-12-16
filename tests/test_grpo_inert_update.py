"""the GRPO trainer's actor update with zero-advantage groups, against CPU stand-ins for verl.

Needs real torch and tensordict (the worker's queue payloads); skipped where they are absent.
"""

from __future__ import annotations

import importlib
import sys
import types
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
tensordict = pytest.importorskip("tensordict")

from flash.engine.worker.train.core.child.options import RuntimeOptions
from flash.engine.worker.train.rl.child.inert_groups import (
    DROPPED_ROW_COUNT,
    UPDATE_SKIPPED,
    ZERO_ADVANTAGE_GROUP_FRACTION,
)

GROUP = 2


class Cfg(dict):
    """the slice of an OmegaConf node the trainer reads: attribute and .get access."""

    __getattr__ = dict.__getitem__


def _config(*, loss_agg_mode="seq-mean-token-sum-norm", loss_mode="vanilla", kl=False, prompts=3):
    actor = Cfg(
        policy_loss=Cfg(loss_mode=loss_mode),
        use_kl_loss=kl,
        entropy_coeff=0.0,
        loss_agg_mode=loss_agg_mode,
        loss_scale_factor=None,
        ppo_mini_batch_size=prompts,
    )
    return Cfg(
        actor_rollout_ref=Cfg(actor=actor, rollout=Cfg(n=GROUP)),
        data=Cfg(train_batch_size=prompts),
    )


class Batch:
    """transfer_queue.KVBatchMeta's surface the trainer uses."""

    def __init__(self, keys, tags, extra_info=None):
        self.keys, self.tags = list(keys), list(tags)
        self.partition_id = "train"
        self.extra_info = {} if extra_info is None else extra_info

    def __len__(self):
        return len(self.keys)

    def select_keys(self, keys):
        index = {key: i for i, key in enumerate(self.keys)}
        return Batch(keys, [self.tags[index[key]] for key in keys], self.extra_info)

    def reorder(self, order):
        self.keys = [self.keys[i] for i in order]
        self.tags = [self.tags[i] for i in order]


class Queue:
    """rows of a step as verl's queue stores them: nested per-response tensors plus the uid."""

    def __init__(self, rows):
        # key -> (uid, advantages list, mask list, score[, extra_fields dict])
        self.rows = rows

    def kv_batch_get(self, keys, partition_id, select_fields):
        from tensordict import NonTensorStack, TensorDict

        def nested(column):
            return torch.nested.nested_tensor(
                [torch.tensor(self.rows[key][column], dtype=torch.float32) for key in keys],
                layout=torch.jagged,
            )

        scores = [[0.0] * (len(self.rows[key][2]) - 1) + [self.rows[key][3]] for key in keys]
        fields = {
            "uid": NonTensorStack(*[self.rows[key][0] for key in keys]),
            "advantages": nested(1),
            "response_mask": nested(2),
            "rm_scores": torch.nested.nested_tensor(
                [torch.tensor(score) for score in scores], layout=torch.jagged
            ),
            "extra_fields": NonTensorStack(
                *[self.rows[key][4] if len(self.rows[key]) > 4 else {} for key in keys]
            ),
        }
        return TensorDict({name: fields[name] for name in select_fields}, batch_size=len(keys))


class WorkerGroup:
    def __init__(self, dp_size=1):
        self._dispatch_info = {"actor": list(range(dp_size))}
        self.sent = []

    def update_actor(self, batch):
        self.sent.append((list(batch.keys), dict(batch.extra_info)))
        return {"metrics": {"actor/grad_norm": 0.5, "actor/entropy_loss": 0.3}}


class UpstreamTrainer:
    """verl's v1 ``_update_actor``: pins both sizes to prompts x group size, then dispatches."""

    def _update_actor(self, batch, metrics):
        size = self.config.actor_rollout_ref.actor.ppo_mini_batch_size * GROUP
        batch.extra_info.update({"global_batch_size": size, "mini_batch_size": size})
        output = self.actor_rollout_wg.update_actor(batch)
        metrics.update(output["metrics"])
        return batch


@pytest.fixture
def recipe(monkeypatch):
    def install(name, **attrs):
        for depth in range(1, len(name.split("."))):
            package = ".".join(name.split(".")[:depth])
            if package not in sys.modules:
                module = types.ModuleType(package)
                module.__path__ = []
                monkeypatch.setitem(sys.modules, package, module)
        module = types.ModuleType(name)
        vars(module).update(attrs)
        monkeypatch.setitem(sys.modules, name, module)

    install("transfer_queue", kv_batch_get=None, kv_batch_put=None)
    install("verl", DataProto=object)
    install("verl.workers.utils.padding", response_to_nested=object)
    importlib.import_module("flash.engine.worker.train.core.child")
    install(
        "flash.engine.worker.train.core.child.trainer",
        FlashSyncTrainer=UpstreamTrainer,
        FlashColocateAsyncTrainer=UpstreamTrainer,
    )
    # import a stand-in-backed copy and make teardown remove it from sys.modules AND from its
    # package attribute (restoring a real module if one was loaded), or a later test importing the
    # real trainer would get this copy.
    name = "flash.engine.worker.train.rl.child.trainer"
    package = importlib.import_module("flash.engine.worker.train.rl.child")
    monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules.pop(name)
    monkeypatch.setattr(package, "trainer", None, raising=False)
    return importlib.import_module("flash.engine.worker.train.rl.child.trainer")


def _trainer(recipe, rows, *, april=False, dp_size=1, **config):
    cls = recipe.FlashAprilGrpoTrainer if april else recipe.FlashGrpoTrainer
    trainer = cls.__new__(cls)
    trainer.config = _config(**config)
    trainer.runtime = RuntimeOptions("grpo", 4, "ready")
    trainer.global_steps = 7
    trainer.actor_rollout_wg = WorkerGroup(dp_size)
    queue = Queue(rows)
    recipe.tq.kv_batch_get = queue.kv_batch_get
    return trainer


def _batch(rows, padding=()):
    tags = [
        {"seq_len": 10 + len(rows[key][2]), **({"is_padding": True} if key in padding else {})}
        for key in rows
    ]
    return Batch(rows, tags)


def _step_rows():
    # live: one of two solved; solved: both solved; failed: both failed, long and truncated.
    return {
        "live_0": ("live", [0.5, 0.5, 0.5], [1, 1, 1], 1.0),
        "live_1": ("live", [-0.5, -0.5], [1, 1], 0.0),
        "solved_0": ("solved", [0.0, 0.0], [1, 1], 1.0),
        "solved_1": ("solved", [0.0, 0.0, 0.0], [1, 1, 1], 1.0),
        "failed_0": ("failed", [0.0] * 6, [1] * 6, 0.0),
        "failed_1": ("failed", [0.0] * 6, [1] * 5 + [0], 0.0),
    }


@pytest.mark.parametrize("april", [False, True])
def test_mixed_step_with_a_fixed_normalizer_updates_only_on_signal_groups(recipe, april):
    rows = _step_rows()
    trainer = _trainer(recipe, rows, april=april, loss_agg_mode="seq-mean-token-mean")
    batch = _batch(rows)
    metrics = {}

    assert trainer._update_actor(batch, metrics) is batch  # metrics and cleanup see every group
    ((keys, info),) = trainer.actor_rollout_wg.sent
    assert keys == ["live_0", "live_1"]
    # the loss still divides by prompts x group size; only the iteration covers fewer rows.
    assert info == {"global_batch_size": 6, "mini_batch_size": 2}
    assert batch.extra_info == {}
    assert isinstance(trainer.actor_rollout_wg, WorkerGroup)  # the real group is restored
    assert metrics[ZERO_ADVANTAGE_GROUP_FRACTION] == pytest.approx(2 / 3)
    assert metrics[DROPPED_ROW_COUNT] == 4.0
    assert metrics[UPDATE_SKIPPED] == 0.0
    assert metrics["actor/grad_norm"] == 0.5
    # 6 trainable rows before, 2 after: the kept rows' mean at the full batch's weight.
    assert metrics["actor/entropy_loss"] == pytest.approx(0.3 * 6 / 2)


def test_flash_default_aggregation_keeps_mixed_steps_whole(recipe):
    rows = _step_rows()
    trainer = _trainer(recipe, rows)
    batch = _batch(rows)
    metrics = {}
    trainer._update_actor(batch, metrics)
    ((keys, info),) = trainer.actor_rollout_wg.sent
    assert keys == list(rows)
    assert info == {"global_batch_size": 6, "mini_batch_size": 6}
    assert metrics[ZERO_ADVANTAGE_GROUP_FRACTION] == pytest.approx(2 / 3)
    assert metrics[DROPPED_ROW_COUNT] == 0.0
    assert metrics["actor/entropy_loss"] == 0.3


@pytest.mark.parametrize("april", [False, True])
def test_all_constant_step_skips_the_update_and_reports_a_zero_gradient(recipe, april, capsys):
    rows = {key: value for key, value in _step_rows().items() if not key.startswith("live")}
    rows["pad_0"] = ("pad", [0.0], [0], 0.0)
    trainer = _trainer(recipe, rows, april=april)
    batch = _batch(rows, padding={"pad_0"})
    metrics = {}
    assert trainer._update_actor(batch, metrics) is batch
    assert trainer.actor_rollout_wg.sent == []
    assert metrics == {
        ZERO_ADVANTAGE_GROUP_FRACTION: 1.0,
        DROPPED_ROW_COUNT: 0.0,
        UPDATE_SKIPPED: 1.0,
        "actor/grad_norm": 0.0,
        "actor/pg_loss": 0.0,
    }
    out = capsys.readouterr().out
    assert "all 2 groups have zero advantage; actor update skipped" in out


def test_all_constant_step_still_updates_under_a_kl_loss(recipe):
    rows = {key: value for key, value in _step_rows().items() if not key.startswith("live")}
    trainer = _trainer(recipe, rows, kl=True)
    metrics = {}
    trainer._update_actor(_batch(rows), metrics)
    assert len(trainer.actor_rollout_wg.sent) == 1
    assert metrics[UPDATE_SKIPPED] == 0.0
    assert metrics["actor/grad_norm"] == 0.5


def test_rounding_residue_of_a_fractional_constant_reward_counts_as_zero(recipe):
    rows = {
        "a_0": ("a", [1.2e-8, 1.2e-8], [1, 1], 0.7),
        "a_1": ("a", [-1.2e-8], [1], 0.7),
    }
    trainer = _trainer(recipe, rows)
    metrics = {}
    trainer._update_actor(_batch(rows), metrics)
    assert metrics[UPDATE_SKIPPED] == 1.0


@pytest.mark.parametrize("rewards", [(1_000_000.0, 1_000_001.0), (0.0, 1e-6), (-1e7, -1e7 + 1.0)])
def test_distinct_rewards_at_any_scale_are_trained_on(recipe, rewards):
    stored = [torch.tensor(value, dtype=torch.float32) for value in rewards]
    mean = torch.stack(stored).mean()
    rows = {
        f"a_{index}": ("a", [float(value - mean)] * 2, [1, 1], float(value))
        for index, value in enumerate(stored)
    }
    trainer = _trainer(recipe, rows, prompts=1)
    metrics = {}
    trainer._update_actor(_batch(rows), metrics)
    assert metrics[UPDATE_SKIPPED] == 0.0
    assert metrics[ZERO_ADVANTAGE_GROUP_FRACTION] == 0.0
    assert len(trainer.actor_rollout_wg.sent) == 1


@pytest.mark.parametrize("size", [2, 4, 8, 16])
def test_equal_fractional_rewards_with_verl_rounding_skip(recipe, size):
    # verl's compute_grpo_outcome_advantage without std: score - torch.mean(stacked scores).
    scores = torch.full((size,), 0.7, dtype=torch.float32)
    advantages = scores - torch.mean(torch.stack(list(scores)))
    rows = {
        f"a_{index}": ("a", [float(advantages[index])] * 3, [1, 1, 1], float(scores[index]))
        for index in range(size)
    }
    trainer = _trainer(recipe, rows, prompts=1)
    metrics = {}
    trainer._update_actor(_batch(rows), metrics)
    assert metrics[UPDATE_SKIPPED] == 1.0


def test_detection_agrees_with_per_turn_credit_on_random_groups(recipe):
    """the inert rule must call a group inert exactly when per_turn_advantages leaves it flat."""
    import random

    from flash.engine.worker.train.rl.child.credit import per_turn_advantages
    from flash.engine.worker.train.rl.child.inert_groups import Row, group_signal

    rng = random.Random(7)
    for _ in range(500):
        size = rng.choice([2, 4])
        metadata = []
        for _ in range(size):
            took_second = rng.random() < 0.8
            spans = ((0, 2), (2, 4) if took_second else (2, 2))
            metadata.append((spans, tuple(float(rng.choice([0, 1])) for _ in range(2))))
        flat = per_turn_advantages(metadata, ["g"] * size, torch.zeros(size, 4))
        rows = [
            Row("g", False, float(flat[i].abs().max()), 1.0, True, 10, turns=metadata[i])
            for i in range(size)
        ]
        assert group_signal(rows)["g"] == bool(flat.abs().sum() > 0), metadata


def test_per_turn_credit_signal_survives_a_constant_episode_reward(recipe):
    """multi-turn: equal episode rewards, different turn rewards -> per-turn advantages are live."""
    from flash.engine.worker.train.rl.child.credit import per_turn_advantages

    spans = ((0, 2), (2, 4))
    metadata = [(spans, (1.0, 0.0)), (spans, (0.0, 1.0))]
    episode = torch.zeros(2, 4)  # both episodes scored 1.0: group-centered episode advantage 0
    credit = per_turn_advantages(metadata, ["g", "g"], episode)
    assert credit.abs().sum() > 0

    def turns(rewards):
        return {"flash_turn_spans": [list(span) for span in spans], "flash_turn_rewards": rewards}

    flat = per_turn_advantages([(spans, (0.7, 0.7))] * 2, ["f", "f"], episode)
    rows = {
        "g_0": ("g", credit[0].tolist(), [1, 1, 1, 1], 1.0, turns([1.0, 0.0])),
        "g_1": ("g", credit[1].tolist(), [1, 1, 1, 1], 1.0, turns([0.0, 1.0])),
        "flat_0": ("flat", flat[0].tolist(), [1] * 4, 1.0, turns([0.7, 0.7])),
        "flat_1": ("flat", flat[1].tolist(), [1] * 4, 1.0, turns([0.7, 0.7])),
    }
    trainer = _trainer(recipe, rows, loss_agg_mode="seq-mean-token-mean", prompts=2)
    trainer.runtime = RuntimeOptions("grpo", 4, "ready", per_turn_credit=True, multi_turn=True)
    metrics = {}
    trainer._update_actor(_batch(rows), metrics)
    ((keys, _),) = trainer.actor_rollout_wg.sent
    assert keys == ["g_0", "g_1"]
    assert metrics[ZERO_ADVANTAGE_GROUP_FRACTION] == 0.5


def test_dropped_step_rebalances_across_data_parallel_ranks(recipe, monkeypatch):
    calls = []

    def partitions(workload, k_partitions, equal_size):
        calls.append((workload.tolist(), k_partitions, equal_size))
        return [[1], [2], [0], [3]]

    monkeypatch.setitem(
        sys.modules,
        "verl.utils.seqlen_balancing",
        SimpleNamespace(
            calculate_workload=lambda lengths: lengths * 2,
            get_seqlen_balanced_partitions=partitions,
        ),
    )
    rows = _step_rows()
    trainer = _trainer(recipe, rows, dp_size=4, loss_agg_mode="seq-mean-token-sum")
    metrics = {}
    trainer._update_actor(_batch(rows), metrics)
    ((keys, info),) = trainer.actor_rollout_wg.sent
    # two signal rows + the two shortest inert rows (solved_0: 2 tokens, solved_1: 3 tokens),
    # in the order of the even split [[1], [2], [0], [3]] of [live_0, live_1, solved_0, solved_1].
    assert keys == ["live_1", "solved_0", "live_0", "solved_1"]
    assert info["mini_batch_size"] == 4
    assert calls == [([26, 24, 24, 26], 4, True)]
    assert metrics[DROPPED_ROW_COUNT] == 2.0


def test_policy_is_resolved_once_and_logged(recipe, capsys):
    rows = _step_rows()
    trainer = _trainer(recipe, rows)
    assert recipe.inert_policy(trainer) == (True, False)
    assert recipe.inert_policy(trainer) == (True, False)
    out = capsys.readouterr().out
    assert out.count("[rl-verl] zero-advantage groups") == 1
    assert "an all-zero step skips the update" in out
    assert "a mixed step keeps them in the update (seq-mean-token-sum-norm" in out
