"""GRPO startup: sub-phase timing, the cuda-graph capture ladder, and the opt-in compile cache."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from flash.engine.worker.runtime import phases
from tests.test_verl_child_plugins import _import_recipe, _modules


def _records(capsys):
    return [
        json.loads(line.split(phases.PREFIX, 1)[1])
        for line in capsys.readouterr().out.splitlines()
        if phases.PREFIX in line
    ]


def _completed(records):
    return [r["phase"] for r in records if r["state"] == "completed"]


# ---------------------------------------------------------------- phase primitives


def test_span_records_once_and_record_phase_rejects_bad_values(monkeypatch, capsys):
    now = [5.0]
    monkeypatch.setattr(phases.time, "monotonic", lambda: now[0])
    timings = phases.PhaseTimings(started=0)
    context = SimpleNamespace(phase_timings=timings)
    span = phases.PhaseSpan("first_rollout_generation", context=context, step=1)
    now[0] = 12.0
    span.finish()
    span.finish(failed=True)  # idempotent: the second call is ignored
    phases.record_phase("ray_start", 4.5, context=context)
    for bad in (-1, float("nan"), float("inf"), "3", None, 10**1000):
        phases.record_phase("ray_start", bad, context=context)
    assert timings.snapshot()["longest_phase_s"] == {
        "first_rollout_generation": 7.0,
        "ray_start": 4.5,
    }
    assert [r["state"] for r in _records(capsys)] == ["started", "completed", "completed"]
    # sub-phases are diagnostic: none of them starts the billing meter.
    assert timings.billing_started is None


def test_timing_failures_never_reach_the_training_code(monkeypatch):
    class Broken:
        def observe(self, value):
            raise RuntimeError("observer down")

    def broken_print(*args, **kwargs):
        raise ValueError("stdout gone")

    monkeypatch.setattr("builtins.print", broken_print)
    context = SimpleNamespace(phase_timings=Broken())
    with phases.training_phase("actor_model_init", context=context):
        result = 7
    phases.PhaseSpan("first_rollout_generation", context=context).finish()
    phases.record_phase("ray_start", 1.0, context=context)
    assert result == 7


def test_new_sub_phases_are_registered():
    assert {
        "ray_start",
        "tokenizer_init",
        "dataloader_init",
        "resource_pool_init",
        "actor_model_init",
        "rollout_engine_init",
        "vllm_memory_profile",
        "kv_cache_init",
        "cuda_graph_capture",
        "checkpoint_restore",
        "initial_weight_sync",
        "first_rollout_generation",
        "first_rollout_offload",
        "first_old_log_prob",
        "first_ref_log_prob",
        "first_advantage",
        "first_actor_update",
        "first_step_weight_sync",
    } <= phases.PHASES


# ---------------------------------------------------------------- trainer hooks


class _UpstreamTrainer:
    """The upstream V1 lifecycle, reduced to the hook order flash instruments."""

    def __init__(self, config=None):
        self.global_steps = 0

    def _init_tokenizer(self):
        pass

    def _init_dataloader(self):
        pass

    def _init_resource_pool_mgr(self):
        self.resource_pool_manager = SimpleNamespace(create_resource_pool=lambda: "pools")

    def _load_checkpoint(self):
        pass

    def on_init_end(self):
        pass

    def init(self):
        self._init_tokenizer()
        self._init_dataloader()
        self._init_resource_pool_mgr()
        assert self.resource_pool_manager.create_resource_pool() == "pools"
        self._load_checkpoint()
        self.on_init_end()

    def prepare_step(self):
        return {}

    def on_sample_begin(self):
        pass

    def on_sample_end(self):
        pass

    def _compute_old_log_prob(self, batch, metrics):
        return batch

    def _compute_ref_log_prob(self, batch, metrics):
        return batch

    def _compute_advantage(self, batch, metrics):
        return batch

    def _update_actor(self, batch, metrics):
        return batch

    def step(self, metrics, timing_raw):
        self.prepare_step()
        self.on_sample_begin()
        self.on_sample_end()
        batch = self._compute_old_log_prob("batch", metrics=metrics)
        batch = self._compute_ref_log_prob(batch, metrics=metrics)
        batch = self._compute_advantage(batch, metrics=metrics)
        if getattr(self, "fail_update", False):
            raise RuntimeError("update failed")
        return self._update_actor(batch, metrics=metrics)

    def on_step_end(self):
        pass


def _trainer_module(monkeypatch):
    _modules(
        monkeypatch,
        {
            "omegaconf": {"OmegaConf": object},
            "ray": {"remote": lambda cls: cls},
            "verl.trainer.ppo.utils": {
                "Role": SimpleNamespace(
                    Actor="actor", ActorRollout="ar", ActorRolloutRef="arr", RefPolicy="ref"
                )
            },
            "flash.engine.worker.train.core.child.worker": {"FlashActorRolloutWorker": object},
            "verl.trainer.ppo.v1.trainer_sync": {"PPOTrainerSync": _UpstreamTrainer},
            "flash.engine.worker.train.core.child.queue": {"_init_transfer_queue": lambda _: None},
            "flash.engine.worker.train.core.child.replay": {"BoundedReplayBuffer": object},
            "flash.engine.worker.train.core.child.tracking": {
                "publish_tracking_link": lambda _: None
            },
        },
    )
    return _import_recipe(monkeypatch, "flash.engine.worker.train.core.child.trainer")


def _trainer(recipe):
    trainer = object.__new__(recipe.FlashSyncTrainer)
    _UpstreamTrainer.__init__(trainer)
    trainer.role_worker_mapping = {}
    return trainer


def test_trainer_initialization_is_split_into_hook_phases(monkeypatch, capsys):
    recipe = _trainer_module(monkeypatch)
    trainer = _trainer(recipe)
    trainer.init()
    assert _completed(_records(capsys)) == [
        "tokenizer_init",
        "dataloader_init",
        "resource_pool_init",
        "checkpoint_restore",
        "initial_weight_sync",
    ]


def test_first_update_sub_phases_are_emitted_only_for_the_first_step(monkeypatch, capsys):
    recipe = _trainer_module(monkeypatch)
    trainer = _trainer(recipe)
    for step in (1, 2):
        trainer.global_steps = step
        trainer.step({}, {})
        trainer.on_step_end()
    records = _records(capsys)
    assert _completed(records) == [
        "first_rollout_generation",
        "first_rollout_offload",
        "first_old_log_prob",
        "first_ref_log_prob",
        "first_advantage",
        "first_actor_update",
        "first_update",
        "first_step_weight_sync",
        "steady_update",
    ]
    nested = {r["phase"]: r.get("update") for r in records if r["state"] == "completed"}
    assert nested["first_actor_update"] == 1


def test_a_failed_first_step_closes_the_generation_span_as_failed(monkeypatch, capsys):
    recipe = _trainer_module(monkeypatch)
    trainer = _trainer(recipe)
    trainer.global_steps = 1

    def stuck_sampling():
        raise RuntimeError("rollout died")

    trainer.on_sample_end = stuck_sampling  # generation never reaches on_sample_end
    with pytest.raises(RuntimeError, match="rollout died"):
        trainer.step({}, {})
    states = {(r["phase"], r["state"]) for r in _records(capsys)}
    assert ("first_rollout_generation", "failed") in states
    assert ("first_rollout_generation", "completed") not in states
    assert trainer._flash_generation_span is None


def test_ray_start_is_measured_from_the_launcher_wall_clock(monkeypatch, capsys):
    recipe = _trainer_module(monkeypatch)
    monkeypatch.setattr(recipe.time, "time", lambda: 130.0)
    monkeypatch.setenv(recipe.LAUNCH_WALL_TIME_ENV, "100.0")
    recipe.record_ray_start()
    monkeypatch.setenv(recipe.LAUNCH_WALL_TIME_ENV, "not-a-time")
    recipe.record_ray_start()  # never raises
    monkeypatch.delenv(recipe.LAUNCH_WALL_TIME_ENV)
    recipe.record_ray_start()
    records = _records(capsys)
    assert [(r["phase"], r["seconds"]) for r in records] == [("ray_start", 30.0)]


# ---------------------------------------------------------------- worker-side hooks


def test_vllm_worker_times_profile_kv_and_graph_capture(monkeypatch, capsys):
    class Runner:
        def capture_model(self):
            return 123

    class Worker:
        def __init__(self):
            self.model_runner = Runner()

        def determine_available_memory(self):
            return 1

        def initialize_from_config(self, kv_cache_config):
            return kv_cache_config

        def load_model(self, *args, **kwargs):
            return None

        def compile_or_warm_up_model(self):
            return self.model_runner.capture_model()

    _modules(
        monkeypatch,
        {
            "vllm.v1.worker.gpu_worker": {"Worker": Worker},
            "flash.engine.worker.train.core.child.flashinfer_cache": {
                "activate_current": lambda: None
            },
        },
    )
    recipe = _import_recipe(monkeypatch, "flash.engine.worker.train.core.child.vllm_worker")
    worker = recipe.FlashGPUWorker()
    worker.determine_available_memory()
    assert worker.initialize_from_config("kv") == "kv"
    assert worker.compile_or_warm_up_model() == 123
    assert worker.compile_or_warm_up_model() == 123  # never double-wrapped
    assert _completed(_records(capsys)) == [
        "vllm_memory_profile",
        "kv_cache_init",
        "cuda_graph_capture",
        "compilation_and_warmup",
        "cuda_graph_capture",
        "compilation_and_warmup",
    ]
    recipe.time_graph_capture(None)  # a runner without capture_model is left alone
    recipe.time_graph_capture(SimpleNamespace())


def test_actor_init_model_keeps_the_upstream_dispatch_registration(monkeypatch, capsys):
    registered = []

    def register(**kwargs):
        def decorate(function):
            registered.append((function.__name__, kwargs))
            return function

        return decorate

    class Upstream:
        def init_model(self):
            return "initialized"

    _modules(
        monkeypatch,
        {
            "verl.single_controller.base.decorator": {
                "Dispatch": SimpleNamespace(ONE_TO_ALL="one_to_all"),
                "register": register,
            },
            "verl.workers.engine_workers": {
                "ActorRolloutRefWorker": Upstream,
                "TrainingWorker": object,
            },
        },
    )
    recipe = _import_recipe(monkeypatch, "flash.engine.worker.train.core.child.worker")
    assert ("init_model", {"dispatch_mode": "one_to_all"}) in registered
    worker = object.__new__(recipe.FlashActorRolloutWorker)
    assert worker.init_model() == "initialized"
    assert _completed(_records(capsys)) == ["actor_model_init"]


def test_rollout_replica_times_server_launch(monkeypatch, capsys):
    class Replica:
        def __init__(self, *args, **kwargs):
            pass

        async def launch_servers(self):
            return "up"

    _modules(
        monkeypatch,
        {
            "ray": {"remote": lambda cls: cls},
            "verl.workers.rollout.vllm_rollout.utils": {"VLLM_LORA_INT_ID": 1},
            "verl.workers.rollout.vllm_rollout.vllm_async_server": {
                "vLLMHttpServer": type("Server", (), {}),
                "vLLMReplica": Replica,
            },
            "flash.engine.worker.train.core.child.rollout_contract": {
                "RolloutContractServer": type("Contract", (), {})
            },
        },
    )
    recipe = _import_recipe(monkeypatch, "flash.engine.worker.train.core.child.rollout")
    replica = recipe.FlashVLLMReplica()
    assert asyncio.run(replica.launch_servers()) == "up"
    assert _completed(_records(capsys)) == ["rollout_engine_init"]


# ---------------------------------------------------------------- cuda-graph capture ladder


@pytest.mark.parametrize(
    ("max_num_seqs", "expected"),
    [
        (16, [1, 2, 4, 8, 16]),
        (32, [1, 2, 4, 8, 16, 24, 32]),
        (36, [1, 2, 4, 8, 16, 24, 32, 36]),
        (128, [1, 2, 4, *range(8, 129, 8)]),
        (300, [1, 2, 4, *range(8, 256, 8), 256, 272, 288, 300]),
        (1024, [1, 2, 4, *range(8, 256, 8), *range(256, 513, 16)]),
    ],
)
def test_capture_ladder_stops_at_max_num_seqs(max_num_seqs, expected):
    from flash.engine.worker.verl.capabilities import rollout_cudagraph_capture_sizes

    assert rollout_cudagraph_capture_sizes(max_num_seqs) == expected


def test_capture_ladder_always_covers_a_full_decode_batch_and_halves_the_default():
    from flash.engine.worker.verl.capabilities import rollout_cudagraph_capture_sizes

    def vllm_default(max_num_seqs):
        # vllm 0.19.1 _set_cudagraph_sizes with max_num_batched_tokens=8192 (verl's default).
        ceiling = min(max_num_seqs * 2, 512)
        sizes = [i for i in (1, 2, 4) if i <= ceiling]
        sizes += list(range(8, min(ceiling + 1, 256), 8))
        sizes += list(range(256, ceiling + 1, 16))
        return sorted(set(sizes))

    for seqs in range(1, 600):
        sizes = rollout_cudagraph_capture_sizes(seqs)
        assert sizes == sorted(set(sizes))
        assert sizes[-1] == min(seqs, 512)
        assert set(sizes) <= set(vllm_default(seqs)) | {min(seqs, 512)}
        assert len(sizes) <= len(vllm_default(seqs))
    assert len(rollout_cudagraph_capture_sizes(32)) == 7  # vllm default: 11
    assert len(rollout_cudagraph_capture_sizes(128)) == 19  # vllm default: 35
    with pytest.raises(ValueError, match="must be positive"):
        rollout_cudagraph_capture_sizes(0)


def test_build_verl_overrides_pins_the_capture_ladder_to_the_rollout_batch():
    from flash.engine.worker.train.rl.launch import verl_config as rl_verl
    from tests.test_rl_train import _overrides_cfg

    o = rl_verl.build_verl_overrides(_overrides_cfg(prompts_per_step=8, group_size=4))
    assert "actor_rollout_ref.rollout.cudagraph_capture_sizes=[1,2,4,8,16,24,32]" in o
    # a bare override: rollout.yaml declares the key (as null).
    assert not any(item.startswith("+actor_rollout_ref.rollout.cudagraph") for item in o)


# ---------------------------------------------------------------- compile cache


def _compile_cache():
    from flash.engine.worker.train.core.child import compile_cache

    return compile_cache


VERSIONS = {"vllm": "0.19.1", "torch": "2.10.0", "triton": "3.6.0"}


def test_compile_cache_is_keyed_and_off_unless_a_private_root_is_mounted(tmp_path):
    cache = _compile_cache()
    env = {"FLASH_CHECKPOINT_MODEL_ID": "Qwen/Qwen3-8B"}
    assert cache.configure_compile_cache(env, gpu="H100-sm90", versions=VERSIONS) is None
    assert "VLLM_CACHE_ROOT" not in env
    env[cache.COMPILE_CACHE_ROOT_ENV] = str(tmp_path / "missing")
    assert cache.configure_compile_cache(env, gpu="H100-sm90", versions=VERSIONS) is None
    env[cache.COMPILE_CACHE_ROOT_ENV] = str(tmp_path)
    path = cache.configure_compile_cache(env, gpu="NVIDIA H100 80GB HBM3-sm90", versions=VERSIONS)
    assert env["VLLM_CACHE_ROOT"] == path
    assert path.startswith(str(tmp_path / "vllm" / "Qwen-Qwen3-8B--NVIDIA-H100-80GB-HBM3-sm90--"))
    assert (tmp_path / "vllm").is_dir()
    # triton and inductor stay on the image-baked kernel cache.
    assert "TRITON_CACHE_DIR" not in env
    assert "TORCHINDUCTOR_CACHE_DIR" not in env


def test_compile_cache_key_separates_every_incompatible_dimension():
    cache = _compile_cache()
    base = {"model": "m", "revision": "r", "gpu": "H100-sm90", "versions": VERSIONS}
    keys = {cache.compile_cache_key(**base)}
    for change in (
        {"model": "m2"},
        {"revision": "r2"},
        {"gpu": "B200-sm100"},
        {"versions": {**VERSIONS, "vllm": "0.20.0"}},
        {"versions": {**VERSIONS, "torch": "2.11.0"}},
        {"versions": {**VERSIONS, "triton": None}},
    ):
        keys.add(cache.compile_cache_key(**{**base, **change}))
    assert len(keys) == 7
    assert cache.compile_cache_key(**base) == cache.compile_cache_key(**base)


def test_compile_cache_falls_back_when_the_gpu_is_unknown_or_setup_fails(tmp_path, monkeypatch):
    cache = _compile_cache()
    env = {cache.COMPILE_CACHE_ROOT_ENV: str(tmp_path), "FLASH_CHECKPOINT_MODEL_ID": "m"}
    monkeypatch.setattr(cache, "_gpu_identity", lambda: None)
    assert cache.configure_compile_cache(env, versions=VERSIONS) is None

    def boom(*args, **kwargs):
        raise OSError("read-only volume")

    monkeypatch.setattr(cache.os, "makedirs", boom)
    assert cache.configure_compile_cache(env, gpu="H100-sm90", versions=VERSIONS) is None
    assert "VLLM_CACHE_ROOT" not in env


def test_compile_cache_root_reaches_the_verl_child_but_nothing_sets_it_on_shared_volumes():
    from flash.engine.worker.train.entry.sft_train import _CHILD_ENV_EXACT
    from flash.providers._lifecycle.net.worker import weight_cache_env

    assert "FLASH_COMPILE_CACHE_ROOT" in _CHILD_ENV_EXACT
    assert "FLASH_COMPILE_CACHE_ROOT" not in weight_cache_env()
    assert "VLLM_CACHE_ROOT" not in weight_cache_env()
