"""Offline checks only: no worker, model download or provider submission."""

import json
from pathlib import Path

import pytest

from scripts import bench_spot_worker as bench
from tests.test_benchmark_grpo import _journal, _run
from tests.test_sft_workload import FakeTokenizer

MODEL = "Qwen/Qwen3.5-9B-Base"


@pytest.mark.parametrize("algorithm", ["sft", "grpo"])
def test_smoke_uses_only_catalog_and_local_rows(algorithm, capsys, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("unexpected worker or network access")

    monkeypatch.setattr(bench, "train", unexpected)
    monkeypatch.setattr(bench.socket.socket, "connect", unexpected)
    monkeypatch.setattr("flash.engine.plan.vram.fetch_hf_model_geometry", unexpected)
    bench.main(["--model", MODEL, "--algorithm", algorithm, "--cpu-smoke"])
    result = json.loads(capsys.readouterr().out)
    assert result["cpu_smoke"] is True
    assert "results" not in result
    assert result["required_vram_gb"] > 0
    spec = bench.make_spec(MODEL, algorithm, "H100", 4)
    assert spec.model_revision == result["model_revision"] == bench.REVISIONS[MODEL]
    assert spec.gpu.provider == "spot"
    assert spec.gpu.spot is True
    assert spec.gpu.count == spec.gpu.max_count == 1
    assert spec.train.max_steps == 4
    assert spec.train.lora_rank == 8
    assert not spec.train.hf_repo
    assert not spec.train.save_at_steps
    assert not spec.train.init_from_adapter
    assert spec.train.save_every is None
    if algorithm == "grpo":
        assert spec.phase == "rl"
        assert spec.train.rollout_mode == "sync"
        assert spec.train.group_size == 4
        assert spec.train.mask_truncated_completions is False
    env = bench.SentenceEnv()
    for row in env.dataset():
        assert env.reward(env.sft_completion(row)[0]["content"], row, None) == 1
        assert env.reward("one", row, None) != env.reward("two words", row, None)


def test_sft_profile_is_accepted_by_worker(monkeypatch):
    from flash.engine.profiling import sft_workload, tokenizer
    from flash.engine.profiling.workload_profile import require_matching_sft_profile

    monkeypatch.setattr(tokenizer, "load_control_plane_tokenizer", lambda *_: FakeTokenizer())
    monkeypatch.setattr(sft_workload, "probe_is_pure_attention", lambda *a, **k: True)
    spec = bench.profile_sft(bench.make_spec(MODEL, "sft", "H100", 4), bench.SentenceEnv())
    profile = require_matching_sft_profile(
        spec.workload_profile,
        input_digest=spec.workload_profile_input_digest,
        producer_version=spec.workload_profile_producer_version,
        tokenizer_revision=spec.model_revision,
    )
    assert profile.retained_examples == 8
    assert profile.examples_per_update == 1
    assert profile.supervised_tokens_per_epoch > 0


@pytest.mark.parametrize(("count", "prompts", "group"), [(8, 2, 4), (32, 8, 4), (128, 16, 8)])
def test_real_grpo_input_resolution_with_local_tokenizer(monkeypatch, count, prompts, group):
    from flash.engine.worker.runtime.state import WorkerConfig, WorkerContext
    from flash.engine.worker.train.rl.launch import inputs
    from tests.test_rl_train import _CapabilityTokenizer

    monkeypatch.setattr(inputs, "seed_training_rngs", lambda seed: None)
    monkeypatch.setattr(inputs, "model_max_position_embeddings", lambda *_: 32768)
    monkeypatch.setattr(inputs._worker_hf, "load_tokenizer", lambda *a, **k: _CapabilityTokenizer())
    spec = bench.make_spec(MODEL, "grpo", "H100", 4, completions=count, seed=43)
    env = bench.SentenceEnv(prompts=max(8, spec.train.prompts_per_step))
    assert len({row["word"] for row in env.dataset()}) >= prompts
    assert spec.seed == 43
    context = WorkerContext(WorkerConfig(spec=spec, seed=spec.seed), active_env=env)
    resolved = inputs._resolve_grpo_inputs(context=context)
    assert resolved["steps"] == 4
    assert resolved["dp_cards"] == 1
    assert resolved["relative_judge"] is None
    assert resolved["prompts_per_step"] == prompts
    assert resolved["group_size"] == group
    assert len(resolved["prompts"]) == max(8, prompts)
    assert resolved["max_completion"] == 64


@pytest.mark.parametrize(
    ("args", "need"), [([], 30), (["--gpu", "H100", "--steps", "3"], 30), (["--gpu", "H200"], 150)]
)
def test_real_run_requires_explicit_gpu_four_steps_and_fit(monkeypatch, args, need):
    monkeypatch.setattr(bench, "train", lambda *_: pytest.fail("worker started"))
    monkeypatch.setattr(bench, "required_vram_gb", lambda *a, **k: need)
    with pytest.raises(SystemExit) as exc:
        bench.main(["--model", MODEL, "--algorithm", "grpo", *args])
    assert exc.value.code == 2


def test_isolation_refuses_network_and_stale_tmp(monkeypatch, tmp_path):
    monkeypatch.setattr(bench.socket, "if_nameindex", lambda: [(1, "lo"), (2, "eth0")])
    with pytest.raises(RuntimeError, match="loopback"):
        bench.require_isolation()
    monkeypatch.setattr(bench.socket, "if_nameindex", lambda: [(1, "lo")])
    monkeypatch.setattr(bench, "Path", lambda p: tmp_path if p == "/tmp" else Path(p))
    monkeypatch.setattr(Path, "is_mount", lambda self: True)
    (tmp_path / "DONE").touch()
    with pytest.raises(RuntimeError, match="empty /tmp"):
        bench.require_isolation()


@pytest.mark.parametrize("algorithm", ["sft", "grpo"])
def test_offline_pinned_geometry_reaches_worker_sizing(tmp_path, monkeypatch, capsys, algorithm):
    from dataclasses import replace

    import numpy as np
    from safetensors.numpy import save_file

    from flash.core.catalog import MODELS, resolve_vocab_size
    from flash.engine.plan import model_config_probe, vram
    from flash.engine.worker.train.rl.launch.verl_config import resolve_gpu_mem_util

    spec = bench.make_spec(MODEL, algorithm, "H100", 4)
    revision = spec.model_revision
    model = replace(MODELS[MODEL], params_b=1024**2 / 1e9)
    monkeypatch.setitem(MODELS, MODEL, model)
    monkeypatch.setattr(model_config_probe, "_CONFIG_PROBE_MEMO", {})
    monkeypatch.setattr(
        vram, "fetch_hf_model_geometry", lambda *_a, **_kw: pytest.fail("Hub access")
    )
    snapshot = tmp_path / revision
    snapshot.mkdir()
    config = {
        "vocab_size": model.vocab_size,
        "hidden_size": model.hidden_size,
        "num_hidden_layers": model.num_layers,
        "num_attention_heads": model.num_attention_heads,
    }
    (snapshot / "config.json").write_text(json.dumps({"text_config": config}))
    (snapshot / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "model.safetensors"}})
    )
    save_file({"w": np.zeros((1024, 1024), dtype=np.float16)}, snapshot / "model.safetensors")

    def local(repo_id, *, revision, local_files_only):
        assert repo_id == MODEL
        assert revision == spec.model_revision
        assert local_files_only
        return str(snapshot)

    monkeypatch.setattr("huggingface_hub.snapshot_download", local)
    assert 0 < bench.offline_admission(spec) <= 80
    assert resolve_vocab_size(MODEL, revision) == model.vocab_size
    assert vram.resolve_params_b(MODEL, revision) == model.params_b
    if algorithm == "grpo":
        inp = {
            "model_id": MODEL,
            "model_revision": revision,
            "engine_len": 256,
            "group_size": 4,
            "lora_rank": 8,
        }
        util = resolve_gpu_mem_util(
            inp, gpu_type="H100", n_gpus=1, fp8_kv=True, sleep_unsupported=False
        )
        assert util > 0
        assert "rollout engine budget" in capsys.readouterr().out
    (snapshot / "config.json").write_text(json.dumps({**config, "vocab_size": 1}))
    with pytest.raises(ValueError, match="incompatible pinned model geometry"):
        bench.offline_admission(spec)
    (snapshot / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "missing.safetensors"}})
    )
    with pytest.raises(ValueError, match="unexpected snapshot shards"):
        bench.offline_admission(spec)


def test_collect_requires_fresh_run_and_full_grpo_journal(tmp_path):
    spec = bench.make_spec(MODEL, "grpo", "H100", 4)
    output = tmp_path / "worker"
    metrics, rows = _run(output)
    metrics.update(step=4, model_id=MODEL, seed=spec.seed)
    metrics["notes"].update(
        steps=4, job_spec={**spec.to_dict(), "model_revision": spec.model_revision}
    )
    metrics.pop("allocated_gpu")
    metrics.pop("allocated_gpu_count")
    (output / "metrics.json").write_text(json.dumps(metrics))
    with pytest.raises(RuntimeError, match="fresh run"):
        bench.collect(spec, output)
    (output / "DONE").touch()
    runtime = output / f"rl_train_seed{spec.seed}" / "runtime"
    runtime.mkdir(parents=True)
    _journal(runtime, [*rows, {**rows[-1], "step": 4}])
    result = bench.collect(spec, output)
    assert result["workload"]["gpu_count"] == 1
    assert result["workload"]["steps"] == 4
    assert result["skipped_updates"] == 0
