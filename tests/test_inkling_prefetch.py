"""Pinned Inkling Hub layout and sizing, without downloading any weights."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import huggingface_hub as hub
from huggingface_hub.utils import filter_repo_objects

from flash.core.catalog import INKLING_ID, INKLING_REVISION, resolve_model
from flash.cost.spec import estimate_for_spec
from flash.engine.plan.model_config_probe import certified_attention_heads
from flash.engine.profiling.workload_profile import SftWorkloadProfile
from flash.engine.worker.io import artifacts, heartbeat
from flash.engine.worker.train.entry.sft_train import _cached_model_path
from flash.schema import spec_from_dict
from tests._helpers.profile import attach_sft_profile


def test_pinned_inkling_geometry_and_spot_quote(tmp_path, monkeypatch):
    # The Hub reports stored tensor elements, not the rounded catalog count. The
    # physical layer count is 24 even though the text loop executes 48 layers.
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "model_type": "inkling2_loop",
                "text_config": {
                    "hidden_size": 2304,
                    "num_hidden_layers": 24,
                    "vocab_size": 201024,
                    "num_attention_heads": 24,
                    "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3},
                },
                "vision_config": {"hidden_size": 1024, "num_hidden_layers": 23},
                "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"},
            }
        )
    )
    metadata = SimpleNamespace(safetensors=SimpleNamespace(total=26_388_646_440))
    info = Mock(return_value=metadata)
    download = Mock(return_value=str(config))
    monkeypatch.setattr(hub.HfApi, "model_info", info)
    monkeypatch.setattr(hub, "hf_hub_download", download)
    model = resolve_model(INKLING_ID, "sft", INKLING_REVISION)
    assert (model.params_b, model.vocab_size) == (26.38864644, 201024)
    assert certified_attention_heads(INKLING_ID, INKLING_REVISION) == 24

    spec = spec_from_dict(
        {
            "model": INKLING_ID,
            "algorithm": "sft",
            "environment": {"id": "org/project/env"},
            "gpu": {"provider": "spot"},
            "train": {"batch_size": 1, "max_context_tokens": 2048, "lora_rank": 64},
        }
    )
    spec = attach_sft_profile(
        replace(spec, model_revision=INKLING_REVISION, model_revision_auto=True)
    )
    profile = replace(
        SftWorkloadProfile.from_dict(spec.workload_profile),
        packing_mode="exact-unpacked",
        architecture_mode="inkling-loop",
    )
    quote = estimate_for_spec(replace(spec, workload_profile=profile.to_dict()))
    assert quote.total_usd > 0
    assert quote.gpu_count == 1
    assert quote.required_vram_gb == 80
    info.assert_called_once_with(INKLING_ID, revision=INKLING_REVISION, expand=["safetensors"])
    assert download.call_args.kwargs["filename"] == "config.json"
    assert download.call_args.kwargs["revision"] == INKLING_REVISION


def test_pinned_inkling_prefetch_requires_indexed_shard(tmp_path, monkeypatch, worker_context):
    # A separate MTP file is present even when a partial cache lacks the base shard.
    shard = "model-00001-of-00001.safetensors"
    index = "model.safetensors.index.json"
    files = {index, shard, "config.json", "hf_quant_config.json", "tokenizer.json"}
    cache = tmp_path / "shared" / "hf-cache" / "hub"
    root = cache / "models--thinkingmachines--Inkling-2-Mini" / "snapshots" / INKLING_REVISION
    root.mkdir(parents=True)
    (root / index).write_text(json.dumps({"weight_map": {"tensor": shard}}))
    (root / "mtp.safetensors").touch()
    monkeypatch.setenv("FLASH_WEIGHT_CACHE_DIR", str(cache))
    monkeypatch.delenv("FLASH_WEIGHT_CACHE_COMMIT", raising=False)
    monkeypatch.setattr(hub.constants, "HF_HUB_CACHE", str(tmp_path / "local"))
    monkeypatch.setattr(heartbeat, "heartbeat", Mock())
    monkeypatch.setattr("flash.engine.worker.perf.gpu_diagnostics", dict)
    offline_lookup = hub.snapshot_download
    attempts = []

    def snapshot(*, repo_id, revision, cache_dir, local_files_only=False, **kwargs):
        assert (repo_id, revision, cache_dir) == (INKLING_ID, INKLING_REVISION, str(cache))
        if local_files_only:
            return offline_lookup(
                repo_id, revision=revision, cache_dir=cache_dir, local_files_only=True
            )
        selected = filter_repo_objects(
            files,
            allow_patterns=kwargs.get("allow_patterns"),
            ignore_patterns=kwargs.get("ignore_patterns"),
        )
        assert set(selected) == files
        attempts.append(kwargs.get("force_download", False))
        if attempts[-1]:
            for name in files - {index}:
                (root / name).touch()
        return str(root)

    monkeypatch.setattr(hub, "snapshot_download", snapshot)
    artifacts.prefetch_model(INKLING_ID, INKLING_REVISION, context=worker_context)
    assert attempts == [False, True]
    assert Path(_cached_model_path(INKLING_ID, INKLING_REVISION)) == root
