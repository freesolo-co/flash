"""Offline admission and capability boundaries for Inkling text SFT."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from flash.content.multimodal import validate_multimodal_training
from flash.core.catalog import (
    INKLING_ID,
    INKLING_REVISION,
    SERVING_MODEL_REPOS,
    get_model,
    public_model_rows,
    serving_context_cap,
    serving_lora_rank_cap,
    supports_image_training,
)
from flash.core.spec import JobSpec
from flash.runner.lifecycle.preparation import _resolve_model_revision
from flash.schema import ConfigError, spec_from_dict
from flash.serve.deployment.profiles import ProfileError, get_profile
from flash.serve.request.tool_calls import qualified_tool_parser
from flash.serving.src.engine.model_config import is_supported_base_model, supports_lora


def _config(**overrides):
    return {
        "model": INKLING_ID,
        "algorithm": "sft",
        "environment": {"id": "org/project/env"},
        **overrides,
    }


def test_catalog_advertises_only_text_sft():
    assert INKLING_ID == "thinkingmachines/Inkling-2-Mini"
    info = get_model(INKLING_ID)
    row = next(row for row in public_model_rows() if row["id"] == INKLING_ID)
    assert row["algos"] == info.algos == ("sft",)
    assert "managed_revision" not in row
    assert "serving" not in row
    assert not supports_image_training(INKLING_ID)
    with pytest.raises(ValueError, match="does not support image-bearing training"):
        validate_multimodal_training(INKLING_ID)


@pytest.mark.parametrize("algorithm", ["grpo", "custom"])
def test_unsupported_algorithms_rejected_by_schema_and_worker(algorithm):
    raw = _config(algorithm=algorithm)
    if algorithm == "custom":
        raw["custom"] = {"file": "algorithm.py"}
    error = f"supports sft, not {algorithm}"
    with pytest.raises(ConfigError, match=error):
        spec_from_dict(raw)
    with pytest.raises(ValueError, match=error):
        JobSpec.from_dict(raw)


def test_training_only_model_has_no_serving_or_tool_parser():
    assert get_model(INKLING_ID).serving is None
    assert serving_context_cap(INKLING_ID) is None
    assert serving_lora_rank_cap(INKLING_ID) is None
    assert INKLING_ID not in SERVING_MODEL_REPOS
    assert not is_supported_base_model(INKLING_ID)
    assert not supports_lora(INKLING_ID)
    assert qualified_tool_parser(INKLING_ID) is None
    with pytest.raises(ProfileError, match="no customer-owned serving profile"):
        get_profile(INKLING_ID)


def test_runner_verifies_and_persists_only_the_managed_revision(monkeypatch):
    assert get_model(INKLING_ID).managed_revision == INKLING_REVISION
    assert INKLING_REVISION == "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c"
    with pytest.raises(ConfigError, match="model_revision"):
        spec_from_dict(_config(model_revision=INKLING_REVISION))

    model_info = Mock(return_value=SimpleNamespace(sha=INKLING_REVISION))
    monkeypatch.setattr("huggingface_hub.HfApi.model_info", model_info)
    spec = spec_from_dict(_config())
    pinned = _resolve_model_revision(spec, required=True)
    model_info.assert_called_once_with(INKLING_ID, revision=INKLING_REVISION)
    assert pinned.model_revision == INKLING_REVISION
    assert pinned.model_revision_auto
    assert not pinned.model_revision_force_pin
    assert pinned.to_dict() == spec.to_dict()
    worker = pinned.to_internal_dict()
    assert JobSpec.from_dict(worker).model_revision == INKLING_REVISION
    with pytest.raises(ValueError, match="managed revision"):
        JobSpec.from_dict({**worker, "model_revision": "a" * 40})

    model_info.return_value = SimpleNamespace(sha="a" * 40)
    with pytest.raises(ValueError, match="could not resolve model_revision"):
        _resolve_model_revision(spec, required=True)


@pytest.mark.parametrize("gpu", [{}, {"max_count": 1}, {"max_count": 8}])
def test_sft_at_training_limits_is_always_single_gpu(gpu):
    train = {"batch_size": 1, "max_context_tokens": 2048, "lora_rank": 64}
    spec = spec_from_dict(_config(gpu=gpu, train=train))
    assert spec.gpu.count == spec.gpu.max_count == spec.gpu_count_ceiling == 1
    assert spec.train.batch_size == 1
    assert spec.train.max_context_tokens == 2048
    assert spec.train.lora_rank == 64
    assert spec_from_dict(spec.to_dict()).gpu_count_ceiling == 1


def test_worker_rejects_a_multi_gpu_allocation():
    with pytest.raises(ValueError, match="one GPU"):
        JobSpec.from_dict(_config(gpu={"count": 2}))


@pytest.mark.parametrize(
    ("key", "value", "error"),
    [
        ("batch_size", 2, "batch_size.*1"),
        ("max_context_tokens", 2049, "max_context_tokens.*2048"),
        ("lora_rank", 65, "(?i)lora.*64"),
    ],
)
def test_training_limits_enforced_by_schema_and_worker(key, value, error):
    raw = _config(train={key: value})
    with pytest.raises(ConfigError, match=error):
        spec_from_dict(raw)
    with pytest.raises(ValueError, match=error):
        JobSpec.from_dict(raw)


def test_noninteger_context_is_a_config_error():
    with pytest.raises(ConfigError, match="max_context_tokens must be an integer"):
        spec_from_dict(_config(train={"max_context_tokens": "2048"}))
