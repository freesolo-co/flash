"""`[gpu] wait_for_low_price` opts a cheap Spot run back into the market price wait."""

import json

import pytest

from flash.core.spec import GpuSpec, JobSpec
from flash.schema import ConfigError, spec_from_dict

RAW = {
    "model": "Qwen/Qwen3.5-9B-Base",
    "algorithm": "grpo",
    "project": "11111111-1111-4111-8111-111111111111",
    "environment": {"id": "freesolo/math-agent/gsm8k"},
    "train": {"epochs": 1, "max_examples": 10, "group_size": 8, "max_context_tokens": 24576},
    "gpu": {"spot": True},
}


def _raw(gpu):
    raw = json.loads(json.dumps(RAW))
    raw["gpu"] = gpu
    return raw


def test_unset_keeps_serialized_specs_unchanged():
    spec = spec_from_dict(_raw({"spot": True}))
    assert spec.gpu.wait_for_low_price is False
    assert "wait_for_low_price" not in spec.to_internal_dict()["gpu"]
    assert "wait_for_low_price" not in spec.to_dict()["gpu"]


def test_opt_in_round_trips():
    spec = spec_from_dict(_raw({"provider": "spot", "wait_for_low_price": True}))
    assert spec.gpu.wait_for_low_price is True
    assert spec.to_dict()["gpu"]["wait_for_low_price"] is True
    assert JobSpec.from_dict(spec.to_internal_dict()).gpu.wait_for_low_price is True
    assert spec_from_dict(spec.to_dict()).gpu.wait_for_low_price is True


def test_explicit_false_is_the_default():
    spec = spec_from_dict(_raw({"spot": True, "wait_for_low_price": False}))
    assert "wait_for_low_price" not in spec.to_dict()["gpu"]


@pytest.mark.parametrize("value", [1, "true", None])
def test_non_boolean_is_rejected(value):
    with pytest.raises(ConfigError, match="wait_for_low_price must be a boolean"):
        spec_from_dict(_raw({"spot": True, "wait_for_low_price": value}))
    with pytest.raises(TypeError, match="wait_for_low_price"):
        GpuSpec(spot=True, wait_for_low_price=value)


def test_it_requires_spot():
    with pytest.raises(ConfigError, match="applies only to Spot"):
        spec_from_dict(_raw({"wait_for_low_price": True}))
    with pytest.raises(ValueError, match="applies only to Spot"):
        GpuSpec(wait_for_low_price=True)
