"""Custom training is single-card: no layer sharding across GPUs, at parse, allocation or load."""

import sys
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from flash.custom import model_parallel
from flash.custom.billing import estimate
from flash.custom.placement import per_device_vram_gb
from flash.providers.core import allocator
from flash.providers.core.base import Candidate, UnsupportedGpuError, provisional_gpu
from flash.schema import ConfigError, spec_from_dict

MODEL = "Qwen/Qwen3.6-35B-A3B"
# Fits one card (~136 GB, an H200). TOO_BIG (~187 GB) used to fit only by sharding across two H200s.
TRAIN = {"lora_rank": 16, "max_context_tokens": 8192}
TOO_BIG = {"lora_rank": 64, "max_context_tokens": 8192}


def spec(gpu, train=None):
    return spec_from_dict(
        {
            "model": MODEL,
            "algorithm": "custom",
            "environment": {"id": "acme/support/answers"},
            "custom": {"file": "a.py"},
            "train": train or TRAIN,
            "gpu": gpu,
        }
    )


def test_custom_runs_auto_size_to_one_card_and_reject_two():
    parsed = spec({})
    assert parsed.gpu_count_auto is True
    assert provisional_gpu(MODEL, "custom", train=TRAIN) == "H200"
    with pytest.raises(ConfigError, match="count is no longer supported"):
        spec({"count": 2})
    # max_count is a ceiling, so a custom run's is clipped to its one card.
    assert spec({"max_count": 2}).gpu.max_count == 1
    # A run that only fit by layer-sharding across two cards is now rejected up front.
    with pytest.raises(ConfigError, match="cannot fit"):
        spec({}, train=TOO_BIG)


def test_per_device_vram_is_the_whole_need_on_one_card():
    from flash.providers.core.allocator import required_vram_gb

    assert per_device_vram_gb(MODEL, TRAIN, 1) == required_vram_gb(MODEL, "custom", train=TRAIN)
    with pytest.raises(ValueError, match="exactly one GPU"):
        per_device_vram_gb(MODEL, TRAIN, 2)


def test_allocator_never_rents_two_cards_for_custom(monkeypatch):
    candidates = [
        Candidate("modal", "H200", 4.0, 141, gpu_count=2),
        Candidate("modal", "B200", 6.0, 180),
    ]
    monkeypatch.setattr(allocator, "available_providers", lambda: ("modal",))
    monkeypatch.setattr(
        allocator,
        "get_provider",
        lambda _: SimpleNamespace(live_candidates=lambda *args: list(candidates)),
    )
    run = spec({})
    chosen = allocator.allocate(MODEL, "custom", train=run.train)
    assert (chosen.gpu, chosen.gpu_count) == ("B200", 1)
    assert estimate(run, allocation=chosen).gpu_count == 1
    with pytest.raises(ValueError, match="exactly one GPU"):
        allocator.allocate(MODEL, "custom", train=run.train, max_gpu_count=2)
    candidates[:] = [Candidate("modal", "H200", 4.0, 141, gpu_count=2)]
    with pytest.raises(UnsupportedGpuError):
        allocator.allocate(MODEL, "custom", train=run.train)


def test_loader_places_on_one_device_and_rejects_two(monkeypatch):
    cuda = SimpleNamespace(
        device_count=lambda: 4,
        get_device_properties=lambda _: SimpleNamespace(total_memory=180 * 10**9),
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    assert model_parallel.load_placement(MODEL, 16, 8192, 1) == {}
    with pytest.raises(ValueError, match="exactly one GPU"):
        model_parallel.load_placement(MODEL, 16, 8192, 2)


def test_worker_passes_allocated_gpu_count_to_loader(monkeypatch):
    from flash.custom import worker

    # the runner writes the allocated card count into the worker spec.
    allocated = spec({})
    allocated = replace(allocated, gpu=replace(allocated.gpu, count=1))
    context = SimpleNamespace(config=SimpleNamespace(spec=allocated))
    load = Mock(side_effect=RuntimeError("stop before GPU loading"))
    monkeypatch.setattr(worker, "RunCheckpoints", Mock())
    monkeypatch.setattr(worker, "heartbeat", Mock())
    monkeypatch.setattr(worker, "liveness_heartbeat", lambda *a, **k: nullcontext())
    monkeypatch.setattr(worker, "load_backend", load)
    with pytest.raises(RuntimeError, match="stop before GPU loading"):
        worker.run(context=context)
    assert load.call_args.kwargs["gpu_count"] == 1


@pytest.mark.parametrize("devices", [("cuda:0", "cpu"), ("cuda:0",)])
def test_loader_rejects_offload_and_unused_allocated_gpu(devices):
    class Device:
        def __init__(self, name):
            self.type = name.split(":")[0]

    model = SimpleNamespace(parameters=lambda: [SimpleNamespace(device=Device(d)) for d in devices])
    with pytest.raises(ValueError, match=r"GPU-resident|every allocated GPU"):
        model_parallel.validate_placement(model, 2)


@pytest.mark.parametrize(
    ("states", "count", "expected"),
    [
        (["a", "b"], 2, [("a", 0), ("b", 1)]),
        (["a", "b"], 1, [("a", 0)]),
        (["a"], 2, [("a", 0), ("a", 1)]),
    ],
)
def test_resume_rng_handles_changed_gpu_shape(monkeypatch, states, count, expected):
    calls = []
    cuda = SimpleNamespace(
        device_count=lambda: count,
        set_rng_state=lambda state, device: calls.append((state, device)),
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    model_parallel.restore_cuda_rng(states)
    assert calls == expected
