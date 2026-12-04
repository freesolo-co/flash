"""Catalog facts and provider-aware pricing accessors for the cost model."""

from __future__ import annotations

from flash.core.catalog import MODELS, ModelInfo
from flash.providers.core.base import GPU_INFO

GPU_COMPUTE_TFLOPS: dict[str, float] = {
    "L4": 121.0,
    "L40S": 362.0,
    "A10": 125.0,
    "A100 SXM": 264.0,
    "A100 SXM 40GB": 264.0,
    "H100": 500.0,
    # H200: same SM/tensor-core configuration as H100 with more HBM and a higher power envelope.
    # Scaled from the H100 measurement rather than the SXM spec. Not directly measured.
    "H200": 550.0,
    "RTX Pro 6000": 250.0,
    # B200: 2.25 PFLOPS bf16 dense (NVIDIA spec); prevents ~10x cost over-estimate vs _DEFAULT_TFLOPS.
    "B200": 2250.0,
}
_DEFAULT_TFLOPS = 100.0

_NVLINK_CLASSES: frozenset[str] = frozenset(
    {
        "A100 SXM",
        # same sxm4 board and nvlink fabric as the 80gb part, less hbm only.
        "A100 SXM 40GB",
        "H100",
        # sxm parts with nvlink/nvswitch by form factor. INFERRED, not measured -- no multi-card
        # benchmark has been run on either class.
        "H200",
        "B200",
    }
)


_PCIE_AMBIGUOUS_PROVIDERS: frozenset[str] = frozenset()


def gpu_tflops(name: str) -> float:
    """Peak bf16 tensor TFLOPS for a managed GPU class."""
    return GPU_COMPUTE_TFLOPS.get(name, _DEFAULT_TFLOPS)


def has_nvlink(name: str, provider: str = "") -> bool:
    """Whether cards of class ``name`` are interconnected by nvlink rather than pcie."""
    if name not in _NVLINK_CLASSES:
        return False
    return provider.strip().lower() not in _PCIE_AMBIGUOUS_PROVIDERS


# cap B200 training throughput at H200 until workload-specific B200 measurements exist; current
# portable kernels do not realize its peak. serving and VRAM keep the true `gpu_tflops`.
_TRAIN_TFLOPS_CAP: dict[str, float] = {
    # h200-class realized training throughput, not the 2250 dense-bf16 peak. tracks the H200 entry,
    # which is itself now anchored to a measured H100 PCIe rate rather than a vendor spec.
    "B200": 550.0,
    # measured realized training throughput from live metered calibration runs: A100 SXM ran
    # ~0.68x its spec-peak estimate for BOTH sft (0.69) and grpo (0.67) on the same workloads
    # (docs/billing-calibration.md). L40S is not capped here: it measured slow for sft but fast for
    # grpo, so its sft cap lives in _SFT_TRAIN_TFLOPS_CAP.
    "A100 SXM": 162.0,
    "A100 SXM 40GB": 162.0,
}


def effective_train_tflops(name: str) -> float:
    """Realized bf16 TRAINING throughput for the analytical cost model.

    Equal to ``gpu_tflops`` (peak) except where a class's training kernels fall short of peak: b200
    training falls back to portable kernels, so it is capped at h200-class throughput rather than
    its raw 2.25 pflops peak."""
    peak = gpu_tflops(name)
    cap = _TRAIN_TFLOPS_CAP.get(name)
    return min(peak, cap) if cap is not None else peak


# realized SFT throughput where it falls well short of the class's general training figure. L40S:
# measured 2026-12-03 on identical Qwen3.5 LoRA SFT jobs (docs/perf-ab-20261203): 9B 11.72 s/step vs
# 4.13-4.34 s on H100 (2.77x), 4B 7.85 s vs 2.39-2.79 s (3.0x), i.e. ~170 effective vs H100's 500.
# grpo keeps the general figure (it measured fast there; see GRPO_CARD_STEP_SCALE).
_SFT_TRAIN_TFLOPS_CAP: dict[str, float] = {
    "L40S": 170.0,
}


def effective_sft_tflops(name: str) -> float:
    """Realized bf16 SFT throughput: ``effective_train_tflops`` with SFT-specific measured caps."""
    general = effective_train_tflops(name)
    cap = _SFT_TRAIN_TFLOPS_CAP.get(name)
    return min(general, cap) if cap is not None else general


def gpu_vram_gb(name: str) -> int:
    info = GPU_INFO.get(name)
    if info is None:
        raise KeyError(f"unknown GPU class {name!r}")
    return info.vram_gb


def _catalog_model_info(model_id: str) -> ModelInfo:
    info = MODELS.get(model_id)
    if info is None:
        raise ValueError(
            f"unknown model {model_id!r}; cost estimation supports catalog models only "
            f"({', '.join(MODELS)})"
        )
    return info


# One quote asks "how big is this model" several times over (setup download, required-save
# serialization, the MoE check). For an unpinned catalog model those are dict reads; for a PINNED
# one each is an `HfApi.model_info` round trip, so an ordinary quote repeats the same lookup and
# becomes hostage to hub latency -- and a transient failure on a later call can reject a run the
# earlier calls already validated.
#
# Memoized per process on the normalized (id, revision) pair: a revision names immutable weights, so
# a SUCCESSFUL answer cannot change under us. A MISS is deliberately not cached -- a failed lookup is
# a hub blip, a rate limit, or an HF_TOKEN not yet granted access, not a fact about the model, and
# caching it would make the first failure permanent for the life of a long-lived plane.
#
# Not `functools.cache` on total_params_b: it keys on the literal argument tuple, so a caller that
# omits `revision` and one that passes "" become two entries. Not on `_validated_revision_geometry`
# either, which tests monkeypatch -- caching there would leak a stubbed size across tests.
_PINNED_SIZE_MEMO: dict[tuple[str, str], float] = {}


def total_params_b(model_id: str, revision: str = "") -> float:
    """Total parameter count (billions) for a catalog model.

    a pinned revision sizes that commit (validated against the catalog, fail-closed) so setup/save
    cost tracks the weights the worker actually loads, not the default-revision count.
    """
    info = _catalog_model_info(model_id)
    if not revision:
        return info.params_b
    key = (model_id, revision)
    if key not in _PINNED_SIZE_MEMO:
        from flash.engine.plan.vram import _validated_revision_geometry

        params_b, _vocab = _validated_revision_geometry(model_id, revision, info)
        _PINNED_SIZE_MEMO[key] = params_b
    return _PINNED_SIZE_MEMO[key]


def active_params_b(model_id: str, revision: str = "") -> float:
    """Active params per token (billions); falls back to total for dense models. Use for FLOPs, not VRAM.

    ``revision`` is accepted and IGNORED: an active-parameter count is architecture metadata, which
    a pinned commit of the same catalog entry does not change. it stays in the signature because
    callers sizing a pinned run pass it positionally alongside ``total_params_b``, where it does
    matter. uncataloged models are rejected, so an unknown id raises rather than pricing as dense.
    """
    _ = revision
    info = _catalog_model_info(model_id)
    return info.active_params_b or info.params_b


def model_quant(model_id: str) -> str:
    """Quantization of the catalog entry; defaults to 'bf16'."""
    info = MODELS.get(model_id)
    return (info.quant or "bf16") if info is not None else "bf16"


def download_weight_gb(model_id: str, revision: str = "") -> float:
    """Full bf16 checkpoint size in GB (2 bytes/param)."""
    return total_params_b(model_id, revision) * 2.0
