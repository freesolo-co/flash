"""Gated DeltaNet prefill backend selection for vLLM engines.

vLLM resolves its GDN prefill kernel from ``additional_config["gdn_prefill_backend"]`` (default
``auto``). On Hopper (SM90) ``auto`` picks FlashInfer's CUTLASS kernel
(``FlatKernelTmaWarpSpecializedDeltaRule``), which deadlocked in production on 2026-12-01: one
thread block of the prefill grid never finished, so the engine step counter froze with the GPU at
100% utilization and idle power until a watchdog power-cycle or ``EngineDeadError``. Every Flash
engine therefore defaults to the Triton/FLA kernel.

The key is read only by GDN layers (Qwen3.5 / Qwen3.6 / Qwen3-Next linear attention), so it is
inert for models without them.
"""

from collections.abc import Mapping
from typing import Any

GDN_PREFILL_BACKEND_KEY = "gdn_prefill_backend"
GDN_PREFILL_BACKENDS = frozenset({"triton", "flashinfer", "auto", "cutedsl"})
DEFAULT_GDN_PREFILL_BACKEND = "triton"


def validate_gdn_prefill_backend(value: Any) -> str:
    """The normalized backend name, or ``ValueError`` for anything vLLM would not honor."""
    if not isinstance(value, str) or value.strip().lower() not in GDN_PREFILL_BACKENDS:
        allowed = ", ".join(sorted(GDN_PREFILL_BACKENDS))
        raise ValueError(f"gdn_prefill_backend must be one of {allowed}; got {value!r}")
    return value.strip().lower()


def requested_gdn_prefill_backend(kwargs: Mapping[str, Any], backend: Any = None) -> str:
    """Explicit ``backend``, else one already in ``kwargs``, else the Triton default."""
    if backend is None:
        backend = kwargs.get(GDN_PREFILL_BACKEND_KEY)
    if backend is None:
        additional = kwargs.get("additional_config")
        if isinstance(additional, Mapping):
            backend = additional.get(GDN_PREFILL_BACKEND_KEY)
    return validate_gdn_prefill_backend(DEFAULT_GDN_PREFILL_BACKEND if backend is None else backend)


def with_gdn_prefill_backend(
    kwargs: Mapping[str, Any], engine_arg_names: set[str], backend: Any = None
) -> dict[str, Any]:
    """``kwargs`` with the GDN prefill backend applied the way this vLLM build accepts it.

    Builds exposing the dedicated ``gdn_prefill_backend`` engine arg (vLLM >= 0.19) get it there;
    vLLM copies it into ``additional_config`` itself. Older builds with only ``additional_config``
    get the key merged into it, preserving its other entries. A build with neither is passed
    nothing. ``auto`` leaves vLLM's own default in place.
    """
    resolved = requested_gdn_prefill_backend(kwargs, backend)
    out = dict(kwargs)
    out.pop(GDN_PREFILL_BACKEND_KEY, None)
    additional = out.get("additional_config")
    additional = dict(additional) if isinstance(additional, Mapping) else None
    if additional is not None:
        additional.pop(GDN_PREFILL_BACKEND_KEY, None)
        out["additional_config"] = additional
    if resolved == "auto":
        return out
    if GDN_PREFILL_BACKEND_KEY in engine_arg_names:
        out[GDN_PREFILL_BACKEND_KEY] = resolved
    elif "additional_config" in engine_arg_names:
        out["additional_config"] = {**(additional or {}), GDN_PREFILL_BACKEND_KEY: resolved}
    return out


def gdn_prefill_supported(engine_arg_names: set[str]) -> bool:
    """Whether this vLLM build accepts a GDN prefill backend in any form."""
    return bool({GDN_PREFILL_BACKEND_KEY, "additional_config"} & engine_arg_names)
