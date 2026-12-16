"""Which vLLM weight loader a hosted engine boots with, and the fallback when it fails.

vLLM 0.23 ships several safetensors loaders behind ``load_format``. The catalog may pick one per
model (``engine.load_format``) and each serving platform may pick a default for models that do
not (``PLATFORM_LOAD_FORMATS``). Neither choice can stop an engine from booting:
``start_engine`` retries once with vLLM's default loader when the configured one fails, because a
faster load is never worth a container that does not come up.

Measured 2026-12-16 on Modal 1x H100, vLLM 0.23.0, Qwen3.5-9B-Base FP8 (one 11.9 GB safetensors
shard on a hosting-cache-style Volume, mounted as 9P), two fresh containers per loader with two
engine boots each. vLLM's "Model loading took" seconds, first boot / second boot in a container:

    auto (mmap safetensors)        6.8, 8.9 / 4.1, 4.8
    fastsafetensors (nogds)        5.9, 5.9 / 3.3, 5.1
    safetensors prefetch           7.3, 8.0 / 5.4, 9.1
    runai_streamer, concurrency 16 14.2, 11.5 / 11.0, 7.6

On a freshly written Volume (never read by a GPU container) model loading took 10.2 s with auto
and 4.8 s with fastsafetensors (one boot each). fastsafetensors yields all 1008 tensors
bit-identical to safetensors, and greedy output on warm compile caches was identical for auto,
fastsafetensors and prefetch. Loading is 5-10 s of an 80-130 s warm-cache boot (torch.compile
cache load, graph capture and warmup dominate), so the total boot gain is within run-to-run noise. Modal containers have no GPUDirect Storage
(/dev/nvidia-fs0 is absent), so fastsafetensors uses its nogds copier there.
"""

from __future__ import annotations

from typing import Any

# vLLM's own default: mmap the safetensors file and copy tensor by tensor.
DEFAULT_LOAD_FORMAT = "auto"
# Loaders this module knows how to forward. fastsafetensors is an unconditional vllm 0.23.0
# dependency, so it is always present in the serving image; runai_streamer needs the optional
# runai-model-streamer package, which the serving image does not install.
KNOWN_LOAD_FORMATS = frozenset({"auto", "safetensors", "fastsafetensors", "runai_streamer"})
# Engine args that only mean something for the configured loader. The fallback drops them along
# with load_format: vLLM's default loader rejects extra-config keys it does not recognise.
_LOADER_ARGS = ("load_format", "model_loader_extra_config", "safetensors_load_strategy")

# platform -> load_format for models whose catalog entry does not choose one; a platform missing
# here keeps vLLM's default.
#   modal: fastsafetensors had the lowest first-boot load in every fresh container measured (see
#     the module docstring), needs no extra package and kept greedy output identical.
#     runai_streamer was the slowest loader from the Volume and is not installed in the image.
#   lambda: no measurement on Lambda's local NVMe yet, so it keeps vLLM's default loader. Switch it
#     here only after a real-GPU boot on a Lambda VM.
PLATFORM_LOAD_FORMATS: dict[str, str] = {"modal": "fastsafetensors"}


def with_platform_load_format(overrides: dict[str, Any], platform: str) -> dict[str, Any]:
    """Return ``overrides`` with the platform's default loader unless the model already picks one."""
    resolved = dict(overrides)
    platform_format = PLATFORM_LOAD_FORMATS.get(platform)
    if platform_format is not None and "load_format" not in resolved:
        resolved["load_format"] = platform_format
    return resolved


def loader_args(
    base_model: str, overrides: dict[str, Any], engine_arg_names: set[str]
) -> dict[str, Any]:
    """The loader engine args to forward, skipping any this vLLM build does not expose."""
    args: dict[str, Any] = {}
    for name in _LOADER_ARGS:
        value = overrides.get(name)
        if value is None:
            continue
        if name not in engine_arg_names:
            print(
                f"serving: vLLM build has no {name} arg; {base_model} loads weights with "
                "vLLM's default loader",
                flush=True,
            )
            continue
        args[name] = value
    load_format = args.get("load_format")
    if load_format is not None and load_format not in KNOWN_LOAD_FORMATS:
        print(
            f"serving: {base_model} load_format={load_format!r} is not one Flash has measured; "
            "start_engine falls back to the default loader if vLLM rejects it",
            flush=True,
        )
    return args


def uses_fast_loader(kwargs: dict[str, Any]) -> bool:
    """Whether ``kwargs`` ask for anything other than vLLM's default weight loading."""
    if kwargs.get("load_format") not in (None, DEFAULT_LOAD_FORMAT):
        return True
    return any(kwargs.get(name) is not None for name in _LOADER_ARGS[1:])


def default_loader_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    """``kwargs`` with every loader-specific arg removed, i.e. vLLM's default loading."""
    return {name: value for name, value in kwargs.items() if name not in _LOADER_ARGS}


def start_engine(
    engine_args_cls: Any, engine_cls: Any, kwargs: dict[str, Any], **engine_kwargs: Any
) -> tuple[Any, dict[str, Any]]:
    """Build the vLLM engine; if a configured fast loader fails, boot once more with the default.

    Returns ``(engine, effective_kwargs)`` so callers record what the engine actually runs with.
    A failure with the default loader propagates unchanged: there is nothing safer to fall back to.
    The failed attempt's EngineCore process has exited by the time vLLM raises, so its GPU memory
    is released before the retry profiles the card.
    """
    try:
        return engine_cls.from_engine_args(engine_args_cls(**kwargs), **engine_kwargs), kwargs
    except Exception as exc:
        if not uses_fast_loader(kwargs):
            raise
        loader = {name: kwargs[name] for name in _LOADER_ARGS if name in kwargs}
        print(
            f"serving: weight loader {loader} failed ({type(exc).__name__}: {exc}); "
            "retrying engine start with vLLM's default safetensors loader",
            flush=True,
        )
    fallback = default_loader_kwargs(kwargs)
    return engine_cls.from_engine_args(engine_args_cls(**fallback), **engine_kwargs), fallback
