"""Custom-only fields and constraints; common sections use the normal JobSpec parser."""

from flash.core.checkpoint_policy import is_spot_spec
from flash.custom.types import integer
from flash.schema.fields import ConfigError, _require_environment_ref, _train_int

TRAIN_KEYS = {
    "max_steps",
    "max_context_tokens",
    "lora_rank",
    "lora_alpha",
    "save_every",
    "save_at_steps",
    "init_from_adapter",
}
TRAIN_DEFAULTS = {"max_steps": 1000, "max_context_tokens": 2048, "lora_rank": 16, "save_every": 10}
CUSTOM_KEYS = {"file", "resume_from", "idle_seconds", "max_wall_seconds", "controller_id"}
# A custom run's run-global deadline (gpu.max_wall_seconds). Queue time is not limited:
# custom.max_wall_seconds caps GPU session time from when the worker serves, and the run waits for
# a GPU until it gets one or is cancelled. This is only a backstop for a run nobody cancels.
CUSTOM_RUN_BACKSTOP_SECONDS = 7 * 24 * 3600


def parse_custom_section(value, algorithm):
    from flash.schema import parse_checkpoint_ref

    if algorithm != "custom":
        if value:
            raise ConfigError("[custom] only applies to algorithm = custom")
        return {}
    if not isinstance(value, dict) or set(value) - CUSTOM_KEYS:
        raise ConfigError(f"[custom] accepts only: {', '.join(sorted(CUSTOM_KEYS))}")
    file = value.get("file")
    if not isinstance(file, str) or not file.strip() or not file.endswith(".py"):
        raise ConfigError("[custom] file must name a local Python file, e.g. algorithm.py")
    controller = value.get("controller_id")
    if controller is not None and (
        not isinstance(controller, str)
        or len(controller) != 32
        or any(c not in "0123456789abcdef" for c in controller)
    ):
        raise ConfigError("invalid custom controller identity")
    resume = value.get("resume_from", "")
    parsed = parse_checkpoint_ref(resume)
    if not isinstance(resume, str) or (resume and (parsed is None or parsed[1] is None)):
        raise ConfigError("custom.resume_from must name an exact run/step-N checkpoint")
    try:
        wall = integer(value.get("max_wall_seconds", 3600), "custom.max_wall_seconds", 300, 86400)
        idle = integer(value.get("idle_seconds", 900), "custom.idle_seconds", 30, wall)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    return {
        "file": file,
        "resume_from": resume,
        "max_wall_seconds": wall,
        "idle_seconds": idle,
        **({"controller_id": controller} if controller is not None else {}),
    }


def validate_custom_spec(spec):
    # A custom run may name the environment it trains for ([environment] id, recorded on the run
    # like sft/grpo); the script still loads its own data, so the loader options stay rejected.
    environment = spec.to_dict()["environment"]
    if (
        any(value for key, value in environment.items() if key != "id")
        or spec.wandb.project
        or spec.wandb.run_name
        or spec.thinking
    ):
        raise ConfigError(
            "custom scripts own data, logging and prompt formatting; [environment] takes only id, "
            "and omit wandb and thinking"
        )
    if environment.get("id"):
        _require_environment_ref(
            environment["id"],
            '[environment] id must be a Freesolo environment id (for example "your-org/your-project/your-env")',
        )
    try:
        integer(spec.train.max_steps, "train.max_steps", 1, 1_000_000)
        # Rank/alpha use the common parser and model's serving rank cap. Context
        # uses the shared submission preflight and GPU memory-fit checks; custom
        # next-token losses only add a two-token minimum, not a separate ceiling.
        _train_int(
            {"max_context_tokens": spec.train.max_context_tokens},
            "max_context_tokens",
            minimum=2,
        )
        if not is_spot_spec(spec):
            # Spot normalizes save_every away: its recovery saves are automatic and time-based.
            integer(spec.train.save_every, "train.save_every", 1, 1_000_000)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    if spec.train.init_from_adapter and spec.custom.get("resume_from"):
        raise ConfigError(
            "train.init_from_adapter starts fresh optimizer state from any adapter; "
            "custom.resume_from continues a custom checkpoint. Set only one"
        )


def validate_custom_gpu_count(model, gpu_spec):
    """Validate custom placement and return its auto-sized card ceiling."""
    from flash.providers.core.base import custom_gpu_shape

    try:
        return custom_gpu_shape(model, gpu_spec.provider, gpu_spec.acceptable_types, None)[3]
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
