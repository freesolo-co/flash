"""Custom-only fields and constraints; common sections use the normal JobSpec parser."""

from flash._internal.channel import CLI_NAME
from flash.core.checkpoint_policy import is_spot_spec
from flash.custom.optimizers import DEFAULT_OPTIMIZER, OPTIMIZERS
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
CUSTOM_KEYS = {
    "file",
    "resume_from",
    "idle_seconds",
    "max_wall_seconds",
    "controller_id",
    "optimizer",
}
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
    optimizer = value.get("optimizer", DEFAULT_OPTIMIZER)
    if optimizer not in OPTIMIZERS:
        raise ConfigError(
            f"custom.optimizer must be one of: {', '.join(OPTIMIZERS)} (got {optimizer!r})"
        )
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
        # the default is omitted so specs prepared before the key existed keep their digests.
        **({"optimizer": optimizer} if optimizer != DEFAULT_OPTIMIZER else {}),
    }


CUSTOM_DOCS_URL = "https://docs.freesolo.co/guides/custom-algorithms"


def missing_environment_message():
    return (
        "custom runs train from a Freesolo environment; add one to your TOML:\n\n"
        "[environment]\n"
        'id = "your-org/your-project/your-env"\n\n'
        f"Publish one with `{CLI_NAME} env push --project <project-uuid> --name <name>`, then load "
        "it in your script with `env = client.environment()` (dataset, prompt_messages, "
        f"reward). See {CUSTOM_DOCS_URL}"
    )


# The first client release that sends client_version and requires [environment] on custom runs.
# Older clients (and anything sending no version) never sent one, so the control plane accepts
# their custom runs without it, with a deprecation warning, instead of breaking them.
CUSTOM_ENVIRONMENT_REQUIRED_SINCE = (1, 5, 0)
MISSING_ENVIRONMENT_DEPRECATION = (
    "custom runs without [environment] are deprecated; upgrade the Flash CLI and set "
    f"[environment] id so your script can load it with client.environment(). See {CUSTOM_DOCS_URL}"
)


def client_requires_custom_environment(client_version) -> bool:
    """Whether a submitting client is new enough that a custom run must name an environment."""
    if not isinstance(client_version, str):
        return False
    parts = []
    for part in client_version.split(".")[:3]:
        digits = "".join(ch for ch in part if ch.isdigit()) if part[:1].isdigit() else ""
        if not digits:
            return False
        parts.append(int(digits))
    return len(parts) == 3 and tuple(parts) >= CUSTOM_ENVIRONMENT_REQUIRED_SINCE


def validate_custom_spec(spec, *, require_environment=True):
    # A custom run trains from a Freesolo environment like sft/grpo: the id is staged like theirs
    # and the local script loads it with client.environment(). The CLI requires it; the control
    # plane passes require_environment=False and version-gates it (custom_environment_gate), so
    # older clients that cannot send one keep working. params configure the same loader, so they
    # are allowed; pip and secrets only apply on the GPU worker, while the script loads the
    # environment in the local controller's own Python environment.
    environment = spec.to_dict()["environment"]
    if not environment.get("id"):
        if require_environment:
            raise ConfigError(missing_environment_message())
        environment = {}
    if environment.get("id"):
        _require_environment_ref(
            environment["id"],
            '[environment] id must be a Freesolo environment id (for example "your-org/your-project/your-env")',
        )
    if environment.get("pip") or environment.get("secrets"):
        raise ConfigError(
            "[environment] pip and secrets apply on the GPU worker, but a custom script loads its "
            "environment locally: install the environment's dependencies and set its secrets in "
            f"the Python environment running `{CLI_NAME} train`"
        )
    if spec.wandb.project or spec.wandb.run_name or spec.thinking:
        raise ConfigError(
            "custom scripts own logging and prompt formatting; omit wandb and thinking"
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
