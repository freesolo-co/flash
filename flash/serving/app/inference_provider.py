"""Operator settings for hosted models. Edit the table and redeploy to apply."""

from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class ModelPolicy:
    min_capacity: int = 0
    max_capacity: int = 2
    lambda_gpus: tuple[str, ...] | list[str] = ()
    # DeepSeek retains its smaller development pool; None uses max_capacity everywhere.
    dev_max_capacity: int | None = None
    # Modal fallback cold-start knobs (main only; dev never holds idle GPUs). The defaults keep
    # the shipped behaviour. Price before raising (approximate Modal list $/GPU-h: A10G 1.10,
    # L40S 1.95, A100-80GB 2.50, H200 4.54): a warm floor of 1 bills ~730 h/month per model
    # (0.8B on A10G ~$800, 9B on L40S ~$1,420); a deploy window of W s bills at most W/3600 h
    # per deploy; each extra idle second bills only after a model's last request.
    # Idle seconds before a Modal engine that is not being handed off to Lambda scales down.
    modal_idle_seconds: int = 60
    # Modal engines kept warm at all times while no Lambda worker serves the model.
    modal_warm_floor: int = 0
    # After a checkpoint deploy registers on Modal, keep one engine warm this long so the
    # caller's first requests after "ready" do not cold-start a GPU.
    deploy_warm_seconds: int = 0

    def __post_init__(self):
        if type(self.min_capacity) is not int or type(self.max_capacity) is not int:
            raise ValueError("capacity must use integers")
        for maximum in (self.max_capacity, self.dev_max_capacity):
            if maximum is None:
                continue
            if (
                type(self.min_capacity) is not int
                or type(maximum) is not int
                or not 0 <= self.min_capacity <= maximum
                or maximum < 1
            ):
                raise ValueError(
                    "capacity requires integer 0 <= min_capacity <= max_capacity; max_capacity >= 1"
                )
        for name in ("modal_idle_seconds", "modal_warm_floor", "deploy_warm_seconds"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"capacity knob {name} must be a non-negative integer")
        if self.modal_idle_seconds < 2 or self.modal_warm_floor > self.max_capacity:
            raise ValueError(
                "capacity requires modal_idle_seconds >= 2 and modal_warm_floor <= max_capacity"
            )
        if not isinstance(self.lambda_gpus, (tuple, list)) or any(
            gpu not in {"H100", "H200", "B200"} for gpu in self.lambda_gpus
        ):
            # Lambda serving never rents A10 or A100; those stay Modal-only.
            raise ValueError("lambda_gpus must be a list or tuple of approved GPU names")
        object.__setattr__(self, "lambda_gpus", tuple(self.lambda_gpus))


# Every model scales to zero when idle (2026-11-25): no idle GPU floor in main or dev.
# Every model may scale to 4 GPUs (2026-12-04); DeepSeek keeps its 1-GPU development pool.
# Minimums apply to main only; dev always scales to zero when idle.
# Lambda is preferred; Modal is a scale-to-zero fallback sharing max_capacity.
# The fleet controller transfers slots as Lambda workers become ready. Handoffs
# allow one temporary extra GPU, then drain the replaced Modal replica before
# starting another. lambda_gpus is an allowlist: use the cheapest available offer.
MODEL_POLICIES = {
    "Qwen/Qwen3.5-0.8B": ModelPolicy(min_capacity=0, max_capacity=4),
    "Qwen/Qwen3.5-0.8B-Base": ModelPolicy(min_capacity=0, max_capacity=4),
    "Qwen/Qwen3.5-4B": ModelPolicy(min_capacity=0, max_capacity=4),
    "Qwen/Qwen3.5-9B": ModelPolicy(min_capacity=0, max_capacity=4),
    "Qwen/Qwen3.5-9B-Base": ModelPolicy(
        min_capacity=0,
        max_capacity=4,
        lambda_gpus=["H100"],
    ),
    "Qwen/Qwen3.8-27B": ModelPolicy(min_capacity=0, max_capacity=4),
    "Qwen/Qwen3.6-35B-A3B": ModelPolicy(min_capacity=0, max_capacity=4),
    "deepseek-ai/DeepSeek-V4.1-Flash-1017": ModelPolicy(
        min_capacity=0,
        max_capacity=4,
        dev_max_capacity=1,
    ),
}


def policy_for(model):
    try:
        return MODEL_POLICIES[model]
    except KeyError:
        raise ValueError(f"No serving capacity policy for {model}") from None


def minimum_for(model, environment):
    """Idle GPU floor; development never reserves idle capacity."""
    if environment not in {"main", "dev"}:
        raise ValueError("Serving capacity requires the main or dev environment")
    policy = policy_for(model)
    return 0 if environment == "dev" else policy.min_capacity


def modal_floor(model, environment, *, deploy_warm_until=None, now=0.0):
    """Modal fallback engines held warm (``min_containers``) while Lambda serves nothing."""
    if environment not in {"main", "dev"}:
        raise ValueError("Serving capacity requires the main or dev environment")
    if environment == "dev":
        return 0
    policy = policy_for(model)
    deploying = deploy_warm_until is not None and now < deploy_warm_until
    return max(policy.modal_warm_floor, int(deploying))


def capacity_for(model, provider):
    policy = policy_for(model)
    if provider == "lambda":
        return policy.min_capacity, policy.max_capacity
    if provider == "modal":
        return 0, policy.max_capacity
    return 0, 0


def lambda_models():
    """Models supported by the Lambda worker runtime, all with Modal fallback."""
    from flash.serving.src.engine.model_config import base_models

    return base_models()


def modal_gpus_for(model):
    from flash.serving.src.engine.model_config import base_models

    if model not in base_models():
        raise ValueError("Provider policy is only defined for hosted Qwen")
    if model == "Qwen/Qwen3.6-35B-A3B":
        return ["H200"]
    if model in {"Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-0.8B-Base"}:
        return ["A10G", "A100-80GB"]
    if model == "Qwen/Qwen3.5-4B":
        return ["A10G", "L40S", "A100-80GB"]
    if model in {"Qwen/Qwen3.5-9B", "Qwen/Qwen3.5-9B-Base"}:
        return ["L40S", "A100-80GB"]
    return ["A100-80GB"]
