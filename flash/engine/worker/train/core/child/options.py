"""validated, serializable options for an explicitly constructed trainer runtime."""

from dataclasses import asdict, dataclass, field, fields

from flash.engine.worker.train.core.rollout.modes import ROLLOUT_MODES


@dataclass(frozen=True)
class RuntimeOptions:
    algorithm: str
    total_steps: int
    readiness_path: str
    seed: int = 42
    save_at_steps: tuple[int, ...] = ()
    checkpoint_published_dir: str = ""
    reentrant_checkpointing: bool = False
    lora_language_prefix: str = ""
    multimodal: bool = False
    gdn_model_type: str | None = None
    chalk_kernels: bool = False
    chalk_layer_model: str = ""
    local_expert_banks: bool = False
    # world-size-1 engines skip the FSDP2 wrapper when that is numerically exact (see world1.py).
    fsdp_world1_unwrapped: bool = False
    wandb: bool = False
    dp_cards: int = 1
    per_turn_credit: bool = False
    mask_truncated_completions: bool = False
    stop_sequences: tuple[str, ...] = ()
    image_pad_token_id: int | None = None
    structured_outputs: dict | None = None
    kl_ref_adapter: bool = False
    multi_turn: bool = False
    rollout_mode: str = "sync"
    rollout_run_id: str = ""
    rollout_template_kwargs: dict = field(default_factory=dict)

    def __post_init__(self):
        for name in ("chalk_kernels", "fsdp_world1_unwrapped", "local_expert_banks"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a boolean")

        if not isinstance(self.chalk_layer_model, str) or (
            self.chalk_layer_model and (not self.chalk_kernels or self.fsdp_world1_unwrapped)
        ):
            raise ValueError("invalid layer-only Chalk request")
        if self.local_expert_banks and not (
            self.algorithm == "sft"
            and type(self.dp_cards) is int
            and self.dp_cards == 1
            and self.reentrant_checkpointing is True
            and self.multimodal is False
            and not self.kl_ref_adapter
            and not self.chalk_kernels
            and not self.fsdp_world1_unwrapped
        ):
            raise ValueError("invalid local_expert_banks request")

    @classmethod
    def decode(cls, value):
        unknown = set(value) - {item.name for item in fields(cls)}
        if unknown:
            raise ValueError(f"unknown trainer runtime options: {sorted(unknown)}")
        options = cls(**value)
        if options.algorithm not in {"sft", "grpo"}:
            raise ValueError("unknown training algorithm")
        if type(options.total_steps) is not int or options.total_steps <= 0:
            raise ValueError("total_steps must be a positive integer")
        if options.rollout_mode not in ROLLOUT_MODES:
            raise ValueError("unknown GRPO rollout mode")
        if options.rollout_mode != "sync" and options.algorithm != "grpo":
            raise ValueError("partial rollouts are supported only for GRPO")
        if options.dp_cards <= 0:
            raise ValueError("device count must be positive")
        if any(
            type(step) is not int or not 0 < step <= options.total_steps
            for step in options.save_at_steps
        ):
            raise ValueError("checkpoint steps must be within the training horizon")
        return options

    def encode(self):
        return asdict(self)

    def should_save(self, step):
        return not self.save_at_steps or step in self.save_at_steps or step == self.total_steps
