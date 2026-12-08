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
        if options.rollout_mode != "sync" and (options.algorithm != "grpo" or options.multi_turn):
            raise ValueError("partial rollouts are supported only for single-turn GRPO")
        if options.rollout_mode != "sync" and options.structured_outputs:
            # a resumed segment would restart the grammar matcher at the start of the response
            raise ValueError("partial rollouts cannot resume structured-output generations")
        if options.rollout_mode != "sync" and options.stop_sequences:
            # vLLM matches stop strings in one request's output; a resume would miss a split one
            raise ValueError("partial rollouts cannot resume generations with stop sequences")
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
