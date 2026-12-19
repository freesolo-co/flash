"""Pinned original weights for local single-card training and adapter inference, not hosted FP8."""

import hashlib
import json
from pathlib import Path

from flash.core.catalog import MODELS

# These checkpoints have no managed training revision. Never fall back to a mutable Hub branch.
_PINS = {
    "Qwen/Qwen3.5-9B": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
    "Qwen/Qwen3.6-35B-A3B": "345d467b117d1fd5eda9b879a5988de9ae5f47a7",
}
REVISIONS = {name: model.managed_revision or _PINS[name] for name, model in MODELS.items()}


def checkpoint_identity(checkpoint, model):
    """Bind both serving arms to the same local adapter bytes and source checkpoint."""
    root = Path(checkpoint)
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    if metadata["model"] != model or metadata["model_revision"] != REVISIONS[model]:
        raise ValueError("adapter model or immutable revision differs")
    adapter = root / "adapter"
    config = (adapter / "adapter_config.json").read_bytes()
    settings = json.loads(config)
    if settings["base_model_name_or_path"] != model or settings["r"] != 8:
        raise ValueError("expected a rank-8 adapter for the selected base")
    weights = adapter / "adapter_model.safetensors"
    if not weights.stat().st_size:
        raise ValueError("empty adapter")
    with weights.open("rb") as handle:
        return {
            "config_sha256": hashlib.sha256(config).hexdigest(),
            "weights_sha256": hashlib.file_digest(handle, "sha256").hexdigest(),
        }
