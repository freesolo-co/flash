"""Pool session checkpoints in the flash-custom-v1 layout, published to blob when configured.

A checkpoint directory holds ``adapter/`` (PEFT safetensors + adapter_config.json + tokenizer,
servable as is), ``state.pt`` (parameters by PEFT name, optimizer state_dict, RNG),
``algorithm.json`` and ``metadata.json``: the same files flash.custom writes, so the existing
resume and deploy paths read them. References are URIs:

* ``flash-artifact://<namespace>/<name>@<revision>/<path>``: Azure Blob artifact store
  (``flash.artifacts``) when its credentials are configured and ``FLASH_POOL_ARTIFACT_REPO``
  names the destination ``namespace/name``;
* ``file://<absolute path>``: the worker's local disk otherwise.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

FORMAT = "flash-custom-v1"
PEFT_PREFIX = "base_model.model."
_ARTIFACT_URI = re.compile(r"flash-artifact://([^/@]+/[^/@]+)@([^/]+)/(.+)")


def adapter_config(model_id, revision, rank, alpha, targets, language_prefix):
    leaves = sorted({name.rsplit(".", 1)[-1] for name in targets})
    exclude = None
    if language_prefix:
        exclude = rf"^(?!{re.escape(language_prefix)}(?:\.|$)).*$"
    return {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": model_id,
        "revision": revision,
        "r": rank,
        "lora_alpha": alpha,
        "lora_dropout": 0.0,
        "target_modules": leaves,
        # the text-only modality marker flash.adapters.targets requires.
        "exclude_modules": exclude,
        "bias": "none",
        "fan_in_fan_out": False,
        "use_rslora": False,
        "use_dora": False,
        "modules_to_save": None,
        "init_lora_weights": True,
        "inference_mode": True,
    }


def write_adapter(directory, tenant, config, dtype=None):
    """Servable PEFT adapter files (no tokenizer); used by checkpoints and the sampler.

    ``dtype`` casts the tensors (the sampler loads bfloat16; checkpoints keep float32).
    """
    from safetensors.torch import save_file

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for name, (a, b) in tenant.adapter.tensors.items():
        for suffix, value in (("lora_A", a), ("lora_B", b)):
            value = value.detach().to("cpu", dtype=dtype or value.dtype).contiguous()
            tensors[f"{PEFT_PREFIX}{name}.{suffix}.weight"] = value
    save_file(tensors, str(directory / "adapter_model.safetensors"))
    (directory / "adapter_config.json").write_text(json.dumps(config, indent=2))


def parameter_digest(named):
    import torch

    digest = hashlib.sha256()
    for key, value in sorted(named.items()):
        digest.update(key.encode())
        digest.update(value.contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def save(engine, tenant, directory, *, metadata, algorithm_state=None):
    """Write one complete checkpoint directory atomically and return its metadata."""
    import torch

    directory = Path(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".stage-", dir=directory.parent))
    try:
        write_adapter(stage / "adapter", tenant, engine.adapter_config(tenant))
        engine.tokenizer.save_pretrained(stage / "adapter")
        named = {
            key: value.detach().cpu() for key, value in tenant.adapter.named_parameters(PEFT_PREFIX)
        }
        metadata = {
            **engine.info(),
            **metadata,
            "format": FORMAT,
            "lora_rank": tenant.lora_rank,
            "lora_alpha": tenant.lora_alpha,
            "optimizer": tenant.optimizer_name,
            "parameter_sha256": parameter_digest(named),
        }
        torch.save(
            {
                "parameters": named,
                "optimizer": tenant.optimizer.state_dict(),
                "rng": tenant.generator.get_state(),
                "cuda_rng": [],
            },
            stage / "state.pt",
        )
        state = tenant.algorithm_state if algorithm_state is None else algorithm_state
        (stage / "algorithm.json").write_text(json.dumps(state, allow_nan=False))
        (stage / "metadata.json").write_text(json.dumps(metadata))
        stage.rename(directory)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return metadata


def restore(engine, tenant, source):
    """Load a checkpoint directory into a tenant; topology and base model must match."""
    import torch

    source = Path(source)
    metadata = json.loads((source / "metadata.json").read_text())
    info = engine.info()
    if any(metadata.get(key) != info.get(key) for key in ("model", "model_revision")):
        raise ValueError("checkpoint base model or immutable revision differs")
    if metadata.get("org_id") not in (None, tenant.org_id):
        raise ValueError("checkpoint belongs to another organization")
    _check_scaling(source, tenant)
    state = torch.load(source / "state.pt", map_location="cpu", weights_only=True)
    named = dict(tenant.adapter.named_parameters(PEFT_PREFIX))
    saved = state["parameters"]
    if set(named) != set(saved) or any(p.shape != saved[k].shape for k, p in named.items()):
        raise ValueError("checkpoint adapter topology (modules or rank) differs from the session")
    with torch.no_grad():
        for key, parameter in named.items():
            parameter.copy_(saved[key])
    # an optimizer's state only transfers to the same optimizer; otherwise it starts fresh.
    if metadata.get("optimizer", "adamw") == tenant.optimizer_name and state.get("optimizer"):
        tenant.optimizer.load_state_dict(state["optimizer"])
    if isinstance(state.get("rng"), torch.Tensor) and state["rng"].dtype == torch.uint8:
        # a flash.custom global-RNG state of another size keeps the session seed.
        with contextlib.suppress(RuntimeError):
            tenant.generator.set_state(state["rng"])
    algorithm = source / "algorithm.json"
    tenant.algorithm_state = json.loads(algorithm.read_text()) if algorithm.exists() else {}
    return metadata


def _check_scaling(source, tenant):
    """Reject an adapter whose alpha/r differs: copying A/B would change its delta."""
    config_path = source / "adapter" / "adapter_config.json"
    if not config_path.is_file():
        raise ValueError("checkpoint has no adapter_config.json")
    config = json.loads(config_path.read_text())
    rank, alpha = config.get("r"), config.get("lora_alpha")
    if not isinstance(rank, int) or not isinstance(alpha, int | float) or rank <= 0:
        raise ValueError("checkpoint adapter_config.json has no valid r / lora_alpha")
    if rank != tenant.lora_rank or float(alpha) != float(tenant.lora_alpha):
        raise ValueError(
            f"checkpoint LoRA r={rank}, alpha={alpha} differs from the session's "
            f"r={tenant.lora_rank}, alpha={tenant.lora_alpha:g} (pool sessions use alpha = 2r)"
        )


def publish(directory, *, org_id, session_id, name):
    """Upload a checkpoint directory to the artifact store, or reference it locally."""
    repo = os.environ.get("FLASH_POOL_ARTIFACT_REPO", "").strip()
    from flash.artifacts.config import configured

    if not repo or not configured():
        return f"file://{Path(directory).resolve()}"
    from flash.artifacts.api import ArtifactStore

    path = f"{_slug(org_id)}/{_slug(session_id)}/{name}"
    store = ArtifactStore(token=None)
    store.create_repo(repo, exist_ok=True)
    commit = store.upload_folder(folder_path=str(directory), repo_id=repo, path_in_repo=path)
    return f"flash-artifact://{repo}@{commit.oid}/{path}"


def fetch(uri, workspace, local_root):
    """A local directory holding the checkpoint named by ``uri``.

    ``file://`` URIs may only name checkpoints under ``local_root`` (the worker's own
    checkpoint tree); restore() additionally refuses another organization's checkpoint.
    """
    if not isinstance(uri, str):
        raise ValueError("init_from must be a checkpoint URI string")
    if uri.startswith("file://"):
        path = Path(uri[len("file://") :])
        root = Path(local_root).resolve()
        if not path.resolve().is_relative_to(root) or not (path / "state.pt").is_file():
            raise ValueError("unknown local checkpoint")
        return path
    match = _ARTIFACT_URI.fullmatch(uri)
    if match is None:
        raise ValueError("init_from must be a file:// or flash-artifact:// checkpoint URI")
    from flash.artifacts.api import download_snapshot

    repo, revision, path = match.groups()
    root = download_snapshot(
        repo,
        revision=revision,
        local_dir=str(workspace),
        allow_patterns=[f"{path}/**"],
        token=None,
    )
    from flash.engine.support.checkpoint_transport import restore_directory

    source = Path(root) / path
    restore_directory(str(source))
    return source


def _slug(value):
    return re.sub(r"[^A-Za-z0-9_-]", "-", str(value))[:64] or "x"
