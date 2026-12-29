"""Provision a private Inkling interpreter over the worker's pinned CUDA stack."""

import json
import os
import subprocess
from pathlib import Path

from flash.core.catalog import INKLING_MAX_CONTEXT, INKLING_REVISION

# Share torch/torchvision, CUDA libraries, causal-conv1d and pyarrow. Never let a
# Transformers dependency resolution replace any of the verl image's packages.
_OVERLAY = (
    "transformers==5.27.1",
    "peft==0.22.0",
    "accelerate==1.16.0",
    "tokenizers==0.23.3",
    "huggingface-hub==2.8.0",
    "safetensors==0.8.0",
    "kernels==0.19.3",
    "tomlkit==0.15.3",
    "regex==2026.12.31",
    "httpx2==2.18.3",
    "httpcore2==2.18.3",
    "truststore==0.10.5",
    "hf-xet==1.8.2",
    "click==8.5.1",
    "typer==0.30.1",
    "annotated-doc==0.0.7",
)


# Custom and hosted workers run the storage and TLS code inside this interpreter.
# The parent image's purelib doesn't reliably include its Azure namespace. Numerical
# SFT/GRPO children don't need these dependencies; their parent owns publication.
_WORKER = (
    "pydantic-settings==2.16.4",
    "python-dotenv==1.2.4",
    "azure-core==1.41.0",
    "azure-identity==1.27.1",
    "azure-storage-blob==12.31.1",
    "msal==1.40.0",
    "msal-extensions==1.3.1",
    "isodate==0.7.2",
    "pyjwt==2.15.0",
    "cryptography==51.0.1",
    "cffi==2.0.0",
    "pycparser==3.0",
)


def inkling_runtime(python_bin, options, data):
    if (
        options.model_revision != INKLING_REVISION
        or options.gpu_count != 1
        or data.multimodal
        or data.max_length > INKLING_MAX_CONTEXT
        or data.profile.packing_mode != "exact-unpacked"
        or data.profile.examples_per_update != 1
    ):
        raise ValueError("Inkling requires pinned, single-GPU, unpacked text SFT")
    return provision_inkling_runtime(python_bin, options.paths.workdir)


def provision_inkling_runtime(python_bin, workdir, *, worker=False):
    root = Path(workdir) / "inkling-venv"
    subprocess.run(["uv", "venv", "--python", python_bin, str(root)], check=True)
    python = str(root / "bin" / "python")
    packages = _OVERLAY + _WORKER if worker else _OVERLAY
    subprocess.run(["uv", "pip", "install", "--python", python, "--no-deps", *packages], check=True)

    # A venv created from a venv inherits its base Python, NOT its packages.
    def site_packages(executable):
        return subprocess.check_output(
            [executable, "-I", "-c", 'import sysconfig; print(sysconfig.get_path("purelib"))'],
            text=True,
        ).strip()

    (Path(site_packages(python)) / "worker.pth").write_text(site_packages(python_bin) + "\n")
    probe = 'import torch, pyarrow, peft, causal_conv1d; from transformers import Inkling2LoopForConditionalGeneration; import importlib.util; print(int(importlib.util.find_spec("wandb") is not None))'
    if worker:
        probe = (
            "from azure.storage.blob import BlobServiceClient; "
            "from azure.identity import DefaultAzureCredential; "
            "import cryptography.x509, pydantic_settings, fastapi, uvicorn, httpx, starlette; "
            + probe
        )
    wandb = (
        subprocess.check_output(
            [python, "-I", "-c", probe], text=True, env={**os.environ, "HF_HUB_OFFLINE": "1"}
        ).strip()
        == "1"
    )
    return python, {"wandb": wandb}


def inkling_command(python_bin, launch_path, config, resume_step):
    path = Path(launch_path)
    launch = json.loads(path.read_text())
    if launch["total_steps"] != config["total_training_steps"]:
        raise ValueError("Inkling training horizon mismatch")
    path.write_text(json.dumps({**config, **launch, "resume_step": resume_step}))
    return [python_bin, "-m", "flash.engine.worker.train.sft.child.inkling", str(path)]
