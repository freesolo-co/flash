"""Optional, operator-provisioned training interpreter. Never install packages in a job.

Use a dedicated copy of the worker's FLASH_VERL_PYTHON environment. Verify both wheel
SHA256s below before installing from local paths with pip --no-index --no-deps. Set
FLASH_CHALK_TRAINING=1 only in that worker's trusted environment. Leave ordinary images,
including the rollout and serving environments, untouched.
"""

import json
from importlib import metadata, util
from pathlib import Path
from urllib.parse import urlsplit

# The 0.6.0 wheel is built from 8223ddc5a144423910dd40dba7e5a1c75e4d0463.
WHEELS = {
    "freesolo-chalk": "d4c3fa2f5cd0a528cc8454baa47244b79c41f165146ab65a53c8dd8a52a62d91",
    "flash-attn-3": "ad5a4df356a786e817dd2ba2e63bb6406dc13d1695fae0b6ba090b8968832ad9",
}


def _local_wheel(name: str, version: str, module: str) -> bool:
    # pip records the source digest for direct wheel installs (PEP 610). Reject editable,
    # index, unknown and shadowed installs before importing either optional dependency.
    dist = metadata.distribution(name)
    if dist.version != version:
        return False
    source = json.loads(dist.read_text("direct_url.json") or "{}")
    url = urlsplit(source.get("url", ""))
    if url.scheme != "file" or url.netloc or not url.path.endswith(".whl"):
        return False
    if source["archive_info"]["hashes"]["sha256"] != WHEELS[name]:
        return False
    spec = util.find_spec(module)
    return bool(
        spec
        and spec.origin
        and any(Path(str(dist.locate_file(f))) == Path(spec.origin) for f in dist.files or ())
    )


def available() -> bool:
    """Check trusted image metadata, not user-supplied environment or wheel locations."""
    try:
        if not (
            metadata.version("torch") in {"2.10.0", "2.10.0+cu128"}
            and metadata.version("triton") == "3.6.0"
            and metadata.version("transformers") == "5.12.1"
            and metadata.version("peft") == "0.21.2"
            and _local_wheel("freesolo-chalk", "0.6.0", "chalk")
            and _local_wheel("flash-attn-3", "3.0.1", "flash_attn_interface")
        ):
            return False
        import torch

        if torch.version.cuda != "12.8":
            return False
        import flash_attn_interface  # noqa: F401
        from chalk.transformers import apply_chalk_kernel_to_qwen35  # noqa: F401
    except (ImportError, AttributeError, KeyError, TypeError, ValueError, OSError, RuntimeError):
        return False
    return True
