"""Add a verified Chalk training cache to an SM90 worker image."""

import json
import tempfile
from pathlib import Path

from flash.engine.worker.runtime import chalk_warmup


def warm_image(out: Path, *, verify_cache: bool) -> None:
    """Add to the ordinary image cache in place, at its final Triton paths.

    The sandbox exports, removes and restores this tree between calls. A different
    process must replay the same workload without lowering any new Triton kernels.
    Training never downloads a config or builds a separate cache on startup.
    """
    out = out.resolve(strict=True)
    receipt = out / "chalk.json"
    if verify_cache:
        cold = json.loads(receipt.read_text())
        if (
            cold["engaged"] != chalk_warmup.EXPECTED
            or type(cold["compiles"]) is not int
            or cold["compiles"] <= 0
            or "reload_compiles" in cold
        ):
            raise RuntimeError("invalid cold Chalk bake receipt")
    else:
        from huggingface_hub import hf_hub_download

        if receipt.exists():
            raise FileExistsError(receipt)
        hf_hub_download(
            chalk_warmup.MODEL, "config.json", revision=chalk_warmup.REVISION, token=False
        )
    with tempfile.TemporaryDirectory() as tmp:
        result = chalk_warmup._run(out, Path(tmp) / "worker", reload=verify_cache)
    if verify_cache:
        if cold["identity"] != result["identity"]:
            raise RuntimeError("Chalk image cache identity changed on reload")
        result = {**cold, "reload_compiles": result["compiles"]}
    receipt.write_text(json.dumps(result, sort_keys=True) + "\n")
