"""Pinned training dependencies. Installation runs at image build, never from a job."""

import hashlib
import json
from importlib import metadata, util
from pathlib import Path
from urllib.parse import urlsplit

# The release builder can change ZIP timestamps and dist-info. Pin every package member
# (including paths) from eb713e4184e0f9e87e3ca8bffa90cfb7fa1588de, not those timestamps.
WHEELS = {
    "freesolo-chalk": "fa17c44822a9ecaf8fd53ab63444eed94cff7271a298784006b6d194fe5967de",
    "flash-attn-3": "ad5a4df356a786e817dd2ba2e63bb6406dc13d1695fae0b6ba090b8968832ad9",
}
_CHALK_WHEEL = "freesolo_chalk-0.6.0-py3-none-any.whl"
_FA3_WHEEL = "flash_attn_3-3.0.1-cp310-abi3-manylinux_2_28_x86_64.whl"


def _chalk_digest(names, read) -> str:
    manifest = hashlib.sha256()
    for name in sorted(names):
        data = read(name)
        manifest.update(f"{hashlib.sha256(data).hexdigest()}  {name}\n".encode())
    return manifest.hexdigest()


def _verify_chalk(path: Path) -> None:
    from zipfile import ZipFile

    metadata_files = {
        f"freesolo_chalk-0.6.0.dist-info/{name}"
        for name in (
            "licenses/LICENSE",
            "licenses/NOTICE",
            "METADATA",
            "WHEEL",
            "top_level.txt",
            "RECORD",
        )
    }
    with ZipFile(path) as wheel:
        names = wheel.namelist()
        if len(names) != len(set(names)) or any(
            not name.startswith("chalk/") and name not in metadata_files for name in names
        ):
            raise ValueError("unexpected Chalk wheel contents")
        package = [name for name in names if name.startswith("chalk/")]
        if _chalk_digest(package, wheel.read) != WHEELS["freesolo-chalk"]:
            raise ValueError("Chalk package digest mismatch")


def _local_wheel(name: str, version: str, module: str) -> bool:
    dist = metadata.distribution(name)
    if dist.version != version:
        return False
    source = json.loads(dist.read_text("direct_url.json") or "{}")
    url = urlsplit(source.get("url", ""))
    if url.scheme != "file" or url.netloc or not url.path.endswith(".whl"):
        return False
    spec = util.find_spec(module)
    if not spec or not spec.origin:
        return False
    origin = Path(spec.origin)
    if not any(Path(str(dist.locate_file(f))) == origin for f in dist.files or ()):
        return False
    if name == "freesolo-chalk":
        root = origin.parent.parent
        files = [
            p.relative_to(root).as_posix()
            for p in origin.parent.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts
        ]
        return _chalk_digest(files, lambda key: (root / key).read_bytes()) == WHEELS[name]
    return source["archive_info"]["hashes"]["sha256"] == WHEELS[name]


def available() -> bool:
    """Check the interpreter before mutating the model; older images retain stock training."""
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
        from chalk.transformers import apply_chalk_kernel_to_qwen35  # noqa: F401
        from flash_attn_interface import flash_attn_varlen_func  # noqa: F401
    except (ImportError, AttributeError, KeyError, TypeError, ValueError, OSError, RuntimeError):
        return False
    return True


def _install(local_chalk: Path | None) -> None:
    """Install only verified wheels into the worker's isolated verl interpreter."""
    import subprocess
    import sys
    import tempfile

    pip = [sys.executable, "-I", "-m", "pip", "--isolated", "--disable-pip-version-check"]
    with tempfile.TemporaryDirectory() as tmp:
        download = [
            *pip,
            "download",
            "--no-cache-dir",
            "--no-deps",
            "--only-binary=:all:",
            "-d",
            tmp,
        ]
        if local_chalk is None:
            subprocess.run(
                [*download, "--index-url", "https://pypi.org/simple", "freesolo-chalk==0.6.0"],
                check=True,
            )
            local_chalk = Path(tmp) / _CHALK_WHEEL
        _verify_chalk(local_chalk)
        url = f"https://download.pytorch.org/whl/cu128/{_FA3_WHEEL}#sha256={WHEELS['flash-attn-3']}"
        subprocess.run([*download, "--no-index", url], check=True)
        fa3 = Path(tmp) / _FA3_WHEEL
        subprocess.run(
            [
                *pip,
                "install",
                "--no-index",
                "--no-deps",
                "--no-cache-dir",
                "--force-reinstall",
                str(local_chalk),
                str(fa3),
            ],
            check=True,
        )
    if not available():
        raise RuntimeError("incompatible Chalk training stack")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--local-chalk", type=Path, help="Check a release candidate before publication"
    )
    _install(parser.parse_args().local_chalk)
