"""The exact repository inputs of the serving Modal app: shipped sources and image inputs.

Modal discards every CPU+GPU memory snapshot when a deploy changes an app's code or image. The
app used to mount the whole ``flash`` package and redeploy on any change under ``flash/``,
``pyproject.toml`` or ``uv.lock``, so a training-only change or a version bump threw every snapshot
away. Now the image mounts only the static import closure of ``modal_app`` (computed here), and the
deploy workflows redeploy the Modal app only when :func:`fingerprint` of that closure, the image's
dependency lists, the build-time vLLM repair or the deploy workflow differs from the deployed
revision.

The mount and the gate use the same closure, so the container never holds a file the gate did not
fingerprint: code reachable only through an import this module cannot see fails loudly with
``ModuleNotFoundError`` instead of running stale. Imports it cannot resolve statically are refused
(:class:`ClosureError`), which fails ``modal deploy`` and the gate fails closed (redeploys).

Pure standard library: the deploy gate runs this file with the runner's bare ``python3`` before any
dependency is installed (``python3 flash/serving/app/modal_sources.py <deployed-sha> <sha>``).
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import subprocess
import sys
import tomllib
from collections.abc import Callable, Iterable
from pathlib import Path, PurePosixPath

ENTRY_MODULE = "flash.serving.app.modal_app"
PACKAGE = "flash"
# Image inputs outside the mounted closure (see modal_app's image definition).
PYPROJECT = "pyproject.toml"
IMAGE_EXTRAS = ("serve-runtime", "serving")
VLLM_REPAIR = "docker/patch_vllm_moe_lora.py"

# Files that resolve module names at runtime. Each one must keep every target as a relative module
# string constant in the same file (a lazy ``__getattr__`` export map), which the closure follows.
LAZY_EXPORT_FILES = frozenset({"flash/serve/app/__init__.py"})

_DYNAMIC_IMPORTERS = frozenset({"import_module", "__import__", "spec_from_file_location"})
_ABSOLUTE_NAME = re.compile(r"flash(?:\.[A-Za-z_]\w*)+")
_RELATIVE_NAME = re.compile(r"\.+[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*")

Reader = Callable[[str], "str | None"]


class ClosureError(RuntimeError):
    """The serving closure cannot be determined statically; ship and deploy nothing on a guess."""


def _module_path(name: str, read: Reader) -> str | None:
    base = name.replace(".", "/")
    for candidate in (f"{base}.py", f"{base}/__init__.py"):
        if read(candidate) is not None:
            return candidate
    return None


def _package_of(path: str) -> str:
    parts = PurePosixPath(path).with_suffix("").parts
    return ".".join(parts[:-1])


def _resolve_relative(path: str, level: int, module: str | None) -> str:
    package = _package_of(path).split(".")
    if level > len(package):
        raise ClosureError(f"{path}: relative import escapes the {PACKAGE} package")
    base = package[: len(package) - (level - 1)]
    return ".".join([*base, *([module] if module else [])])


def _is_dynamic_import(node: ast.Call) -> bool:
    func = node.func
    name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
    return name in _DYNAMIC_IMPORTERS


def _references(path: str, source: str) -> tuple[set[str], set[str]]:
    """Return (required module names, optional dotted names) referenced by one source file."""
    tree = ast.parse(source, filename=path)
    required: set[str] = set()
    optional: set[str] = set()
    dynamic: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            required.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = _resolve_relative(path, node.level, node.module) if node.level else node.module
            if module is None:
                continue
            required.add(module)
            # ``from package import name`` loads a submodule when ``name`` is one.
            optional.update(f"{module}.{alias.name}" for alias in node.names if alias.name != "*")
        elif isinstance(node, ast.Call) and _is_dynamic_import(node):
            dynamic.append(node.lineno)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            # A dotted target passed as a string, e.g. vLLM's ``worker_extension_cls``. Prose that
            # merely mentions a module (docstrings, error messages) is not an import.
            if _ABSOLUTE_NAME.fullmatch(node.value.split(":")[0]):
                optional.add(node.value.split(":")[0])
            if path in LAZY_EXPORT_FILES and _RELATIVE_NAME.fullmatch(node.value):
                level = len(node.value) - len(node.value.lstrip("."))
                optional.add(_resolve_relative(path, level, node.value[level:]))
    if dynamic and path not in LAZY_EXPORT_FILES:
        lines = ", ".join(str(line) for line in dynamic)
        raise ClosureError(
            f"{path}:{lines}: a runtime import the serving closure cannot follow. Import the module "
            "statically, or list the file in LAZY_EXPORT_FILES with its targets as relative "
            "module string constants."
        )
    return required, optional


def _with_parents(name: str) -> Iterable[str]:
    parts = name.split(".")
    for end in range(1, len(parts) + 1):
        yield ".".join(parts[:end])


def closure(read: Reader, entry: str = ENTRY_MODULE) -> tuple[str, ...]:
    """Every ``flash`` source file importing ``entry`` can execute, including lazy imports.

    Imports inside functions and ``TYPE_CHECKING`` blocks count too: over-including only costs a
    redeploy, while a missing file would break the container.
    """
    found: set[str] = set()
    pending = [entry]
    while pending:
        name = pending.pop()
        candidates = list(_with_parents(name))
        for module in candidates:
            path = _module_path(module, read)
            if path is None:
                if module == name:
                    raise ClosureError(f"cannot resolve serving import {name!r}")
                # A parent namespace without __init__.py.
                continue
            if path in found:
                continue
            found.add(path)
            source = read(path)
            assert source is not None
            required, optional = _references(path, source)
            pending.extend(m for m in required if m.split(".")[0] == PACKAGE)
            for dotted in optional:
                # The longest prefix that is a module: an attribute path names its module.
                parts = dotted.split(".")
                for end in range(len(parts), 0, -1):
                    prefix = ".".join(parts[:end])
                    if prefix.split(".")[0] == PACKAGE and _module_path(prefix, read):
                        pending.append(prefix)
                        break
    return tuple(sorted(found))


def _image_dependencies(pyproject: str) -> dict[str, list[str]]:
    project = tomllib.loads(pyproject)["project"]
    extras = project.get("optional-dependencies", {})
    # Exactly what Modal's pip_install_from_pyproject reads; the package version is not an input.
    return {
        "dependencies": list(project.get("dependencies", [])),
        **{extra: list(extras.get(extra, [])) for extra in IMAGE_EXTRAS},
    }


def fingerprint(read: Reader, extra_files: Iterable[str] = ()) -> str:
    """Digest of everything the deployed serving Modal app is built from in this repository."""
    digest = hashlib.sha256()

    def add(label: str, content: str | None) -> None:
        payload = json.dumps([label, content]).encode()
        digest.update(len(payload).to_bytes(8, "big") + payload)

    for path in closure(read):
        add(path, read(path))
    pyproject = read(PYPROJECT)
    if pyproject is None:
        raise ClosureError(f"{PYPROJECT} is missing")
    add("image-dependencies", json.dumps(_image_dependencies(pyproject), sort_keys=True))
    for path in sorted({VLLM_REPAIR, *extra_files}):
        add(path, read(path))
    return digest.hexdigest()


def working_tree_reader(root: Path) -> Reader:
    def read(path: str) -> str | None:
        target = root / path
        return target.read_text(encoding="utf-8") if target.is_file() else None

    return read


def git_reader(root: Path, revision: str) -> Reader:
    """Read files at ``revision`` without touching the working tree."""
    listing = subprocess.run(
        ["git", "-C", str(root), "ls-tree", "-r", "-z", "--name-only", revision],
        check=True,
        capture_output=True,
    ).stdout
    files = {name.decode() for name in listing.split(b"\0") if name}
    cache: dict[str, str] = {}

    def read(path: str) -> str | None:
        if path not in files:
            return None
        if path not in cache:
            cache[path] = subprocess.run(
                ["git", "-C", str(root), "show", f"{revision}:{path}"],
                check=True,
                capture_output=True,
            ).stdout.decode("utf-8")
        return cache[path]

    return read


def mount_ignore(root: Path) -> Callable[[Path], bool]:
    """``add_local_python_source(PACKAGE, ignore=...)`` filter shipping only the closure.

    Modal calls it with paths relative to the package directory, and only at deploy time, so the
    closure is computed lazily, never on a container import.
    """
    shipped: set[str] = set()

    def ignore(relative: Path) -> bool:
        if not shipped:
            shipped.update(closure(working_tree_reader(root)))
        path = f"{PACKAGE}/{relative.as_posix()}"
        # Keep directories that contain a shipped file so the walk reaches it.
        return path not in shipped and not any(item.startswith(path + "/") for item in shipped)

    return ignore


def main(argv: list[str], root: Path | None = None) -> int:
    """``<deployed-sha> <candidate-sha> [extra file ...]``: print ``changed`` or ``unchanged``.

    Any error exits non-zero; the deploy gates then redeploy.
    """
    if len(argv) < 2:
        print(main.__doc__, file=sys.stderr)
        return 2
    root = root or Path(__file__).resolve().parents[3]
    deployed, candidate, *extra = argv
    before = fingerprint(git_reader(root, deployed), extra)
    after = fingerprint(git_reader(root, candidate), extra)
    print("unchanged" if before == after else "changed")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
