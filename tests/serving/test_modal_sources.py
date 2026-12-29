"""The serving Modal app ships, and redeploys on, exactly its engine's import closure.

Modal discards every GPU memory snapshot when a deploy changes the app's code or image, so a
training-only change or a version bump must leave both alone. That is only safe if the container
can never need a file outside the closure: these tests pin the closure to serving code, prove every
shipped module imports with everything else blocked, and check the fingerprint the deploy gates
compare.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from flash.serving.app import modal_sources
from flash.serving.app.modal_sources import (
    ClosureError,
    closure,
    fingerprint,
    git_reader,
    working_tree_reader,
)

ROOT = Path(__file__).resolve().parents[2]
READ = working_tree_reader(ROOT)

# Training, control-plane and CLI code: a change there must not redeploy the GPU engines. A serving
# import that reaches one of these fails here; cut the edge with a dependency-free leaf module (as
# flash/core/checkpoint_ref.py and flash/core/tool_calling.py do) rather than widening this.
TRAINING_ONLY = (
    "flash/engine/",
    "flash/runner/",
    "flash/providers/",
    "flash/envs/",
    "flash/schema/",
    "flash/server/",
    "flash/custom/",
    "flash/client/",
    "flash/cost/",
    "flash/cli/commands/",
    "flash/core/catalog.py",
    "flash/core/spec.py",
    "flash/serving/vm/",
    "flash/serving/src/engine/inkling.py",
    "flash/serving/lambda_cloud/inkling_runtime.py",
)


def test_closure_covers_the_engine_and_excludes_training_code() -> None:
    shipped = closure(READ)
    for required in (
        "flash/__init__.py",
        "flash/serving/app/modal_app.py",
        "flash/serving/app/modal_engine.py",
        "flash/serving/app/modal_sources.py",
        "flash/serving/src/engine/lora_engine.py",
        "flash/serving/src/engine/snapshot.py",
        # imported lazily inside an engine method
        "flash/serving/src/stream_channel/engine.py",
    ):
        assert required in shipped, required
    leaked = [path for path in shipped if path.startswith(TRAINING_ONLY)]
    assert not leaked, f"the serving Modal image would ship and redeploy on: {leaked}"


def test_every_shipped_module_imports_without_the_rest_of_flash() -> None:
    """Run each closure module with every other flash module blocked, as in the container.

    A module the static closure missed (a runtime-built import name, say) raises here instead of
    as a ModuleNotFoundError on a GPU after the deploy.
    """
    script = textwrap.dedent(
        """
        import importlib, json, sys
        from pathlib import Path

        sys.path.insert(0, sys.argv[1])
        from flash.serving.app.modal_sources import closure, working_tree_reader

        shipped = closure(working_tree_reader(Path(sys.argv[1])))
        modules = {p.removesuffix(".py").removesuffix("/__init__").replace("/", ".") for p in shipped}
        for name in [n for n in sys.modules if n == "flash" or n.startswith("flash.")]:
            del sys.modules[name]

        class Block:
            def find_spec(self, name, path=None, target=None):
                if (name == "flash" or name.startswith("flash.")) and name not in modules:
                    raise ImportError(f"NOT SHIPPED: {name}")

        sys.meta_path.insert(0, Block())
        blocked = {}
        for module in sorted(modules):
            try:
                importlib.import_module(module)
            except Exception as exc:
                # Third-party packages (vLLM) live only in the image; flash ones must be shipped.
                if "NOT SHIPPED" in str(exc):
                    blocked[module] = str(exc)
        print(json.dumps(blocked))
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script, str(ROOT)],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        check=True,
    )
    assert result.stdout.strip().splitlines()[-1] == "{}", result.stdout + result.stderr


def test_the_modal_mount_ships_exactly_the_closure() -> None:
    pytest.importorskip("modal")
    from modal.mount import _Mount

    mount = _Mount._from_local_python_packages("flash", ignore=modal_sources.mount_ignore(ROOT))
    files = {
        str(remote).removeprefix("/root/")
        for entry in mount._entries
        for proxy in entry._proxy_entries()
        for _local, remote in proxy.get_files_to_upload()
    }
    assert files == set(closure(READ))


def _overlay(changes: dict[str, str | None]):
    def read(path: str) -> str | None:
        return changes[path] if path in changes else READ(path)

    return read


def test_training_changes_and_version_bumps_keep_the_fingerprint() -> None:
    base = fingerprint(READ)
    pyproject = READ("pyproject.toml")
    assert pyproject is not None
    version_line = next(line for line in pyproject.splitlines() if line.startswith("version = "))
    bumped = pyproject.replace(version_line, 'version = "999.0.0"')
    train_file = "flash/engine/worker/train/core/rollout/modes.py"
    assert READ(train_file) is not None
    for changes in (
        {train_file: READ(train_file) + "\n# training-only change\n"},
        {"pyproject.toml": bumped},
        {"uv.lock": "changed"},
        {"flash/serving/vm/new_router_module.py": "VALUE = 1\n"},
    ):
        assert fingerprint(_overlay(changes)) == base, changes


@pytest.mark.parametrize(
    "path",
    [
        "flash/serving/src/engine/lora_engine.py",
        "flash/serving/app/modal_app.py",
        "flash/content/thinking.py",
        "flash/serving/app/modal_sources.py",
        "docker/patch_vllm_moe_lora.py",
    ],
)
def test_engine_and_image_changes_move_the_fingerprint(path: str) -> None:
    assert fingerprint(_overlay({path: (READ(path) or "") + "\n# change\n"})) != fingerprint(READ)


def test_image_dependency_and_workflow_changes_move_the_fingerprint() -> None:
    pyproject = READ("pyproject.toml")
    assert pyproject is not None
    changed = pyproject.replace('"serve-runtime" = [', '"serve-runtime" = [\n    "example==1",', 1)
    if changed == pyproject:
        changed = pyproject.replace("serve-runtime = [", 'serve-runtime = [\n    "example==1",', 1)
    assert changed != pyproject
    assert fingerprint(_overlay({"pyproject.toml": changed})) != fingerprint(READ)

    workflow = ".github/workflows/deploy-modal.yml"
    base = fingerprint(READ, [workflow])
    edited = _overlay({workflow: (READ(workflow) or "") + "\n# edit\n"})
    assert fingerprint(edited, [workflow]) != base


def test_closure_refuses_imports_it_cannot_follow() -> None:
    entry = "flash/serving/app/modal_app.py"
    dynamic = (READ(entry) or "") + "\nimportlib.import_module(name)\n"
    with pytest.raises(ClosureError, match="runtime import"):
        closure(_overlay({entry: dynamic}))
    missing = (READ(entry) or "") + "\nimport flash.serving.does_not_exist\n"
    with pytest.raises(ClosureError, match="cannot resolve"):
        closure(_overlay({entry: missing}))


def test_string_targets_are_followed_but_prose_is_not() -> None:
    files = {
        "flash/__init__.py": "",
        "flash/a.py": 'EXT = "flash.b.Worker"\nMESSAGE = "see flash.c for details"\n',
        "flash/b.py": "class Worker: ...\n",
        "flash/c.py": "",
    }
    assert closure(files.get, "flash.a") == ("flash/__init__.py", "flash/a.py", "flash/b.py")


def test_cli_compares_two_revisions(tmp_path: Path, capsys) -> None:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=tmp_path, check=True, capture_output=True, text=True
        ).stdout.strip()

    git("init", "-q")
    git("config", "user.email", "test@example.invalid")
    git("config", "user.name", "test")
    for path in (*closure(READ), "pyproject.toml", "docker/patch_vllm_moe_lora.py"):
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(READ(path) or "")
    git("add", "-A")
    git("commit", "-qm", "base")
    base = git("rev-parse", "HEAD")
    (tmp_path / "flash/engine/worker").mkdir(parents=True)
    (tmp_path / "flash/engine/worker/train.py").write_text("STEP = 1\n")
    git("add", "-A")
    git("commit", "-qm", "training")
    training = git("rev-parse", "HEAD")
    lora = tmp_path / "flash/serving/src/engine/lora_engine.py"
    lora.write_text(lora.read_text() + "\n# engine change\n")
    git("commit", "-qam", "engine")
    engine = git("rev-parse", "HEAD")

    assert fingerprint(git_reader(tmp_path, base)) == fingerprint(git_reader(tmp_path, training))
    assert fingerprint(git_reader(tmp_path, training)) != fingerprint(git_reader(tmp_path, engine))
    assert fingerprint(git_reader(tmp_path, engine)) == fingerprint(working_tree_reader(tmp_path))

    def cli(*args: str) -> str:
        assert modal_sources.main(list(args), root=tmp_path) == 0
        return capsys.readouterr().out.strip()

    assert cli(base, training) == "unchanged"
    assert cli(base, engine) == "changed"
    assert modal_sources.main([base], root=tmp_path) == 2

    # The gate runs the file with the runner's bare python3 before installing anything.
    bare = subprocess.run(
        [sys.executable, "-I", "flash/serving/app/modal_sources.py", base, training],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert bare.stdout.strip() == "unchanged"
    # A revision whose closure cannot be determined fails, and the gate then redeploys.
    (tmp_path / "flash/serving/app/modal_app.py").write_text("import flash.serving.gone\n")
    git("commit", "-qam", "broken")
    broken = subprocess.run(
        [sys.executable, "-I", "flash/serving/app/modal_sources.py", base, "HEAD"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert broken.returncode != 0
    assert "unchanged" not in broken.stdout
