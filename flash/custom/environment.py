"""Load a custom run's Freesolo environment in the local script: ``env = client.environment()``.

The same loader sft/grpo use (``flash.envs.loading``), at the revision the run pinned. A managed
environment is downloaded through the control plane, the only credential boundary users have.
Imported lazily so ``flash.custom`` keeps importing without site packages.
"""

from __future__ import annotations

import atexit
import shutil
import tempfile
from pathlib import Path
from typing import Any


def load(api: Any, environment: dict[str, Any] | None, **params: Any):
    """Return the run's ``FreesoloEnvironment``: ``dataset()``, ``prompt_messages(example)``
    and ``reward(completion, example)``. ``params`` override ``[environment.params]``."""
    from flash.envs.loading import loader
    from flash.envs.loading.pull import pull_environment_package_from_archive

    env_id = str((environment or {}).get("id") or "").strip()
    if not env_id:
        raise ValueError("this run has no [environment] id; add one to the run's TOML")
    merged = {**dict((environment or {}).get("params") or {}), **params}
    revision = str((environment or {}).get("revision") or "")
    if not loader.is_managed_environment_slug(env_id):
        return loader.load_freesolo_environment(env_id, revision or None, **merged)
    workdir = Path(tempfile.mkdtemp(prefix="flash-custom-environment-"))
    atexit.register(shutil.rmtree, workdir, ignore_errors=True)
    package = api.download_env_package(env_id, revision=revision)
    root = pull_environment_package_from_archive(package, workdir / "package")
    entrypoint = root / loader._DEFAULT_ENVIRONMENT_PATH
    # keep the canonical id (not the extracted path) so rewards and records name the environment.
    return loader._load_resolved_freesolo_environment(env_id, str(entrypoint), merged)
