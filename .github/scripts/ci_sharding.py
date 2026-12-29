"""partition collected tests by whole file without changing pytest discovery."""

from __future__ import annotations

from collections.abc import Iterable

import pytest

# slow-file weights come from offline junit timings; unmeasured files still participate.
FILE_SECONDS = {
    "tests/serving/test_lambda_transport_pool.py": 6,
    "tests/serving/test_lambda_worker.py": 7,
    "tests/serving/test_modal_sources.py": 13,
    "tests/serving/test_stream_channel.py": 8,
    "tests/test_authenticated_redirects.py": 12,
    "tests/test_backend_common.py": 29,
    "tests/test_client.py": 31,
    "tests/test_custom_gpu_selection.py": 40,
    "tests/test_deployment_registration_cleanup.py": 9,
    "tests/test_fused_expert_warmstart.py": 26,
    "tests/test_grpo_checkpoint_durability.py": 17,
    "tests/test_grpo_zero_signal_repro.py": 46,
    "tests/test_nebius_weight_cache.py": 15,
    "tests/test_plane_lease.py": 8,
    "tests/test_rl_train.py": 24,
    "tests/test_server_api.py": 55,
    "tests/test_server_envs_coverage.py": 15,
    "tests/test_tool_call_exact_parsing.py": 12,
    "tests/test_training_startup_and_cancel_logs.py": 30,
    "tests/test_verifiers.py": 6,
}


def assign_files(paths: Iterable[str], count: int) -> dict[str, int]:
    loads = [0.0] * count
    assignments = {}
    for path in sorted(paths, key=lambda path: (-FILE_SECONDS.get(path, 1.0), path)):
        shard = min(range(count), key=lambda index: (loads[index], index))
        assignments[path] = shard
        loads[shard] += FILE_SECONDS.get(path, 1.0)
    return assignments


def pytest_addoption(parser):
    group = parser.getgroup("ci sharding")
    group.addoption("--ci-shard", type=int, default=None)
    group.addoption("--ci-shard-count", type=int, default=2)


def pytest_configure(config):
    shard = config.getoption("--ci-shard")
    count = config.getoption("--ci-shard-count")
    if shard is None or count < 1 or not 0 <= shard < count:
        raise pytest.UsageError("ci shard must satisfy 0 <= --ci-shard < --ci-shard-count")


@pytest.hookimpl(wrapper=True)
def pytest_collection_modifyitems(config, items):
    # partition after marker selection so every worker assigns the same eligible file set.
    result = yield
    count = config.getoption("--ci-shard-count")
    shard = config.getoption("--ci-shard")
    paths = {item.path.relative_to(config.rootpath).as_posix() for item in items}
    assignments = assign_files(paths, count)
    kept, removed = [], []
    for item in items:
        path = item.path.relative_to(config.rootpath).as_posix()
        (kept if assignments[path] == shard else removed).append(item)
    config.hook.pytest_deselected(items=removed)
    items[:] = kept
    return result
