"""Modal GPU memory snapshots: vLLM 0.23 wake fix (runs in EngineCore) and restore probation."""

import asyncio
import os
import time
from typing import Any

WORKER_EXTENSION = "flash.serving.src.engine.snapshot.SnapshotWorkerExtension"

INPUT_DEADLINE_SECONDS = 120.0
PROGRESS_DEADLINE_SECONDS = 90.0
PROBE_TIMEOUT_SECONDS = 30.0
PROBATION_SECONDS = 900.0
POLL_SECONDS = 5.0


def _flat(caches: Any):
    for entry in caches:
        if isinstance(entry, (list, tuple)):
            yield from _flat(entry)
        elif entry is not None:
            yield entry


class SnapshotWorkerExtension:
    """vLLM worker mixin (method names must not shadow the worker's).

    vLLM 0.23 ``wake_up`` -> ``init_fp8_kv_scales`` calls ``.zero_()`` on each ``kv_caches`` entry,
    but Qwen3.5's GDN layers hold a list per layer, so every FP8 wake failed. Run it on a flat view.
    """

    def flash_hybrid_kv_wake(self) -> None:
        runner = self.model_runner
        original = runner.init_fp8_kv_scales

        def init_fp8_kv_scales() -> None:
            nested = runner.kv_caches
            runner.kv_caches = list(_flat(nested))
            try:
                original()
            finally:
                runner.kv_caches = nested

        runner.init_fp8_kv_scales = init_fp8_kv_scales


def _remove_container(engine: Any, reason: str) -> None:
    print(
        f"serving: restored {engine.base_model} replica failed probation ({reason}); "
        "exiting so a fresh container takes its work",
        flush=True,
    )
    try:
        from modal.experimental import stop_fetching_inputs

        stop_fetching_inputs()
    finally:
        os._exit(1)


async def watch_restored_replica(engine: Any, *, clock=time.monotonic, sleep=asyncio.sleep) -> str:
    """Probation until a restored replica finishes its first generation.

    A bench restore once passed the wake proof, then held its request for ~2 min. Exit so Modal
    starts a fresh container if no input arrives, or if an in-flight generation takes no scheduler
    step and a one-token probe also hangs (adapter downloads take no steps either).
    """
    started = clock()
    progress_mark: tuple[int, float] | None = None  # (engine steps, when last seen to change)
    while True:
        await sleep(POLL_SECONDS)
        now = clock()
        if engine._replica_generations_finished:
            return "passed"
        if now - started >= PROBATION_SECONDS:
            return "expired"
        if not engine._replica_inputs_seen:
            if now - started >= INPUT_DEADLINE_SECONDS:
                _remove_container(engine, f"no input arrived within {INPUT_DEADLINE_SECONDS:.0f}s")
                return "removed"
            continue
        if engine._replica_in_flight_requests <= 0:
            progress_mark = None
            continue
        steps = engine.engine_stats.steps
        if progress_mark is None or progress_mark[0] != steps:
            progress_mark = (steps, now)
            continue
        if now - progress_mark[1] < PROGRESS_DEADLINE_SECONDS:
            continue
        try:
            async with asyncio.timeout(PROBE_TIMEOUT_SECONDS):
                await engine._prove_generation()
        except Exception:
            _remove_container(engine, f"no engine progress for {PROGRESS_DEADLINE_SECONDS:.0f}s")
            return "removed"
        progress_mark = (engine.engine_stats.steps, clock())
