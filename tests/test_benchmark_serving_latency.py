"""Deterministic stream timing without provisioning a serving GPU."""

import asyncio
import sys
from types import SimpleNamespace

import pytest

from scripts import benchmark_serving_latency as benchmark


@pytest.mark.parametrize("failed", [False, True])
def test_fixed_window_counts_bursts_across_warmup_and_drain(monkeypatch, failed):
    clock = SimpleNamespace(now=0)
    monkeypatch.setattr(benchmark, "time", SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=dict))
    # Measurement interval [2, 6). The warmup request contributes a burst of three,
    # the second contributes two, and the duplicate cumulative event contributes none.
    streams = iter([[(1, 1), (2, 4)], [(3, 2), (5, 2), (6, 3), (7, 4)]])

    async def generate(*args, **kwargs):
        for when, total in next(streams):
            clock.now = when
            yield SimpleNamespace(
                outputs=[SimpleNamespace(token_ids=range(total))],
                finished=total == 4 and not (failed and when == 7),
            )

    engine = SimpleNamespace(engine=SimpleNamespace(generate=generate))
    result = asyncio.run(
        benchmark._closed_loop(engine, [([1], 4, None)], [], concurrency=1, seconds=4, warmup=2)
    )
    assert result["errors"] == int(failed)
    assert result["requests"] == int(not failed)
    assert result["steady_output_tps"] == round((3 if failed else 5) / 4, 1)
    assert result["output_tps"] == (0 if failed else 0.8)
