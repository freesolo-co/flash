"""vLLM scheduler stats kept for /health (engine_stats.EngineStats)."""

from types import SimpleNamespace

from flash.serving.src.engine import engine_stats
from flash.serving.src.engine.engine_stats import EngineStats


def _scheduler(running=0, waiting=0, kv=0.0, queries=0, hits=0, loras=(), waiting_loras=()):
    # The vLLM 0.23 SchedulerStats / PrefixCacheStats fields EngineStats reads.
    return SimpleNamespace(
        num_running_reqs=running,
        num_waiting_reqs=waiting,
        kv_cache_usage=kv,
        prefix_cache_stats=SimpleNamespace(queries=queries, hits=hits),
        running_lora_adapters=dict.fromkeys(loras, 1),
        waiting_lora_adapters=dict.fromkeys(waiting_loras, 1),
    )


def test_snapshot_before_any_step_is_empty():
    snap = EngineStats().snapshot()
    assert snap["steps"] == 0
    assert snap["kv_cache_usage"] == snap["kv_cache_usage_max"] == 0.0
    assert snap["prefix_cache_hit_rate"] is None
    assert snap["preemptions"] == 0


def test_record_keeps_latest_gauges_and_cumulative_counters():
    now = [1000.0]
    stats = EngineStats(clock=lambda: now[0])
    assert stats.factory(object(), 0) is stats  # vLLM's per-engine factory signature
    stats.record(_scheduler(5, 2, 0.30, 1000, 400, ["a", "b"], ["c"]), None)
    stats.record(_scheduler(7, 0, 0.55, 500, 500, ["a"]), SimpleNamespace(num_preempted_reqs=2))
    stats.record(None, SimpleNamespace(num_preempted_reqs=1))  # iteration-only update
    snap = stats.snapshot()
    assert snap["steps"] == 2
    assert (snap["running"], snap["waiting"]) == (7, 0)
    assert snap["kv_cache_usage"] == 0.55
    assert snap["kv_cache_usage_max"] == 0.55
    assert (snap["prefix_cache_queries"], snap["prefix_cache_hits"]) == (1500, 900)
    assert snap["prefix_cache_hit_rate"] == 0.6
    assert snap["preemptions"] == 3
    assert (snap["running_loras"], snap["waiting_loras"]) == (1, 0)


def test_kv_peak_covers_only_the_recent_window():
    now = [1000.0]
    stats = EngineStats(clock=lambda: now[0])
    stats.record(_scheduler(kv=0.95), None)
    now[0] += 30
    stats.record(_scheduler(kv=0.20), None)
    assert stats.snapshot()["kv_cache_usage_max"] == 0.95
    now[0] += engine_stats.PEAK_WINDOW_SECONDS
    stats.record(_scheduler(kv=0.10), None)
    snap = stats.snapshot()
    assert snap["kv_cache_usage_max"] == 0.10  # the 0.95 spike aged out
    assert snap["kv_cache_usage_window_seconds"] == engine_stats.PEAK_WINDOW_SECONDS


def test_peak_buckets_stay_bounded_on_a_long_lived_engine():
    now = [0.0]
    stats = EngineStats(clock=lambda: now[0])
    for _ in range(10 * engine_stats.PEAK_WINDOW_SECONDS):
        now[0] += 1
        stats.record(_scheduler(kv=0.5), None)
    assert len(stats._kv_peaks) <= 2 * engine_stats.PEAK_WINDOW_SECONDS + 1


def test_the_rest_of_the_vllm_logger_interface_is_a_no_op():
    stats = EngineStats()
    assert stats.log() is None
    assert stats.log_engine_initialized() is None
    assert stats.record_sleep_state(1, 0) is None
