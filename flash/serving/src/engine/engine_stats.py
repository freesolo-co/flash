"""Latest vLLM scheduler stats for ``/health``: KV-cache use, queue, prefix cache, preemptions.

vLLM stats stay off for its default loggers (``settings.DISABLE_LOG_STATS``: no periodic log
line, no Prometheus endpoint is served). ``EngineStats`` is passed to
``AsyncLLMEngine.from_engine_args(stat_loggers=[stats.factory])`` instead, which turns on
vLLM's per-step stat collection and hands each step's ``SchedulerStats`` / ``IterationStats``
to ``record`` in this process's event loop. It is duck-typed to vLLM's ``StatLoggerBase``
(record / log / log_engine_initialized), so this module never imports vLLM.

Fields (``snapshot``):
- ``running`` / ``waiting``: the engine scheduler's running and waiting requests;
- ``kv_cache_usage``: fraction of KV-cache blocks in use, now and the max over the last
  ``PEAK_WINDOW_SECONDS``;
- ``prefix_cache_queries`` / ``prefix_cache_hits``: cumulative prompt tokens looked up in and
  found in the prefix cache since boot (``prefix_cache_hit_rate`` = hits / queries);
- ``preemptions``: cumulative requests preempted for KV space since boot;
- ``running_loras`` / ``waiting_loras``: distinct adapters among running / waiting requests.
"""

import time

PEAK_WINDOW_SECONDS = 120  # the watchdog probes every 120 s


class EngineStats:
    def __init__(self, *, clock=time.monotonic):
        self._clock = clock
        self.steps = 0
        self.running = 0
        self.waiting = 0
        self.kv_cache_usage = 0.0
        self._kv_peaks = {}  # whole second -> max kv_cache_usage recorded in it
        self.prefix_cache_queries = 0
        self.prefix_cache_hits = 0
        self.preemptions = 0
        self.running_loras = 0
        self.waiting_loras = 0

    def factory(self, vllm_config=None, engine_index=0):
        """vLLM's per-engine stat logger factory: every engine index records into this one."""
        return self

    def record(self, scheduler_stats, iteration_stats, mm_cache_stats=None, engine_idx=0):
        if iteration_stats is not None:
            self.preemptions += int(getattr(iteration_stats, "num_preempted_reqs", 0) or 0)
        if scheduler_stats is None:
            return
        self.steps += 1
        self.running = int(getattr(scheduler_stats, "num_running_reqs", 0) or 0)
        self.waiting = int(getattr(scheduler_stats, "num_waiting_reqs", 0) or 0)
        self.kv_cache_usage = float(getattr(scheduler_stats, "kv_cache_usage", 0.0) or 0.0)
        second = int(self._clock())
        self._kv_peaks[second] = max(self._kv_peaks.get(second, 0.0), self.kv_cache_usage)
        if len(self._kv_peaks) > 2 * PEAK_WINDOW_SECONDS:
            self._prune(second)
        prefix = getattr(scheduler_stats, "prefix_cache_stats", None)
        if prefix is not None:
            self.prefix_cache_queries += int(getattr(prefix, "queries", 0) or 0)
            self.prefix_cache_hits += int(getattr(prefix, "hits", 0) or 0)
        self.running_loras = len(getattr(scheduler_stats, "running_lora_adapters", None) or {})
        self.waiting_loras = len(getattr(scheduler_stats, "waiting_lora_adapters", None) or {})

    def _prune(self, now):
        for second in [s for s in self._kv_peaks if s <= now - PEAK_WINDOW_SECONDS]:
            del self._kv_peaks[second]

    def snapshot(self):
        now = int(self._clock())
        self._prune(now)
        queries = self.prefix_cache_queries
        return {
            "steps": self.steps,
            "running": self.running,
            "waiting": self.waiting,
            "kv_cache_usage": round(self.kv_cache_usage, 4),
            "kv_cache_usage_max": round(max(self._kv_peaks.values(), default=0.0), 4),
            "kv_cache_usage_window_seconds": PEAK_WINDOW_SECONDS,
            "prefix_cache_queries": queries,
            "prefix_cache_hits": self.prefix_cache_hits,
            "prefix_cache_hit_rate": round(self.prefix_cache_hits / queries, 4)
            if queries
            else None,
            "preemptions": self.preemptions,
            "running_loras": self.running_loras,
            "waiting_loras": self.waiting_loras,
        }

    # The rest of vLLM's StatLoggerBase interface: nothing to log.
    def log(self):
        return None

    def log_engine_initialized(self):
        return None

    def record_sleep_state(self, is_awake, level):
        return None
