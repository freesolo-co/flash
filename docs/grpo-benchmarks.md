# Flash GRPO benchmarks

Compare completed runs offline. `scripts/benchmark_grpo.py` reads local files only; it does not submit jobs, rent GPUs or change rollout policy. For each arm, put the **runner's** `metrics.json` (includes `allocated_gpu` and `allocated_gpu_count`) and the same attempt's full worker `step_metrics.jsonl` in one directory. The heartbeat is a rolling sample, not a replacement for the journal.

```sh
python scripts/benchmark_grpo.py baseline/
python scripts/benchmark_grpo.py baseline/ candidate/ --warmup 1 > comparison.json
python scripts/benchmark_grpo.py baseline/ candidate/ --max-slowdown-pct 10
```

The last command exits 1 on a mean step-time regression over the specified percentage. Invalid or unmatched evidence exits 2. The limit is a screening threshold, not a statistical confidence bound. Keep the report alongside the worker commit, image digest, environment package and input snapshot for each arm. The report hashes the recipe rather than printing private settings.

## Paired workload set

Use a fixed Qwen3.5-9B-Base revision, one GPU per run and identical adapter initialization within each pair. The cap is per generation, not a limit on an entire tool trajectory.

| Workload | GPU | Prompts × group | Cap | Steps | Signal to inspect |
| --- | --- | --- | ---: | ---: | --- |
| Short single-turn math | H100 | 16 × 8 | 1024 | 24 | Generation vs actor time |
| Long single-turn decisions | H100 | 16 × 8 | 1536 | 30 | Generation tail, reward, mean response length |
| Multi-turn tool dialogue | H200 | 4 × 4 | 512 | 30 | Weight synchronization, p95 step time |
| Multi-turn browser interaction | H200 | 8 × 8 | 256 | 30 | Reference pass, actor time, task success |

For each workload, alternate baseline and candidate order across at least three matched seeds. Change one factor at a time. Pin the data, reward service, GPU model and count, training recipe, checkpoint cadence and scheduler unless testing that scheduler. Use `--vary-rollout-mode` only for a deliberate scheduler comparison: it excludes `train.rollout_mode` from matching, not other recipe fields. A missing override does not prove which automatic scheduler ran. Verify resolved runtime settings independently.

## Reading a comparison

- Warmup excludes the first step by default. Both journals must cover steps 1 through the final optimizer step without gaps, duplicates or a resume. Keep checkpoint steps. `train_wall_s` covers the full training loop, not just measured steps.
- `mean_step_speedup` is baseline mean seconds divided by candidate mean seconds. Values above 1 are faster. P95 uses nearest rank. Phase summaries include only recorded samples; absent phases are `null`.
- `mean_step_delta_s` and `phase_mean_delta_s` are candidate minus baseline, so a positive delta means a slowdown. Phase deltas require timings on every measured step in both arms. Compare `gen` with `update_weights` and `update_actor` to spot savings offset by weight transfer or training. Overlapping work means phase times need not add up to step time.
- `gen_sample` and `gen_finalize` are **inside** `gen`. Do not add them to it. `gen_sample` measures the trainer's sampling window, including replay polling and any wait for scored rollouts. `gen_finalize` measures `on_sample_end`: aborting unfinished requests in APRIL, sleeping replicas, and stopping any active rollout profiler. Neither isolates CUDA execution. Missing timings in older journals remain `null`.
- `response_tokens_per_step_second` uses the sum of observed mean response lengths times generations per step, divided by summed step seconds. It measures response work per training second, not raw GPU decode speed. Multi-turn lengths can include tool context.
- Compare skipped updates, response lengths, mean training reward, peak memory and held-out task scores before accepting a speedup. Different skipped-update counts invalidate a pair; `null` means an older journal did not report them. A timing gate alone cannot establish quality parity.

## Single-turn reward bridge

```sh
python -m scripts.benchmark_reward_bridge --repeats 8 > reward-bridge.json
```

Run from a checkout with the script's pinned reference commit available locally. This compares two loopback `/score` servers using the same HTTP client, worker pool and deterministic scorer. The script verifies the reference files by digest, discards a warmup pair, alternates order and checks each response against its request. `elapsed_ms` starts at first submission; `tail_ms` starts when the client has queued the last request, not when it reaches the server. Inspect `samples[].batches` for differences in grouping, especially near the grace deadline.

A full pool of blocked handlers cannot accept more scores. A synchronous generation can also flush once all its remaining scores have arrived. An asynchronous partial batch is the negative control: with free handlers and no known generation boundary it should still wait for the grace period. These measurements exclude generation, training and real environment work. They do not establish an end-to-end speedup. In a worker journal, `timing_s/gen` includes replay sampling and end-of-sampling work such as putting replicas to sleep; it is not decode time alone.

## Packed GDN microbenchmark

From the checkout on a CUDA worker with the training stack installed:

```sh
python -m pytest tests/test_verl_child_plugins.py -k packed_gdn
python -m scripts.benchmark_gdn_packing > gdn-packing.json
```

The benchmark checks exact sequence IDs, warms both implementations, and alternates their order across repetitions. It reports synchronized wall time and CUDA event intervals for short, long and ragged packs of 16,384 tokens each. Event intervals can include idle time. This isolates ID expansion, not the model forward or total training time. `--cpu-smoke` checks parity without producing timing results.
