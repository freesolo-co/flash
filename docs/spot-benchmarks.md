# Single-GPU training and serving checks

These scripts run on an existing worker. They do not provision a machine, change serving defaults or send requests to a live endpoint. Run training and serving on separate, idle, single-GPU workers. Use the Flash training stack (Torch 2.10, NumPy, pandas and PyArrow) for training and the serving stack (vLLM 0.23.0) for serving. Use a full checkout with the reference commit available, or prepare these reference files locally before transferring the benchmark:

```sh
ref=$(mktemp -d)
git show 95bef359:flash/custom/backend.py > "$ref/backend.py"
git show 95bef359:flash/engine/worker/train/sft/child/dataset.py > "$ref/dataset.py"
git show 95bef359:flash/serving/src/engine/generation.py > "$ref/generation.py"
```

Each reference replay checks the source digest. Run commands from the repository root. The decoder, packing, stream and vLLM benchmarks accept `--cpu-smoke` for offline checks; the comparison command requires real reports. A vLLM smoke check validates synthetic prompts and requested settings, not model execution.

## Train an adapter and serve it

Select a single catalog model with `--model`. `scripts/bench_spot_models.py` pins the original BF16 weights, not the hosted FP8 engine. Prestage the complete pinned public snapshot in the local Hugging Face cache. Validate it with `snapshot_download(model, revision=REVISIONS[model], local_files_only=True)` in the target image before starting. Hub releases can reject a partial snapshot even if only metadata files such as `LICENSE` are missing. Use fresh output directories, one GPU per process, the full training image for custom training and the Flash serving image for inference (including its MoE fixes). The 35B MoE uses an H200, up to eight sequences and 4,096 batched tokens. This test uses text only and one rank-8 adapter. It does not exercise a production router or the separate native serving backend.

```sh
model=Qwen/Qwen3.5-9B-Base
export PYTHONHASHSEED=42
python -m scripts.bench_spot_custom --model "$model" --reference "$ref/backend.py" --output reference
python -m scripts.bench_spot_custom --model "$model" --initial reference/initial --output current
python -m scripts.bench_spot_custom --model "$model" --initial reference/initial --reference "$ref/backend.py" --output repeat
python -m scripts.compare_spot_custom reference/report.json current/report.json --control repeat/report.json
```

Run each arm in a fresh process on the same hardware. The first arm saves `initial`; all three restore that trusted local checkpoint, including optimizer and Torch RNG state, before warmup. One optimizer step warms the runtime, followed by six timed sparse-answer updates. The benchmark saves `final`, performs a control update and verifies that reloading `final` restores the trained scores. The control update and checkpoint I/O are outside the measured training window. This exercises the custom optimizer, not the built-in SFT or GRPO recipes.

The comparison checks distinct run IDs, the shared state digest, tokenized examples, initial trainable weights, warm-up and measured losses and gradient norms, final parameter and adapter digests, held-out log probabilities and generated IDs. Without an independent reference repeat the report is descriptive only. With a repeat, `speedup` requires exact parity and at least 5% higher throughput than the faster reference, with a gain larger than the relative spread between the two references. This screens candidates for further testing, not release. Repeat in reversed order and across seeds before drawing conclusions.

For inference, use the **same** `current/final/adapter` and `current/final/metadata.json` for both arms. No optimizer state is needed. Use a clean process per arm:

```sh
python -m scripts.bench_spot_serve --model "$model" --checkpoint current/final --arm baseline > off.json
python -m scripts.bench_spot_serve --model "$model" --checkpoint current/final --arm candidate > on.json
python -m scripts.compare_spot_serve off.json on.json --max-slowdown-pct 10
```

The reports identify the adapter by configuration and weight digests, not by a local directory name. Serving compares prefix caching off versus on, not different trained adapters. Timings include synchronous vLLM prefill and decode; model load and cache priming are excluded.

## Compare Flash streaming implementations

```sh
python -m scripts.bench_spot_stream_e2e --reference "$ref/generation.py" --model "$model" --tokens 128 --repeats 4 > stream.json
```

This runs both versions of `stream_generate` against one local async vLLM engine with prefix caching off. It uses the original pinned model without adapters, HTTP or routing. At concurrency 1 and 8 it discards one warm-up pair, then alternates which implementation runs first. Time to first token starts at batch submission and ends at the first token-bearing ready event. Throughput includes generation and Flash stream consumption. Both arms ignore EOS for fixed output length. A mismatch in prompt IDs, generated IDs, text, usage or completion status invalidates the result. For each concurrency, divide total output tokens by total elapsed seconds per arm; keep this comparison separate from the adapter cache experiment.

## Built-in worker runs

Use a fresh Flash training container on an existing single-GPU Spot worker for **each** invocation. Override the managed bootstrap command. Mount the checkout read-only, with its root as the working directory and on `PYTHONPATH`. Mount the complete Hugging Face cache separately, including blobs and snapshot symlink targets. Use a preinstalled `FLASH_VERL_PYTHON`, loopback-only networking and a new empty, disk-backed `/tmp` mount sized for local checkpoints. Do not mount credentials, a checkpoint handoff or a precreated `/tmp/benchmark` subdirectory. If using ephemeral storage, copy results to a separate persistent output mount before the container exits.

These runs call the SFT and GRPO entry points directly without remote submissions or external rewards. CPU smoke uses catalog sizing. GPU runs additionally read the pinned snapshot's config, weight index and safetensors headers, validate the shape against the catalog and repeat admission with exact revision geometry. Missing shards or mismatched geometry stop the run before training.

```sh
python -m scripts.bench_spot_worker --model Qwen/Qwen3.5-9B-Base --algorithm sft --gpu H100
# In a separate, clean container:
python -m scripts.bench_spot_worker --model Qwen/Qwen3.5-9B-Base --algorithm grpo --gpu H100
```

For offline recipe and VRAM checks only, append `--cpu-smoke`. Omit `--gpu` in that mode to inspect the estimate without requiring it to fit a particular card. The benchmark uses eight synthetic examples and four steps by default: one example per SFT update or two prompts with four completions each for synchronous GRPO. This measures a short text workload, not task quality. Copy `/tmp/benchmark` out before discarding the container. Compare matched GRPO directories with `python -m scripts.benchmark_grpo baseline/ candidate/ --warmup 1`. For an implementation A/B, use the same harness and pins with each runtime checkout and identical GPU/stack versions. Do not compare different models as if they were two arms of the same workload.

## Training components

```sh
python -m scripts.benchmark_gdn_packing
python -m scripts.bench_spot_train --reference "$ref/backend.py"
python -m scripts.bench_spot_sft --reference "$ref/dataset.py" --length 4096
```

The first test isolates packed sequence IDs. The second compares scoring and gradient computation on fixed decoder weights, including sparse answer positions and dense top-k. The third shuffles generated Parquet rows and measures serial batch preparation, host-to-device transfer and a small causal forward/backward pass. Neither decoder benchmark advances an optimizer. Report these separately from [end-to-end GRPO results](grpo-benchmarks.md).

## Serving

```sh
python -m scripts.bench_spot_serve_stream --reference "$ref/generation.py"
python -m scripts.bench_spot_serve --model Qwen/Qwen3.5-9B-Base --arm baseline > baseline.json
python -m scripts.bench_spot_serve --model Qwen/Qwen3.5-9B-Base --arm candidate > candidate.json
python -m scripts.compare_spot_serve baseline.json candidate.json --max-slowdown-pct 10
```

The stream replay measures synthetic logits, device-to-host transfer and host-side stream processing separately. It is not model throughput. The next two commands start independent offline vLLM engines with prefix caching off and on, respectively. They require the pinned public weights or permission to download them. Repeat with reversed arm order to control for warm caches. A shared-prefix gain alone does not justify a serving default change.

The offline comparison regenerates the expected prompt hashes and validates the full case matrix, GPU, runtime, engine settings, token counts and cache telemetry. Rates use total generated tokens divided by total measured seconds per case, excluding warm-up. The command exits 2 for incomparable data and 1 for a completion digest mismatch or a slowdown above the optional limit in any case. Mismatched samples are numbered from 1 and the affected case has no speedup claim. A digest mismatch calls for output inspection, not an assumption about quality.
