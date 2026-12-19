# Single-GPU training and serving checks

These scripts run on an existing worker. They do not provision a machine, change serving defaults or send requests to a live endpoint. Run training and serving on separate, idle, single-GPU workers. Use the Flash training stack (Torch 2.10, NumPy, pandas and PyArrow) for training and the serving stack (vLLM 0.23.0) for serving. Use a full checkout with the reference commit available, or prepare these reference files locally before transferring the benchmark:

```sh
ref=$(mktemp -d)
git show 95bef359:flash/custom/backend.py > "$ref/backend.py"
git show 95bef359:flash/engine/worker/train/sft/child/dataset.py > "$ref/dataset.py"
git show 95bef359:flash/serving/src/engine/generation.py > "$ref/generation.py"
```

Each replay checks the reference file digest. Run the commands from the repository root. For an untimed offline check, append `--cpu-smoke` to each Python command. The vLLM smoke check validates synthetic prompts, not model execution.

## Training

```sh
python -m scripts.benchmark_gdn_packing
python -m scripts.bench_spot_train --reference "$ref/backend.py"
python -m scripts.bench_spot_sft --reference "$ref/dataset.py" --length 4096
```

The first test isolates packed sequence IDs. The second compares scoring and gradient computation on fixed decoder weights, including sparse answer positions and dense top-k. The third shuffles generated Parquet rows and measures serial batch preparation, host-to-device transfer and a small causal forward/backward pass. Neither decoder benchmark advances an optimizer. Report these separately from [end-to-end GRPO results](grpo-benchmarks.md).

## Serving

```sh
python -m scripts.bench_spot_serve_stream --reference "$ref/generation.py"
python -m scripts.bench_spot_serve --model Qwen/Qwen3.5-9B-Base --arm baseline
python -m scripts.bench_spot_serve --model Qwen/Qwen3.5-9B-Base --arm candidate
```

The stream replay measures synthetic logits, device-to-host transfer and host-side stream processing separately. It is not model throughput. The last two commands start independent offline vLLM engines with prefix caching off and on, respectively. They require the pinned public weights or permission to download them. Compare only matching GPU, revision, seed, batch size and prompt hashes. Check completion hashes and actual cache hits before interpreting throughput. Repeat with reversed arm order to control for warm caches. A shared-prefix gain alone does not justify a serving default change.
