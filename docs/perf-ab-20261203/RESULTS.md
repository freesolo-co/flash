# Flash training perf A/B — 2026-12-03

Ten experiments from the training audit, run for real where possible. Code is on branch
`ab/perf-experiments-20261203`; every change is opt-in and off by default (unset = `main` behaviour).

- **Per-run worker flags:** `FLASH_AB_FLAGS`, declared as an `[environment] secret`.
- **Control-plane switches:** `FLASH_AB_*` env vars on the plane.

## Setup

- **Self-hosted plane:**
  - `FLASH_STANDALONE=1` on this branch, against a personal Modal workspace (Modal on-demand prices).
  - Artifacts in Azure container `freesoloenvs/flash-ab-20261203`.
- **Environments:** private repo `DavidBShan/flash-ab-envs-20261203`, built from GSM8K (MIT).
  - SFT: 4 problems with worked solutions per row, ~600–1000 tokens, 1,200 rows.
  - GRPO: single problems; reward 1 iff the final integer is correct.
- **Run lengths:** SFT 40 steps, LoRA r32. GRPO 15 steps (27B: 10), `max_completion_tokens=384`, `max_context_tokens=1024`.
- **Metric:** median seconds per step after the first.
  - SFT: from heartbeat timestamps.
  - GRPO: from `timing_s/step`.
- **Noise:**
  - Identical 9B GRPO baselines differ by 1%.
  - Identical 9B SFT baselines differ by 5%.
  - 4B SFT host-to-host spread reached about 15%, across three arms with an identical effective config.
- **Spend:** $51.94 metered on the self-hosted plane (31 runs, 10.6 GPU-h), plus $1.35 on prod (T2). The unmetered cold
  starts come on top of that.
- **Raw data:** `data/`. Scripts: `scripts/`. Specs: `specs/`.

## Results

| # | Change | How tested | Result | Verdict |
|---|---|---|---|---|
| T1 | Spot ranks by $/step + filters on *needed* VRAM (`FLASH_AB_SPOT_STEP_COST`, `FLASH_AB_SPOT_NEED_FILTER`) | Real allocator replay + Flash cost model (`data/t1_result.json`) | Today's plan → cheapest fitting class: 4B/9B/27B SFT **−43% $/step** (RTX Pro 6000 → H100); 9B GRPO −5%; 27B GRPO / 35B SFT unchanged. Live: 9B SFT spot needed 31 GB and landed on B200/H200 | **Ship** |
| T2 | Spot vs Modal on-demand | Same jobs on prod Flash | 9B SFT: $0.173/8.4 min → **$0.090** /22.1 min. 9B GRPO: $0.842/28.3 min → **$0.242** /39.7 min. Both spot runs lost attempt 0 to preemption; no weight cache on spot (+80 s per attempt) | Default to spot with Modal fallback **only if** turnaround is acceptable; fix T1 + spot weight cache first |
| T3 | RL token budget ×4 (`rl_tok=4`) | GRPO A/B | Step time 9B **−20%**, 4B **−48%** | **Ship** (memory-aware sizing) |
| T4 | Rollout KV sized for full batch (`rl_kv_full`) | GRPO A/B | 9B −15%; 4B −6% (noise); 27B **0%** (memory cap already binds; identical 142.9 GB) | Ship for ≤9B only; low value |
| T5 | SFT token budget ×4 (`sft_tok=4`) / checkpointing ladder (`sft_gc_ladder`) | SFT A/B, 4B/9B/35B, 9B repeated | `sft_tok=4`: 9B **−20–24%** (repeated: 3.31 s, 3.29 s vs 4.13–4.34 s); 35B-A3B **−51%** (7.71 → 3.75 s, run $0.315 → $0.222). Identical loss. Ladder: 9B 3.96 s then 5.51 s, so no reliable gain | **Ship `sft_tok`**; drop ladder |
| T6 | Stall retries stay on same shape, capped (`FLASH_AB_STALL_SAME_SHAPE`) | Real retry state machine replay | Deterministic hang on 9B SFT: 5 attempts L40S→A100→RTX Pro→H200→B200, **$12.05**, ~2.9 h → 2 attempts, **$2.83**, ~70 min | **Ship** |
| T7 | L40S throughput for SFT | 9B and 4B pinned L40S vs H100 | 9B: 11.72 vs 4.13–4.34 s/step (2.7× slower) → **+49% $/step** on L40S. 4B: 7.85 vs 2.4–2.8 s → **+54%**. Allocator picks L40S by default for both | **Fix the L40S throughput figure** (it's off by ~2.7×, not 1.7×) |
| T8 | GRPO base-weight CPU prefetch (`FLASH_AB_PREFETCH_GRPO`) | Cold-cache volume per arm | GPU download 76 s → 0.3 s; whole run within noise ($0.87 vs $0.93). Only matters on cache miss | Low priority |
| T9 | Drop zero-signal GRPO groups (`rl_skip_zero_var`) | GRPO A/B | 9B step **−17%**. Logged reward is over surviving groups only, so training quality is **not** measured here | Needs a held-out eval before shipping |
| T10 | Reuse rollout log-probs (`rl_bypass_oldlp`, verl bypass mode) | GRPO A/B | 9B step **−16%**; reward tracks baselines (0.929 vs 0.925/0.932) | **Ship** after a longer run |
| — | All four RL flags | GRPO A/B | Run cost 9B **−32%** ($3.24 → $2.20), 4B **−50%** ($3.68 → $1.82), 27B **−57%** ($6.36 → $2.74) | Peak 78.6/80 GB on 9B H100, so it needs a memory guard |

## Other findings

- **Quota errors kill runs.** A Modal GPU-quota error (`ResourceExhaustedError`) is a terminal `unreconciled_create` failure
  rather than a requeue (4 of 31 submissions). It costs nothing, but runs fail spuriously under load.
- **GRPO startup dominates short runs.** Launch → first completed step took ~13 min, mostly trainer initialization
  (270–400 s) and the first update (150–270 s). That's a bigger target than weight download (T8).
- **Cost quotes are too high.** Quotes were 3–18× above actual charges (e.g. 9B GRPO quote $4.37, actual $0.84).
