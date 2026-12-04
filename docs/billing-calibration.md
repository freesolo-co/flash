# Training billing and estimator calibration

## What a training run is charged

SFT and GRPO runs are charged for **metered training GPU time**:

```
charge = billable_train_seconds / 3600 × rate-card $/hr for the rented card × rented cards
```

- **Meter start:** the start of the attempt's first optimizer update (`FLASH_TRAINING_PHASE
  first_update started`, observed by the worker parent).
- **Meter stop:** the moment the trainer child exits (SFT child; GRPO verl), before the checkpoint
  watcher or required-save validation drains any pending adapter publication or upload.
- **Never billed:** queueing and provisioning, container boot, model download, data loading,
  capability checks, trainer/model/vLLM initialization, and final adapter export/publication.
- **Billed:** every optimizer update, including the first one (graph capture and warm-up happen
  inside it), plus checkpoint saves taken during training.
- **Before the first update:** the worker reports an explicit `billable_train_s = 0`, so a run
  cancelled during trainer/model initialization bills $0 rather than looking like a legacy worker.
- **Retries and Spot resumes:** `record_heartbeat` keeps one record per attempt,
  `billable_by_attempt = {attempt: {"s": seconds, "shape": "provider|gpu|cards"}}`:
  - `s` is the attempt's **highest** observed meter. Heartbeats can publish out of order, so a stale
    smaller sample never lowers it.
  - `shape` is stamped only while the live provider handle belongs to that same attempt, so a late
    sample from a replaced attempt never borrows the replacement's shape.
  - The final attempt is raised to its frozen terminal meter. Every heartbeat counts, including the
    first one observed.
- **Attempts on different shapes:** each attempt bills its seconds at its own shape's rate and card
  count. An OOM retry on a larger card or count, or a Spot resume on another class, never reprices
  earlier attempts at the final rental. An attempt whose shape was never observed bills at the
  final rental.
- **Cancellation:** the same per-attempt record, with the latest heartbeat's meter for the live
  attempt.
- **Spot:** the Spot tariff recorded on the run at submission (`submitted_spot_rates`; currently H100 $1.20/hr, H200 $3.20/hr; older runs use the legacy $2.00/$2.50 table), so a rate change never reprices a run.
- **Legacy workers** that report no meter keep the previous quote-based pricing.
- **Custom runs** are unchanged. They were already metered on session time, which starts after
  the backend loads the model and ends at session close or cancel. Session time includes time the
  GPU sits reserved while the client script prepares data or waits for rewards.

The quote shown by `flash train --cost` is the **estimate** of that charge. It is no longer the
amount billed. It has two figures; see [Expected charge vs cap](#expected-charge-vs-cap).

## Why

An audit of 1,469 single-attempt, on-demand, completed production runs compared the charged
quote with measured training-only time. Charges were **2.27×** the training-only cost ($7,596
charged vs $3,343 of measured training). Individual runs were charged anywhere from 0.6× to 4×
their real training cost.

## Estimator calibration

The time model (`flash/cost/analytical.py`) is fit to the metered window. Constants come from
two sources: historical production runs (relative least squares, 20% holdout) and live
calibration runs with exact first-update → loop-exit timing. Wherever the two disagree, the live
runs decide, because historical "actual" values include unobservable queue time.

| term | before | after |
|---|---|---|
| SFT effective MFU (vs `effective_train_tflops`) | 0.25 | 0.85; **0.96 since 2026-12-03** |
| SFT attention term (× mean example tokens / 32768) | — | 2.0; **1.77 since 2026-12-03** |
| SFT per-step floor | 0.8 s | 0.10 s; **0.32 s since 2026-12-03** |
| SFT first update (one-time) | — | 250 s + 5 s × active params (B); **78 s + 0.5 s/B since 2026-12-03** |
| MoE SFT MFU (total params) | 0.10 | 0.45 |
| Image SFT fixed image-batch work (multimodal profiles only) | — | 0.41 s/micro-batch |
| GRPO step floor | 62.7 s + 0.805 s/completion | 3.5 s + 0.466 s/completion |
| GRPO decode / update MFU | 0.12 / 0.35 | 0.25 / 0.72 |
| GRPO first update (one-time) | — | 60 s + 6 s × active params (B); **105 s + 6 s/B since 2026-12-03** |

### Historical runs (1,469 completed, on-demand, single attempt)

| estimate ÷ actual | median | mean abs error | within ±20% |
|---|---|---|---|
| before | 2.28 | 124% | 12% |
| after | ~1.0 | 22% | 58% |

### Live calibration runs (exact timing)

Live runs cover Qwen3.5-0.8B, 4B, 9B, 9B-Base and Qwen3.6-35B-A3B on 1× H100, 1× H200 and
2× H100. They include 16-, 64- and 256-completion GRPO rollouts and 300–800-step SFT.

| | n | median | mean abs error | within ±20% |
|---|---|---|---|---|
| SFT | 29 | 0.97 | 11% | 83% |
| GRPO | 21 | 0.99 | 11% | 81% |

What the quote still cannot know:
- **GRPO realized completion length.** The quote prices with `max_completion_tokens`. A 2,048-token
  cap trained faster than a 512-token cap when the model stopped early.
- **Per-architecture efficiency.** Qwen3.5-4B runs ~0.8–0.9× its estimate, which suggests it is
  less efficient per FLOP than 0.8B or 9B.

- **A100 SXM** measured ~0.68× its spec-peak estimate for both SFT (0.69) and GRPO (0.67). Its
  training throughput is capped at the measured **162 TFLOPS** (catalog 264), which brings A100 SFT to
  1.00. Three live A100 GRPO arms (16, 64 and 128 completions) ran a uniform ~0.78 of estimate, so
  A100 also carries a measured whole-step GRPO scale of **1.28** (`GRPO_CARD_STEP_SCALE`). That
  brings them to 0.90 / 0.93 / 1.03. The cap also changes dollars-per-step placement: unconstrained 9B GRPO now lands
  on **RTX Pro 6000**, which live runs confirm is cheaper per job ($0.214 vs $0.324 on A100 for the
  same run; RTX Pro measured 0.94 for SFT and 1.21 for GRPO).
- **L40S** is **not** capped. It measured slow for SFT (0.59; its catalog 362 TFLOPS is the sparse
  figure) but fast for GRPO (1.47, faster than H100), which a single throughput number cannot
  represent.

- **B200** measured 1.12–1.24, faster than estimated. The existing policy deliberately caps B200 at
  H200-class training throughput ("never cheaper or faster than H200"), so this over-estimate is
  intentional and left in place.
- **Covered with no extra term needed:** thinking-mode SFT (1.00), 12k context (0.97–1.05), 9B-Base
  vs instruct (within 5% of each other for both SFT and GRPO), 2× H100 for SFT and GRPO, and H200.
- **LoRA rank** has no measurable effect on this workload. One live rank-128 run took 1.64× its
  rank-16 twin, but its repeat (0.97) and a rank-64 run (1.00) matched rank 16. The slow run was a
  one-off outlier, so no rank term was added.
- **Image SFT** (MiniWoB screenshots; gated on the profile's `architecture_mode == "multimodal"`,
  not on exact-unpacked packing, which text-only models that cannot pack also use) was
  under-estimated at 0.63 (n=46). A
  per-example vision-encoding term (0.41 s/example) brings it to ~1.00. Three live 600-step MiniWoB
  image runs measured 0.97 / 1.20 / 1.14. Identical repeats spread 816–1,006 s. Each spent
  900–1,100 s in setup (image loading and model download), which the meter excludes.
  Every one of those runs trained one example per update. Image rows now pack like text rows
  (same gdn boundary-reset contract), so the term is charged per executed micro-batch
  (`ceil(batch / micro_batch)` per update, micro-batch at most 4) instead of per example: it is
  not vision-encoder FLOPs (a MiniWoB screenshot is ~3 ms of tower compute on an H100) but the
  fixed cost of one image forward/backward. A batch-1 quote is unchanged. **Not yet measured on
  a packed image run** — refit this term once live batched image SFT runs complete.
- **Run-to-run noise.** Identical repeats differed by 9% (GRPO 0.8B and 9B, SFT 9B) and 23% (short
  SFT 0.8B). No estimate can beat that.

The charge is metered, so these limits affect only the estimate, never the amount billed.

### What metering changes in practice

Per-run charged vs. actual training cost before this change (live runs):

| run | charged (quote) | actual training | ratio |
|---|---|---|---|
| SFT 9B 800 steps | $5.40 | $2.03 | 2.66× |
| SFT 35B-A3B (MoE) | $11.17 | $3.28 | 3.41× |
| GRPO 0.8B | $0.81 | $0.24 | 3.41× |
| SFT 0.8B | $0.30 | $0.42 | 0.72× (under) |
| GRPO 9B on 2× H100 | $3.34 | $3.97 | 0.84× (under) |
| SFT 9B cancelled at step 150/1500 | $1.02 | $0.66 | 1.55× |

## Expected charge vs cap

A quote carries two numbers:

| field | meaning | used for |
|---|---|---|
| `estimated_cost_usd` (`CostEstimate.total_usd`) | **cap**: the worst case (every GRPO completion at `max_completion_tokens`, pessimistic first update, the costliest Spot class) | affordability precheck, legacy quote-share and custom-session pricing. Unchanged |
| `expected_cost_usd` (`CostEstimate.expected_usd`) | **expected**: the typical metered charge, never above the cap | display only (`flash train --cost`, live-run cost) |

The expected figure (`flash/cost/expected.py`) is the same model with the worst-case terms replaced
by values fitted to the 2026-12-03 perf A/B baseline arms (metered window, exact phase timings):

| term | cap | expected | evidence |
|---|---|---|---|
| SFT first update (one-time) | 250 s + 5 s/B | 85 s | measured first update minus one step: 76–94 s, no size trend |
| SFT per-step floor | 0.10 s | 1.0 s | 9B/4B steps ran 1.2–1.6 s above the FLOPs term |
| MoE SFT compute | MFU 0.45 on total params | × 0.45 | 35B-A3B H200 ran 0.43× the cap's term |
| GRPO token work per step | `max_completion_tokens` | × 0.62 | 4B/9B/27B at a 384-token cap |
| Spot rate | costliest class | planned class's tariff | settlement bills the class rented |

Measured runs (dollars; expected/cap on the rented shape):

| run | rented | old quote = cap | expected | actual |
|---|---|---|---|---|
| SFT 9B 40 steps | H100 | $0.53 | $0.31 | $0.330–0.347 |
| SFT 4B 40 steps | H100 | $0.41 | $0.22 | $0.264 |
| SFT 35B-A3B 15 steps | H200 | $0.83 | $0.32 | $0.315 |
| SFT 9B 40 steps | L40S | $0.32 | $0.20 | $0.366 |
| SFT 4B 40 steps | L40S | $0.24 | $0.14 | $0.262 |
| GRPO 9B 15 steps | H100 | $5.94 | $3.76 | $3.236–3.254 |
| GRPO 4B 15 steps | H100 | $5.21 | $3.29 | $3.676 |
| GRPO 27B 10 steps | B200 | $8.54 | $5.50 | $6.357 |
| GRPO 9B 3 steps | H100 | $1.30 | $0.87 | $0.870–0.928 |
| GRPO 9B 12 steps (prod) | RTX Pro 6000 | $4.37 recorded ($4.65 reconstructed) | $2.94 | $0.842 |

Known limits:
- **L40S SFT** runs ~2.7× slower than its throughput figure, so both numbers under-run it (the cap
  by up to 13%) until that figure is corrected.
- **Short-answer GRPO** (the prod 9B run above: 64 s steps where the A/B ran 169 s on a faster card)
  still reads ~3.5× high. The fraction is fitted, not a sampled completion length: the control
  plane cannot run the environment to measure one.
- The SFT per-step floor is bounded by a single 800-step run (~2 s/step total); long runs clamp to
  the cap.

## Expected charge refit 2026-12-04

The A/B baseline arms above ran the old training code. The shipped code (SFT and RL token budgets,
rollout log-probs reused as `old_log_prob`) is faster, so the expected terms were refit on it:
33 live runs on the dev plane running this branch (Qwen3.5-0.8B-Base, 4B, 9B-Base, Qwen3.8-27B,
Qwen3.6-35B-A3B; SFT, GRPO and custom; Modal and Spot), plus the A/B arms that ran shipped flags.
Only single-attempt runs are scored (a Spot replacement repeats setup the expected figure does not
model). The cap is unchanged and still bounds every run.

| term | before | refit | evidence |
|---|---|---|---|
| SFT first update | 85 s | 72 s | median of 10 runs, 60–101 s, no size or provider trend |
| SFT per-step floor | 1.0 s | 0.49 s | 288-step 9B runs read 1.6–2.0× at 1.0 s once rows pack per forward |
| MoE SFT compute | × 0.45 | × 0.52 | 35B-A3B realized 0.50 (A/B, ~23k tokens/step, token budget 1 as shipped) and 0.53 (dev, ~2k tokens/step, budget 4) |
| GRPO step | 0.62 × capped step | 2.88 s + 0.223 s/active B + 0.159 s/completion + 0.216 × token work | log-prob reuse removed most of the cap's 0.466 s/completion floor, so one fraction could not fit 16–512 completions |
| GRPO first update | cap's 60 s + 6 s/B | 90 s + 1.5 s/active B | measured 83–151 s |
| Custom session | none (cap = `max_wall_seconds`) | 110 s + 1 s/B fixed; 5 s/step + 0.21 s/B above 9B (+ MoE step overhead) | 9 DPO sessions, 30 steps |

Expected / metered seconds:

| method | runs | before | after |
|---|---|---|---|
| SFT (dev) | 10 | median 1.29, mean abs error 38% | median 0.94, 13% (27B reads 0.80–0.88) |
| SFT (A/B shipped flags) | 4 | — | 0.78–1.03 |
| GRPO (dev) | 8 | median 1.38, 50% | median 0.94, 12% (leave-one-out 19%) |
| GRPO (A/B shipped flags) | 5 | — | 0.72–1.00 |
| Custom (dev) | 9 | cap alone 4.5–15× | median 0.97, 10% (35B-A3B 0.65) |

`tests/test_cost_expected.py` (`BRANCH_MEASURED`, `CUSTOM_MEASURED`) replays every run above offline:
each must land within ±40%, the median within ±10%.

Re-checked on e224b3a3 (11 runs): dense GRPO and SFT step times unchanged within noise (median +3%). 35B-A3B GRPO ran 15% slower (870 s vs 755 s) because MoE no longer reuses rollout log-probs; it reads 0.87 and replaces the older run in the tests.

Not covered: L40S SFT (the planner no longer picks it for SFT); GRPO on 0.8B-Base and 4B Modal
(those runs failed with ZeroLearningSignal); 35B-A3B GRPO on Spot (needs 183 GB); 35B custom on
Modal (cancelled). The custom figure assumes a light controller with one `forward_backward` +
`optim_step` per step; a heavier local script bills its own wait time.

## Refit 2026-12-03 (Spot and Modal)

Data: every completed, single-attempt, metered SFT/GRPO production run from 2026-11-14 to
2026-12-03 (4,298 runs; 139 multi-attempt runs excluded). Each run was re-estimated on the shape it
actually rented (`estimate_cost(cfg, allocation=<rented provider/class/count>)`) and compared with
its metered `billable_by_attempt` seconds. Spot is Mithril before 2026-12-02 and Nebius after.
Modal had only 3 metered runs in the window (research traffic is Spot-only).

The one-time first update was the stale term. The meter starts at the first optimizer update, so it
is billed, and the quote priced it at 250 s + 5 s/B (≈299 s for 9B). Measured: SFT 9B median 82 s
(n=3,257), 0.8B 89 s (n=121), flat since mid-November, and 56–61 s on Modal L40S. GRPO 9B median
160 s (n=886).

Lowering the first update alone exposed the SFT per-step floor: two live 450-step runs on a tiny
dataset (61k tokens) then quoted 0.47-0.55x, because each step really costs ~0.4 s beyond its
token FLOPs. A joint fit of steady seconds = floor x steps + scale x (token FLOPs + attention) on
the production runs (environment holdout) gives floor 0.32 s/step and scale 0.887, applied as SFT
MFU 0.85 -> 0.96 and attention coefficient 2.0 -> 1.77 (holdout MAPE 21% -> 17%).

| estimate ÷ metered | n | before median | before MAPE / ±20% | after median | after MAPE / ±20% |
|---|---|---|---|---|---|
| Spot SFT (all) | 3,409 | 1.21 | 36% / 43% | 1.02 | 14% / 80% |
| Spot SFT H100 | 2,731 | 1.22 | 36% / 42% | 1.03 | 12% / 83% |
| Spot SFT H200 | 671 | 1.11 | 33% / 49% | 0.97 | 18% / 68% |
| Nebius SFT | 30 | 1.42 | — | 1.11 | 19% / 67% |
| Spot GRPO (all) | 886 | 0.64 | 65% / 17% | 0.67 | 65% / 17% |

Live arms (9B-Base, `testv10/manual/unit-conversion`, class picked by Flash):

| run | provider / card | metered s | before | after |
|---|---|---|---|---|
| SFT 450 steps | Spot H200 | 246 | 1.43 | 0.95 |
| SFT 450 steps | Modal L40S | 297 | 1.20 | 0.80 |
| GRPO 30 steps, 64 completions × 384 | Modal RTX Pro 6000 | 397 | 4.20 | 4.31 |
| GRPO 30 steps, 64 completions × 384 | Spot RTX Pro 6000 | 456 | 3.65 | 3.75 |

Both GRPO arms (and 10 Nebius RTX Pro 6000 production runs at 2.3×) over-quote: the environment's
completions stop far below the 384-token cap. Spot and Modal agree with each other on the same card.

GRPO was **not** refit. A four-term production fit (floor, per-completion, per-token decode latency,
batched FLOPs) did not beat the current model on an environment holdout (MAPE 76% → 88%). Metered
GRPO time is dominated by each environment's reward latency and realized completion length, neither
of which a quote can see: H200 GRPO runs are mostly long agentic research environments (median
0.51), and one people-search environment on Nebius runs 2–3× faster than quoted because its
completions stop far below `max_completion_tokens`.

Setup is never billed on either provider: the quote's `total_usd` is training seconds only, and the
metered charge starts at the first optimizer update.

## Re-running the calibration

1. Collect `flash runs status --json` for completed runs.
2. For each run, actual training seconds = final heartbeat ts − (worker start +
   `worker_to_first_update_s` − `longest_phase_s.first_update`) − `longest_phase_s.publication`.
   For a metered worker, read `training_timing.billable_train_s` directly.
3. Rebuild each run's `RunConfig` from its spec and `workload_profile`, then compare
   `estimate_cost(cfg).train_seconds` with the actual.
