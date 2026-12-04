"""T1 offline replay: Spot class choice, current vs job-cost ranking + needed-VRAM filter."""
import os, json
from types import SimpleNamespace
from flash.providers.core import allocator as A
import flash.providers.nebius.config as _nc, flash.providers.nebius.provider as _np
_nc.configured = lambda: True
_np.configured = lambda: True  # offline replay: no Nebius calls are made by allocate()
from flash.providers.nebius.pricing import SPOT_GPUS, interchangeable, shape_price
from flash.providers.core.base import get_gpu_info
from flash.providers.core.sharding import combined_vram_gb

MODELS = ["Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B", "Qwen/Qwen3.8-27B", "Qwen/Qwen3.6-35B-A3B"]
rows = []
for model in MODELS:
    for algo in ("sft", "grpo"):
        rec = {"model": model.split("/")[1], "algo": algo}
        for arm, env in (("current", "0"), ("job_cost", "1")):
            os.environ["FLASH_AB_SPOT_STEP_COST"] = env
            try:
                a = A.allocate(model, algo, provider="spot")
            except Exception as e:
                rec[arm] = f"ERR {type(e).__name__}: {str(e)[:80]}"
                continue
            rec[f"{arm}_plan"] = f"{a.gpu_count}x{a.gpu}"
            rec["need_gb"] = getattr(a, "min_vram_gb", None)
        os.environ["FLASH_AB_SPOT_STEP_COST"] = "0"
        try:
            a = A.allocate(model, algo, provider="spot")
        except Exception:
            rows.append(rec); continue
        count = a.gpu_count
        need = A.required_vram_gb(model, algo)
        old_set = interchangeable(a.gpu, count) or (a.gpu,)
        new_set = tuple(n for n, s in SPOT_GPUS.items() if count in s.counts and combined_vram_gb(get_gpu_info(n).vram_gb, count) >= need)
        ranker = A._step_cost_ranker(model, algo, None, False)
        def per_k(name):
            c = SimpleNamespace(gpu=name, gpu_count=count, provider="spot",
                                hourly_usd=float(shape_price(name, count)) / count,
                                total_hourly_usd=float(shape_price(name, count)))
            try:
                return round(1000 * ranker(c), 2)
            except Exception:
                return None
        costs = {n: per_k(n) for n in SPOT_GPUS}
        rec["need_gb"] = need
        rec["old_set"] = old_set; rec["new_set"] = new_set
        rec["usd_per_1k_steps"] = costs
        old_c = [costs[n] for n in old_set if costs.get(n)]
        new_c = [costs[n] for n in new_set if costs.get(n)]
        rec["old_best"], rec["old_worst"] = (min(old_c), max(old_c)) if old_c else (None, None)
        rec["new_best"] = min(new_c) if new_c else None
        rows.append(rec)
print(json.dumps(rows, indent=1, default=str))
