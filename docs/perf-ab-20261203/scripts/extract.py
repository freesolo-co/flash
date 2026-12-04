"""usage: extract.py FLASHCMD run_id [label]  -> one JSON line summarizing a run for A/B tables."""
import json, re, statistics, subprocess, sys
cmd, rid = sys.argv[1], sys.argv[2]
label = sys.argv[3] if len(sys.argv) > 3 else ""
st = json.loads(subprocess.run([cmd, "runs", "status", rid], capture_output=True, text=True).stdout)
log = subprocess.run([cmd, "runs", "log", rid], capture_output=True, text=True).stdout
hb = st.get("last_heartbeat") or {}
tt = hb.get("training_timing") or {}
steps = [float(x) for x in re.findall(r"timing_s/step:([0-9.]+)", log)]
peak = re.findall(r"mem=([0-9.]+)GB/([0-9.]+)GB", log)
mfu = [float(x) for x in re.findall(r"train/mfu:([0-9.]+)", log)]
alloc = [float(x) for x in re.findall(r"perf/max_memory_allocated_gb:([0-9.]+)", log)]
step_ts = {}
for m in re.finditer(r'"stage": "sft_step", "ts": ([0-9.]+), [^\n]*?"step": (\d+), "loss"', log):
    step_ts.setdefault(int(m.group(2)), float(m.group(1)))
ks = sorted(step_ts)
sft_dt = [step_ts[b] - step_ts[a] for a, b in zip(ks, ks[1:]) if b == a + 1]
out = {
    "label": label, "run": rid, "state": st["state"], "model": st["spec"]["model"].split("/")[-1],
    "algo": st["spec"]["algorithm"], "cost_usd": round(st.get("cost_usd") or 0, 4),
    "est_usd": st.get("estimated_cost_usd"),
    "wall_min": round(((st.get("finished_at") or st["updated_at"]) - st["created_at"]) / 60, 1),
    "attempts": {k: v for k, v in (hb.get("billable_by_attempt") or {}).items()},
    "gpu": (hb.get("gpu") or {}).get("device_name"),
    "billable_train_s": tt.get("billable_train_s"),
    "worker_to_first_update_s": tt.get("worker_to_first_update_s"),
    "phases": tt.get("longest_phase_s"),
    "n_steps_logged": len(steps),
    "first_step_s": steps[0] if steps else None,
    "median_step_s_after_first": round(statistics.median(steps[1:]), 2) if len(steps) > 1 else None,
    "peak_mem_gb": max((float(a) for a, _ in peak), default=None),
    "rewards": [round(m.get("reward"), 4) for m in hb.get("metrics_last") or [] if m.get("reward") is not None],
    "losses": [round(m.get("loss"), 4) for m in hb.get("metrics_last") or [] if m.get("loss") is not None],
    "ab_lines": sorted(set(re.findall(r"\[ab-flags\][^\n]{0,160}", log)))[:6],
    "sft_median_mfu": round(statistics.median(mfu), 4) if mfu else None,
    "sft_max_alloc_gb": max(alloc) if alloc else None,
    "sft_median_step_s": round(statistics.median(sft_dt), 3) if sft_dt else None,
    "error": (st.get("error") or "")[:300],
}
print(json.dumps(out))
