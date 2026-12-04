"""usage: wait_runs.py FLASHCMD id... ; prints one line per run as it reaches a terminal state."""
import json, subprocess, sys, time
cmd, ids = sys.argv[1], sys.argv[2:]
pending = set(ids)
while pending:
    for rid in sorted(pending):
        try:
            out = subprocess.run([cmd, "runs", "status", rid], capture_output=True, text=True, timeout=60).stdout
            st = json.loads(out)["state"]
        except Exception:
            continue
        if st in ("done", "failed", "cancelled", "deployed"):
            print(rid, st, flush=True); pending.discard(rid)
    time.sleep(60)
