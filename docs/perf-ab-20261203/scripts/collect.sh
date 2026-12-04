#!/bin/bash
# extract every finished ledger run not yet in results.jsonl
touch results.jsonl
while IFS=$'\t' read label id spec flags; do
  grep -q "\"$id\"" results.jsonl && continue
  st=$(./fab runs status $id 2>/dev/null | python3 -c "import json,sys;print(json.load(sys.stdin)['state'])" 2>/dev/null)
  case "$st" in done|failed|cancelled) python3 extract.py ./fab $id $label >> results.jsonl;; esac
done < ledger.tsv
