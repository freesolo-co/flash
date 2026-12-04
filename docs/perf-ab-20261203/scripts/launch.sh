#!/bin/bash
# launch.sh label spec flags  -> appends "label<TAB>run_id<TAB>spec<TAB>flags" to ledger.tsv
label=$1; spec=$2; flags=$3
out=$(FLASH_AB_FLAGS="$flags" ./fab train --background specs/$spec.toml 2>&1)
id=$(echo "$out" | grep -oE "flash-[0-9]+-[0-9a-f]{8}" | head -1)
[ -z "$id" ] && { echo "FAILED $label: $(echo "$out" | tail -2)"; exit 1; }
printf "%s\t%s\t%s\t%s\n" "$label" "$id" "$spec" "$flags" >> ledger.tsv
echo "$label $id"
