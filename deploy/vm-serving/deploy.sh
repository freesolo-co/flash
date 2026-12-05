#!/bin/bash
# Deploy one serving-host environment on the cpu-services VM at an exact pushed commit.
#
# Installed as /usr/local/bin/flash-serving-deploy (root). The workflow's deploy key may run only
# this, as an SSH forced command: `<main|dev> <40-hex sha> <deployment id>` in SSH_ORIGINAL_COMMAND.
# It fetches that commit's source from GitHub (the repository Lambda workers boot from), builds
# the image, records the release identity in /etc/flash-serving/<env>.env and recreates the
# container, then waits until /healthz reports the new identity.
set -euo pipefail
umask 077

args="${SSH_ORIGINAL_COMMAND:-$*}"
read -r env sha deployment extra <<<"$args"
[[ -z "${extra:-}" ]] || { echo "usage: <main|dev> <sha> <deployment-id>" >&2; exit 2; }
[[ "$env" == main || "$env" == dev ]] || { echo "bad environment" >&2; exit 2; }
[[ "$sha" =~ ^[0-9a-f]{40}$ ]] || { echo "bad commit" >&2; exit 2; }
[[ "$deployment" =~ ^[A-Za-z0-9._-]{1,64}$ ]] || { echo "bad deployment id" >&2; exit 2; }

port=$([[ "$env" == main ]] && echo 8100 || echo 8101)
env_file="/etc/flash-serving/$env.env"
src="/var/lib/flash-serving/src/$sha"
exec 9>"/run/flash-serving-deploy-$env.lock"
flock 9  # one deploy per environment at a time

if [[ ! -f "$src/.complete" ]]; then
    rm -rf "$src"
    mkdir -p "$src"
    curl -fsSL --retry 5 "https://github.com/freesolo-co/flash/archive/$sha.tar.gz" \
        | tar -xz --strip-components=1 -C "$src"
    touch "$src/.complete"
fi
docker build -q -f "$src/deploy/vm-serving/Dockerfile" -t "flash-serving:$env" "$src" >/dev/null

for key in FREESOLO_DEPLOYMENT_SHA FREESOLO_DEPLOYMENT_ID; do
    grep -q "^$key=" "$env_file" || echo "$key=" >>"$env_file"
done
sed -i -e "s/^FREESOLO_DEPLOYMENT_SHA=.*/FREESOLO_DEPLOYMENT_SHA=$sha/" \
    -e "s/^FREESOLO_DEPLOYMENT_ID=.*/FREESOLO_DEPLOYMENT_ID=$deployment/" "$env_file"
docker compose -f "$src/deploy/vm-serving/docker-compose.yml" up -d --no-build "serving-$env"

for _ in $(seq 1 90); do
    health="$(curl -fsS -m 5 "http://127.0.0.1:$port/healthz" 2>/dev/null || true)"
    if grep -q "\"deployment_sha\":\"$sha\"" <<<"$health" \
        && grep -q "\"deployment_id\":\"$deployment\"" <<<"$health"; then
        echo "serving-$env live at $sha ($deployment)"
        # Keep the last five source trees.
        ls -1dt /var/lib/flash-serving/src/*/ | tail -n +6 | xargs -r rm -rf
        exit 0
    fi
    sleep 2
done
echo "serving-$env did not report $sha/$deployment within 180 s" >&2
exit 1
