#!/bin/bash
# Deploy one serving-host environment on the cpu-services VM at an exact pushed commit.
#
# Installed as /usr/local/bin/flash-serving-deploy (root). The workflow's deploy key may run only
# this, as an SSH forced command: `<main|dev> <40-hex sha> <deployment id>` in SSH_ORIGINAL_COMMAND.
# It fetches that commit's source from GitHub (the repository Lambda workers boot from), builds
# the image and records the release identity in /etc/flash-serving/<env>.env.
#
# Blue/green: each environment has two slots (docker-compose.yml), blue `serving-<env>` and green
# `serving-<env>-green`, both behind Caddy (serving.caddy, `lb_policy first`). The new release
# starts on the idle slot while the serving one keeps taking requests; once /healthz reports the
# new identity the old slot gets SIGTERM, which closes its port (Caddy sends new requests to the
# new slot), hands fleet control to the new process and lets it finish its in-flight requests for
# up to DRAIN_SECONDS before it exits. A deploy that finds the idle slot still draining waits for
# it, then kills it at the end of its budget.
set -euo pipefail
umask 077

DRAIN_SECONDS=900  # flash/serving/vm/control_lease.py DRAIN_SECONDS
KILL_AFTER=$((DRAIN_SECONDS + 60))  # uvicorn's graceful wait, then the app's own shutdown

args="${SSH_ORIGINAL_COMMAND:-$*}"
read -r env sha deployment extra <<<"$args"
[[ -z "${extra:-}" ]] || { echo "usage: <main|dev> <sha> <deployment-id>" >&2; exit 2; }
[[ "$env" == main || "$env" == dev ]] || { echo "bad environment" >&2; exit 2; }
[[ "$sha" =~ ^[0-9a-f]{40}$ ]] || { echo "bad commit" >&2; exit 2; }
[[ "$deployment" =~ ^[A-Za-z0-9._-]{1,64}$ ]] || { echo "bad deployment id" >&2; exit 2; }

blue_port=$([[ "$env" == main ]] && echo 8100 || echo 8101)
env_file="/etc/flash-serving/$env.env"
src="/var/lib/flash-serving/src/$sha"
state="/var/lib/flash-serving/deploy-$env"  # active slot; retiring "<container> <since>" lines
exec 9>"/run/flash-serving-deploy-$env.lock"
flock 9  # one deploy per environment at a time
mkdir -p "$state"
touch "$state/retiring"

if [[ ! -f "$src/.complete" ]]; then
    rm -rf "$src"
    mkdir -p "$src"
    curl -fsSL --retry 5 "https://github.com/freesolo-co/flash/archive/$sha.tar.gz" \
        | tar -xz --strip-components=1 -C "$src"
    touch "$src/.complete"
fi
compose=(docker compose -f "$src/deploy/vm-serving/docker-compose.yml")
docker build -q -f "$src/deploy/vm-serving/Dockerfile" -t "flash-serving:$env" "$src" >/dev/null

record_identity() {
    for key in FREESOLO_DEPLOYMENT_SHA FREESOLO_DEPLOYMENT_ID; do
        grep -q "^$key=" "$env_file" || echo "$key=" >>"$env_file"
    done
    sed -i -e "s/^FREESOLO_DEPLOYMENT_SHA=.*/FREESOLO_DEPLOYMENT_SHA=$sha/" \
        -e "s/^FREESOLO_DEPLOYMENT_ID=.*/FREESOLO_DEPLOYMENT_ID=$deployment/" "$env_file"
}

# A commit from before the green slot existed: recreate blue in place, as deploys used to.
if ! "${compose[@]}" config --services | grep -qx "serving-$env-green"; then
    # That image ignores the fleet control lease: no newer green slot may keep running beside it.
    # Stopping waits for green's drain (its in-flight requests), then blue takes over.
    green="$(docker ps --quiet --filter "label=com.docker.compose.project=flash-serving" \
        --filter "label=com.docker.compose.service=serving-$env-green")"
    if [[ -n "$green" ]]; then
        echo "stopping green ${green:0:12} before a pre-green release starts on blue"
        docker update --restart=no "$green" >/dev/null || true
        docker stop --timeout "$KILL_AFTER" "$green" >/dev/null || true
    fi
    record_identity
    "${compose[@]}" up -d --no-build "serving-$env"
    for _ in $(seq 1 90); do
        health="$(curl -fsS -m 5 "http://127.0.0.1:$blue_port/healthz" 2>/dev/null || true)"
        if grep -q "\"deployment_sha\":\"$sha\"" <<<"$health" \
            && grep -q "\"deployment_id\":\"$deployment\"" <<<"$health"; then
            echo blue >"$state/active"
            echo "serving-$env live at $sha ($deployment) on blue (in place)"
            exit 0
        fi
        sleep 2
    done
    echo "serving-$env did not report $sha/$deployment within 180 s" >&2
    exit 1
fi

service() { if [[ "$1" == blue ]]; then echo "serving-$env"; else echo "serving-$env-green"; fi; }
port() { if [[ "$1" == blue ]]; then echo "$blue_port"; else echo $((blue_port + 10)); fi; }
other() { if [[ "$1" == blue ]]; then echo green; else echo blue; fi; }
slot_id() { "${compose[@]}" ps --all --quiet "$(service "$1")" 2>/dev/null || true; }
running() { [[ -n "$1" && "$(docker inspect -f '{{.State.Status}}' "$1" 2>/dev/null)" == running ]]; }
retiring() { grep -q "^$1 " "$state/retiring"; }

# Two processes may share the state file only if both take the fleet control lease: an older
# image keeps its controller running while it drains, so it is stopped before the next one starts.
has_lease() {
    docker run --rm --pull never --network none --entrypoint python "$1" \
        -c 'import flash.serving.vm.control_lease' >/dev/null 2>&1
}

# SIGTERM with the restart policy cleared, so Docker does not revive it. The container exits by
# itself once its requests finish; a detached timer enforces the budget.
retire() {
    local id="$1"
    docker update --restart=no "$id" >/dev/null || true
    docker kill --signal SIGTERM "$id" >/dev/null || true
    printf '%s %s\n' "$id" "$(date +%s)" >>"$state/retiring"
    # 9>&-: the timer must not inherit (and hold) the deploy lock.
    setsid bash -c "sleep $KILL_AFTER; docker kill '$id'" </dev/null >/dev/null 2>&1 9>&- &
    echo "retiring ${id:0:12}; it drains for up to ${DRAIN_SECONDS}s"
}

# Wait for a slot that is still draining from an earlier deploy (requests still in flight).
wait_drained() {
    local id="$1" since now
    retiring "$id" || retire "$id"  # running untracked (interrupted deploy): retire it first
    since="$(awk -v id="$id" '$1 == id {print $2}' "$state/retiring" | tail -n 1)"
    echo "waiting for ${id:0:12} to finish draining"
    while running "$id"; do
        now="$(date +%s)"
        if (( now - since >= KILL_AFTER )); then
            docker kill "$id" >/dev/null 2>&1 || true
            echo "${id:0:12} still draining after ${KILL_AFTER}s; killed"
            break
        fi
        sleep 5
    done
}

# The serving slot: the recorded one while it runs and is not retiring, else any such slot.
active=""
recorded="$(cat "$state/active" 2>/dev/null || true)"
for slot in $recorded blue green; do
    id="$(slot_id "$slot")"
    if running "$id" && ! retiring "$id"; then
        active="$slot"
        break
    fi
done
idle="$(other "${active:-green}")"
old="$([[ -n "$active" ]] && slot_id "$active" || true)"
idle_id="$(slot_id "$idle")"
running "$idle_id" && wait_drained "$idle_id"

overlap=1
if [[ -n "$old" ]] && ! has_lease "$(docker inspect -f '{{.Image}}' "$old")"; then
    overlap=0
    echo "stopping ${old:0:12} before serving-$env starts on $idle (no fleet control lease)"
    docker update --restart=no "$old" >/dev/null || true
    docker stop --timeout 150 "$old" >/dev/null || true
fi

record_identity
"${compose[@]}" up -d --no-build --no-deps --force-recreate "$(service "$idle")"
new="$(slot_id "$idle")"

for _ in $(seq 1 90); do
    health="$(curl -fsS -m 5 "http://127.0.0.1:$(port "$idle")/healthz" 2>/dev/null || true)"
    if grep -q "\"deployment_sha\":\"$sha\"" <<<"$health" \
        && grep -q "\"deployment_id\":\"$deployment\"" <<<"$health"; then
        echo "$idle" >"$state/active"
        echo "serving-$env live at $sha ($deployment) on $idle"
        if [[ -n "$old" && "$overlap" == 1 ]]; then
            retire "$old"
        fi
        # Forget finished retirements; keep the last five source trees.
        while read -r rid rsince; do
            running "$rid" && printf '%s %s\n' "$rid" "$rsince"
        done <"$state/retiring" >"$state/retiring.tmp" || true
        mv "$state/retiring.tmp" "$state/retiring"
        ls -1dt /var/lib/flash-serving/src/*/ | tail -n +6 | xargs -r rm -rf
        exit 0
    fi
    sleep 2
done
echo "serving-$env did not report $sha/$deployment within 180 s" >&2
# Caddy may already have sent it requests: let it drain like any retired slot. The old slot keeps
# serving (and fleet control); one stopped for lack of the lease comes back.
[[ -n "$new" ]] && retire "$new"
if [[ -n "$old" && "$overlap" == 0 ]]; then
    docker update --restart=unless-stopped "$old" >/dev/null || true
    docker start "$old" >/dev/null || true
fi
exit 1
