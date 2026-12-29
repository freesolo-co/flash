"""Per-replica TLS and cloud-init; GPU machines never receive the Lambda API key."""

import base64
import json
import re
import secrets
import subprocess
import tempfile
from pathlib import Path

from flash.core.inkling import INKLING_ID

from .config import PORT, RUNTIME_IMAGE, SERVER_NAME

GPU_SECRET_NAMES = (
    "HF_TOKEN",
    "FLASH_ARTIFACT_BLOB_SAS_URL",
    "FLASH_ARTIFACT_BLOB_ACCOUNT_URL",
    "FLASH_ARTIFACT_BLOB_CONTAINER",
    "AZURE_TENANT_ID",
    "AZURE_CLIENT_ID",
    "AZURE_CLIENT_SECRET",
)


def identity():
    with tempfile.TemporaryDirectory() as directory:
        key, cert = Path(directory) / "key.pem", Path(directory) / "cert.pem"
        subprocess.run(
            [
                "openssl",
                "req",
                "-x509",
                "-newkey",
                "rsa:2048",
                "-nodes",
                "-days",
                "365",
                "-keyout",
                str(key),
                "-out",
                str(cert),
                "-subj",
                f"/CN={SERVER_NAME}",
                "-addext",
                f"subjectAltName=DNS:{SERVER_NAME}",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return {
            "key": key.read_text(),
            "cert": cert.read_text(),
            "token": secrets.token_urlsafe(48),
        }


# How a worker gets /data/hosting-cache (weights and compile caches):
# - "lambda": the Lambda filesystem attached at launch; wait for its mount.
# - "virtiofs": a Nebius shared filesystem attached with mount tag CACHE_MOUNT_TAG.
# - "local": a directory on the boot disk (slower cold start, still correct).
CACHE_MOUNTS = ("lambda", "virtiofs", "local")
CACHE_MOUNT_TAG = "flash-serving-cache"
# Spot preemption gives about 60 s from SIGTERM to stop. The worker drains for up to 55 s (worker.py:
# DRAIN_GRACE_SECONDS + MIGRATE_SETTLE_SECONDS, then uvicorn's graceful shutdown), so neither Docker
# (container stop timeout, default 10 s) nor dockerd at host shutdown (shutdown-timeout, default
# 15 s) may SIGKILL it sooner.
STOP_TIMEOUT_SECONDS = 55

_CACHE_SETUP = {
    "lambda": """for attempt in $(seq 1 60); do
    mountpoint -q /data/hosting-cache && break
    sleep 5
done
mountpoint -q /data/hosting-cache
""",
    "virtiofs": f"""mkdir -p /data/hosting-cache
mountpoint -q /data/hosting-cache || mount -t virtiofs {CACHE_MOUNT_TAG} /data/hosting-cache
mountpoint -q /data/hosting-cache
""",
    "local": """mkdir -p /data/hosting-cache
""",
}

# Raise dockerd's shutdown timeout, keeping the image's daemon.json (the NVIDIA runtime lives there).
_DOCKERD_SHUTDOWN = f"""python3 - <<'PY'
import json, os
path = "/etc/docker/daemon.json"
config = json.load(open(path)) if os.path.exists(path) and os.path.getsize(path) else {{}}
if config.get("shutdown-timeout") != {STOP_TIMEOUT_SECONDS}:
    config["shutdown-timeout"] = {STOP_TIMEOUT_SECONDS}
    os.makedirs("/etc/docker", exist_ok=True)
    json.dump(config, open(path, "w"), indent=2)
    open("/run/flash-dockerd-restart", "w").close()
PY
if [ -e /run/flash-dockerd-restart ]; then systemctl restart docker; rm -f /run/flash-dockerd-restart; fi
"""


def user_data(model, revision, credentials, tls, *, canary_lane=False, cache_mount="lambda"):
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Lambda workers require an exact source commit")
    if model == INKLING_ID and (cache_mount == "lambda" or canary_lane):
        raise ValueError("Inkling requires a Nebius Spot worker")
    if cache_mount not in CACHE_MOUNTS:
        raise ValueError(f"cache_mount must be one of {CACHE_MOUNTS}")
    env = {name: credentials[name] for name in GPU_SECRET_NAMES if credentials.get(name)}
    env.update(
        {
            "FLASH_LAMBDA_MODEL": model,
            "FLASH_LAMBDA_TOKEN": tls["token"],
            "FREESOLO_DEPLOYMENT_SHA": revision,
            "HF_HOME": "/vol/hosting-cache",
            "HF_HUB_CACHE": "/vol/hosting-cache/hub",
            "TRANSFORMERS_CACHE": "/vol/hosting-cache/transformers",
            "VLLM_CACHE_ROOT": "/vol/hosting-cache/vllm",
            "FLASHINFER_WORKSPACE_BASE": "/vol/hosting-cache/flashinfer",
            "HF_HUB_DISABLE_XET": "1",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "VLLM_MOE_USE_DEEP_GEMM": "0",
            "PYTHONPATH": "/app",
        }
    )
    if canary_lane:
        # Reserved workers keep a liveness-canary lane for the reserved watchdog (worker.py).
        env["FLASH_LAMBDA_CANARY_LANE"] = "1"
    # Docker env files cannot encode embedded newlines safely.
    if any("\n" in value or "\r" in value for value in env.values()):
        raise ValueError("worker environment contains a newline")
    files = {
        "key.pem": tls["key"],
        "cert.pem": tls["cert"],
        "worker.env": "".join(f"{key}={value}\n" for key, value in env.items()),
    }
    image = RUNTIME_IMAGE
    command = "python -m flash.serving.lambda_cloud.worker"
    verify = f"docker run --rm --entrypoint python -v /opt/flash-source:/source:ro -v /opt/flash-source/flash:/app/flash:ro {image} -m flash.serving.lambda_cloud.runtime_image /app/uv.lock /source/uv.lock"
    if model == INKLING_ID:
        # Different qualified CUDA ABI; the pinned sm90 worker + native overlay, not vLLM.
        image = "ghcr.io/freesolo-co/flash-worker@sha256:80d1341d749cf30e59d3200a8cf78a48ed180f2392b88f4edaea2d488ee9981e"
        command = "/opt/verl-venv/bin/python -m flash.serving.lambda_cloud.inkling_runtime"
        verify = ""
    setup = f"""#!/bin/bash
set -euo pipefail
mkdir -p /opt/flash-source
{_CACHE_SETUP[cache_mount]}{_DOCKERD_SHUTDOWN}# Setup runs once per instance, so ride out lossy first-boot egress instead of leaving a dead
# worker (2026-12-07: five us-west-3 H100s failed this download and never started).
curl --fail --silent --show-error --location --connect-timeout 30 --max-time 600 \
    --retry 30 --retry-delay 10 --retry-all-errors \
    https://github.com/freesolo-co/flash/archive/{revision}.tar.gz -o /opt/flash/source.tar.gz
tar -xzf /opt/flash/source.tar.gz --strip-components=1 -C /opt/flash-source
for attempt in $(seq 1 30); do
    docker pull {image} && break
    sleep 10
done
docker image inspect {image} >/dev/null
{verify}
docker run -d --restart unless-stopped --stop-timeout {STOP_TIMEOUT_SECONDS} --name flash-worker --gpus all --ipc host --env-file /opt/flash/worker.env -p {PORT}:{PORT} -v /opt/flash-source/flash:/app/flash:ro -v /opt/flash:/run/flash:ro -v /data/hosting-cache:/vol/hosting-cache {image} {command}
"""
    files["setup.sh"] = setup
    payload = {
        "write_files": [
            {
                "path": f"/opt/flash/{name}",
                "permissions": "0600",
                "encoding": "b64",
                "content": base64.b64encode(value.encode()).decode(),
            }
            for name, value in files.items()
        ],
        "runcmd": [["bash", "/opt/flash/setup.sh"]],
    }
    return "#cloud-config\n" + json.dumps(payload)
