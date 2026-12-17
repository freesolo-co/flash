# Serving host (router + Lambda fleet control) for the cpu-services Azure VM. Build context: repo root.
FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl openssl tini \
    && rm -rf /var/lib/apt/lists/*
# Nebius Spot serving workers (flash/serving/nebius_cloud) drive the pinned `nebius` CLI, as the
# Flash control plane does (repo Dockerfile): pinned by version and sha256, verified before install.
# The binary grants nothing; the operator mounts the CLI profiles read-only at /root/.nebius, so
# `nebius` reads them by path and keeps the CLI's token cache in a writable home.
ARG NEBIUS_CLI_VERSION=0.12.302
ARG NEBIUS_CLI_SHA256_AMD64=44315ff3fec500bcf3e7836f738ab456dcdf2b796c79b531ded6ca8f40622f56
ARG NEBIUS_CLI_SHA256_ARM64=0d4781905d777b3a4fc295158d0f382691e453cc7828c02dca2212cf331712b9
RUN set -eu; \
    case "$(dpkg --print-architecture)" in \
        amd64) arch="x86_64"; sha="${NEBIUS_CLI_SHA256_AMD64}" ;; \
        arm64) arch="arm64"; sha="${NEBIUS_CLI_SHA256_ARM64}" ;; \
        *) echo "no pinned nebius CLI build for this architecture" >&2; exit 1 ;; \
    esac; \
    curl -fsSL -o /tmp/nebius \
        "https://artifacts.nebius.cloud/cli/release/${NEBIUS_CLI_VERSION}/linux/${arch}/nebius"; \
    echo "${sha}  /tmp/nebius" | sha256sum -c -; \
    install -m 0755 /tmp/nebius /usr/local/bin/nebius-cli; \
    rm -f /tmp/nebius; \
    printf '%s\n' '#!/bin/sh' 'mkdir -p /tmp/nebius-home' \
        'HOME=/tmp/nebius-home exec /usr/local/bin/nebius-cli --config /root/.nebius/config.yaml "$@"' \
        > /usr/local/bin/nebius; \
    chmod 0755 /usr/local/bin/nebius
RUN pip install --no-cache-dir uv==0.8.13
WORKDIR /app
COPY pyproject.toml uv.lock ./
# The locked `serving` extra (no vLLM/torch) plus the locked uvicorn.
RUN uv export --frozen --no-dev --extra serving --no-emit-project --no-hashes -o /tmp/requirements.txt \
    && uv pip install --system --no-cache -r /tmp/requirements.txt "uvicorn==0.55.0"
COPY flash /app/flash
ENV PYTHONPATH=/app PYTHONUNBUFFERED=1
ENTRYPOINT ["tini", "--", "python", "-m", "flash.serving.vm.server"]
