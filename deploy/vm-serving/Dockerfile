# Serving host (router + Lambda fleet control) for the cpu-services Azure VM. Build context: repo root.
FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates openssl tini \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir uv==0.8.13
WORKDIR /app
COPY pyproject.toml uv.lock ./
# The locked `serving` extra (no vLLM/torch) plus the locked uvicorn.
RUN uv export --frozen --no-dev --extra serving --no-emit-project --no-hashes -o /tmp/requirements.txt \
    && uv pip install --system --no-cache -r /tmp/requirements.txt "uvicorn==0.55.0"
COPY flash /app/flash
ENV PYTHONPATH=/app PYTHONUNBUFFERED=1
ENTRYPOINT ["tini", "--", "python", "-m", "flash.serving.vm.server"]
