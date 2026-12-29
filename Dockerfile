# Pinned deterministic reproduction container for Enterprise World Model Engine
FROM python:3.11-slim-bookworm@sha256:42c394b2d56e9898f92ef39b3ff6f61f1aa70c69f6df8f3c6818a91900202e9f

LABEL org.opencontainers.image.title="Enterprise World Model Engine" \
      org.opencontainers.image.description="Reproducible scientific world model kernel with certified uncertainty" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.source="https://github.com/vfcarida/Enterprise-World-Model-Engine"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    UV_LINK_MODE=copy

WORKDIR /app

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install pinned uv CLI via pip (no unpinned secondary container image tags)
RUN pip install --no-cache-dir uv==0.5.21

# Copy project metadata and source required for locked Hatch/uv build
COPY pyproject.toml uv.lock Makefile ./
COPY README.md LICENSE ./
COPY src ./src
COPY scripts ./scripts
COPY conformance ./conformance

# Create deterministic reproduction output directory and install locked dependencies
RUN mkdir -p /app/docs/results \
    && uv sync --locked --no-dev --extra all --extra dsl

ENV PATH="/app/.venv/bin:$PATH"

# Create non-root execution user and transfer ownership of /app
RUN groupadd --system ewmuser \
    && useradd --system --gid ewmuser --home-dir /app --shell /usr/sbin/nologin ewmuser \
    && chown -R ewmuser:ewmuser /app

USER ewmuser

# Default execution runs full scientific reproduction
CMD ["python", "scripts/reproduce.py", "--manifest", "/app/reproduction_manifest.json"]
