# syntax=docker/dockerfile:1

# ---------------------------------------------------------------------------
# DocuMesh API image — multi-stage so the runtime image carries no build tools,
# no dev/test dependencies, and no test sources.
# ---------------------------------------------------------------------------

# ---- builder: resolve and install wheels into an isolated prefix -----------
FROM python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14 AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

COPY pyproject.toml requirements.lock ./
# Install runtime dependencies from the pinned lockfile for reproducible builds.
RUN pip install --upgrade pip \
    && pip install --require-hashes --no-deps --prefix=/install -r requirements.lock \
    && pip install --prefix=/install --no-deps .

# ---- runtime: slim, non-root image ----------------------------------------
FROM python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14 AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Only the runtime tools the container needs (healthcheck + process probing).
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl procps \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /install /usr/local

WORKDIR /app

# Application source only — no tests, no dev tooling in the runtime image.
COPY alembic.ini ./
COPY alembic ./alembic
COPY app ./app
COPY scripts ./scripts

# Non-root runtime user.
RUN useradd --create-home --uid 10001 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=5s --start-period=15s --retries=5 \
    CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]


# ---- test: same source + dev dependencies, for CI / local test runs -------
FROM builder AS test

# curl is needed for compose healthcheck probes against the test image.
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl procps \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml requirements.lock ./
RUN pip install --upgrade pip \
    && pip install --require-hashes --no-deps -r requirements.lock \
    && pip install ".[dev]"

COPY alembic.ini ./
COPY alembic ./alembic
COPY app ./app
COPY tests ./tests
COPY scripts ./scripts

CMD ["pytest", "-q"]
