# syntax=docker/dockerfile:1

# ---- build: resolve the locked dependency set into a virtual environment ----
FROM python:3.12-slim AS build

COPY --from=ghcr.io/astral-sh/uv:0.11.13 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Dependencies first, so source-only changes reuse this cached layer.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

COPY README.md ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable

# ---- runtime: no build tooling, non-root user ----
FROM python:3.12-slim AS runtime

RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --no-create-home app \
    && mkdir -p /data && chown app:app /data

WORKDIR /app
COPY --from=build --chown=app:app /app/.venv /app/.venv
COPY --chown=app:app config ./config
COPY --chown=app:app data/seed.json ./data/seed.json

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AP_DATA_DIR=/data

# SQLite business data and checkpoints live on this volume. One replica only: SQLite and
# the in-process per-run lock do not coordinate across containers (see README).
VOLUME ["/data"]

USER 10001
EXPOSE 8000

CMD ["uvicorn", "ap_agent.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
