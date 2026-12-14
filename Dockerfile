# Compose использует target service. Без --target сохраняется образ для разработки.
FROM ghcr.io/astral-sh/uv:python3.11-bookworm-slim AS base

ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

FROM base AS service
COPY pyproject.toml uv.lock .python-version README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-default-groups --extra service --no-install-project
COPY src/ src/
COPY service/ service/
COPY alembic/ alembic/
COPY alembic.ini ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-default-groups --extra service --no-editable \
    && groupadd --gid 10001 ecg \
    && useradd --uid 10001 --gid ecg --create-home ecg
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=30s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"
CMD ["sh", "-c", "alembic upgrade head && exec uvicorn service.main:app --host 0.0.0.0 --port 8000 --workers 1"]

FROM base AS dev
COPY pyproject.toml uv.lock .python-version README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-install-project --extra service
COPY . .
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --extra service

EXPOSE 8888
CMD ["bash"]
