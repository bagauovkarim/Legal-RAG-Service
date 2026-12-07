FROM ghcr.io/astral-sh/uv:python3.11-trixie-slim

WORKDIR /app
ENV UV_LINK_MODE=copy

COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project

COPY src/ ./src/
COPY prompts/ ./prompts/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev

CMD ["/app/.venv/bin/uvicorn", "legal_rag_service.api:app", "--host", "0.0.0.0", "--port", "8000"]