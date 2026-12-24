FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /uvx /bin/

WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

COPY pyproject.toml uv.lock README.md ./

RUN uv sync --locked --no-dev --extra cpu --no-install-project

COPY src/ ./src/

RUN uv sync --locked --no-dev --extra cpu --no-editable


FROM python:3.12-slim AS runtime

WORKDIR /app

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DIGITVISION_DEVICE=cpu \
    DIGITVISION_MODEL_PATH=/app/models/saved/digitvision_cnn.pth

RUN groupadd --system app \
    && useradd --system --gid app --create-home app

COPY --from=builder /app/.venv /app/.venv

COPY --chown=app:app models/saved/digitvision_cnn.pth \
    /app/models/saved/digitvision_cnn.pth

USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]

CMD ["uvicorn", "digitvision.backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
