FROM python:3.13-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.9.21 /uv /bin/uv

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

COPY pyproject.toml uv.lock ./

RUN uv sync --locked

COPY . .

RUN useradd --create-home --shell /bin/bash appuser && chown -R appuser:appuser /app

USER appuser

CMD ["python", "-m", "app.scripts.evaluate_attack_robustness"]
