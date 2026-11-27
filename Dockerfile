# API image (CPU). Serves all three modes; GPU models run in their own containers (TEI, vLLM).
# Dependencies come from uv.lock (exact, reproducible); no ML extra, no dev tools.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.32 /uv /uvx /bin/
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never \
    PATH="/app/.venv/bin:$PATH"
WORKDIR /app

# 1) dependencies only (cached layer: rebuilt only when pyproject/uv.lock change)
COPY pyproject.toml uv.lock .python-version README.md ./
RUN uv sync --frozen --no-dev --no-install-project

# 2) the project itself
COPY hams_rag/ hams_rag/
COPY configs/ configs/
COPY scripts/ scripts/
COPY demo/ demo/
RUN uv sync --frozen --no-dev

RUN useradd --create-home --uid 1000 app && mkdir -p data results && chown -R app:app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --retries=5 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status==200 else 1)"

# One process: Tantivy allows a single index writer. Reads scale on the threadpool / event loop.
CMD ["uvicorn", "hams_rag.api.app:app", "--host", "0.0.0.0", "--port", "8000", "--timeout-keep-alive", "30"]
