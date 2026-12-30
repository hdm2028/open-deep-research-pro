FROM python:3.12-slim

WORKDIR /app

ENV PORT=8000 \
    PYTHONUNBUFFERED=1

RUN pip install --no-cache-dir uv

COPY pyproject.toml README.md ./
COPY src ./src
COPY config ./config
COPY knowledge_base ./knowledge_base
COPY examples ./examples
COPY eval ./eval

RUN uv pip install --system --no-cache -e .

RUN mkdir -p /app/data

EXPOSE 8000 7860

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD sh -c 'python -c "import os, urllib.request; urllib.request.urlopen(f\"http://127.0.0.1:{os.getenv(\x27PORT\x27, \x278000\x27)}/health\")"'

CMD ["sh", "-c", "uvicorn open_deep_research.server.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
