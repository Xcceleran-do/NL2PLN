FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN groupadd --system nl2pc && useradd --system --gid nl2pc --home /app nl2pc

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src/nl2pettachainer ./src/nl2pettachainer
RUN python -m pip install .

ENV DSPY_CACHEDIR=/tmp/dspy-cache

USER nl2pc
EXPOSE 8080

CMD ["gunicorn", "--bind", "0.0.0.0:8080", "--workers", "1", "--timeout", "120", "--graceful-timeout", "30", "--worker-tmp-dir", "/tmp", "--no-control-socket", "--max-requests", "1000", "--max-requests-jitter", "100", "--worker-class", "uvicorn.workers.UvicornWorker", "nl2pettachainer.api:create_default_app()"]
