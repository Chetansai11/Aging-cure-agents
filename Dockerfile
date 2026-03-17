# ---- Stage 1: build dependencies ----
FROM python:3.11-slim AS builder

RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# ---- Stage 2: production image ----
FROM python:3.11-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m appuser

WORKDIR /app

COPY --from=builder /install /usr/local

COPY config/ config/
COPY src/ src/
COPY simulations/ simulations/
COPY agents/ agents/

RUN mkdir -p data logs && chown -R appuser:appuser /app
USER appuser

ENV PYTHONPATH=/app
ENV LLM_PROVIDER=mock

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8080/health || exit 1

CMD ["python", "-m", "src.main"]
