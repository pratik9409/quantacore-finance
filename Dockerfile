# ============================================================================
# QuantaCore Financial Intelligence Platform — Multi-stage Dockerfile
# ============================================================================

# ── Stage 1: Builder ─────────────────────────────────────────────────────
FROM python:3.11-slim as builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libsndfile1-dev \
    ffmpeg \
    libffi-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build

COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# ── Stage 2: Runtime ─────────────────────────────────────────────────────
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    ffmpeg \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /install /usr/local

WORKDIR /app

COPY src/ ./src/
COPY scripts/ ./scripts/
COPY pyproject.toml .
COPY requirements.txt .

RUN mkdir -p data/faiss_index data/raw checkpoints reports logs \
    && useradd -m -r quantacore \
    && chown -R quantacore:quantacore /app

USER quantacore

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8000/health/ping || exit 1

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
