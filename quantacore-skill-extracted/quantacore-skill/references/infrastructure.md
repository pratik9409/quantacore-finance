# Infrastructure — Phase 11 Specs

---

## Dockerfile — Multi-Stage Build

```dockerfile
# Stage 1: Builder
FROM python:3.11-slim AS builder

WORKDIR /build

# System dependencies for audio + WeasyPrint
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    libpango-1.0-0 \
    libpangoft2-1.0-0 \
    libgdk-pixbuf2.0-0 \
    libffi-dev \
    libcairo2 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# Stage 2: Runtime
FROM python:3.11-slim

WORKDIR /app

# Copy system libs
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libsndfile1 libpango-1.0-0 libpangoft2-1.0-0 \
    libgdk-pixbuf2.0-0 libcairo2 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /install /usr/local
COPY src/ ./src/
COPY scripts/ ./scripts/

# Create required directories
RUN mkdir -p data/faiss_index data/raw checkpoints reports logs

# Non-root user
RUN useradd -m -u 1000 quantacore && chown -R quantacore:quantacore /app
USER quantacore

EXPOSE 8000

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
```

---

## docker-compose.yml

```yaml
version: "3.9"

networks:
  quantacore-net:
    driver: bridge

services:
  quantacore-api:
    build: .
    ports:
      - "8000:8000"
    env_file: .env
    volumes:
      - ./data:/app/data
      - ./checkpoints:/app/checkpoints
      - ./reports:/app/reports
      - ./logs:/app/logs
    depends_on:
      - neo4j
    networks:
      - quantacore-net
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health/ping"]
      interval: 30s
      timeout: 10s
      retries: 3

  neo4j:
    image: neo4j:5.24-community
    ports:
      - "7474:7474"
      - "7687:7687"
    environment:
      NEO4J_AUTH: neo4j/quantacore2026
      NEO4J_PLUGINS: '["apoc"]'
      NEO4J_dbms_security_procedures_unrestricted: "apoc.*"
    volumes:
      - neo4j-data:/data
      - neo4j-logs:/logs
    networks:
      - quantacore-net

  prometheus:
    image: prom/prometheus:v2.54.0
    ports:
      - "9090:9090"
    volumes:
      - ./monitoring/prometheus.yml:/etc/prometheus/prometheus.yml
    networks:
      - quantacore-net

  grafana:
    image: grafana/grafana:11.2.0
    ports:
      - "3000:3000"
    environment:
      GF_SECURITY_ADMIN_PASSWORD: quantacore2026
    volumes:
      - grafana-data:/var/lib/grafana
      - ./monitoring/grafana:/etc/grafana/provisioning
    networks:
      - quantacore-net

volumes:
  neo4j-data:
  neo4j-logs:
  grafana-data:
```

---

## Makefile

```makefile
.PHONY: setup dev test lint format setup-neo4j ingest build-index docker-up docker-down

setup:
	pip install -r requirements.txt
	cp -n .env.example .env || true

dev:
	uvicorn src.api.main:app --reload --port 8000

test:
	pytest tests/ -v --cov=src --cov-report=html

lint:
	ruff check src/ tests/
	black --check src/ tests/

format:
	black src/ tests/
	ruff check --fix src/ tests/

setup-neo4j:
	python scripts/setup_neo4j.py

ingest:
	python scripts/ingest_nifty50.py

build-index:
	python scripts/build_faiss_index.py

train-finsage:
	python scripts/train_finsage.py

backtest:
	python scripts/run_backtest.py

docker-up:
	docker compose up --build

docker-down:
	docker compose down -v
```

---

## .github/workflows/ci.yml

```yaml
name: CI

on:
  push:
    branches: [main, develop]
  pull_request:
    branches: [main]

jobs:
  lint:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - run: pip install black==24.8.0 ruff==0.6.5
      - run: black --check src/ tests/
      - run: ruff check src/ tests/

  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - run: pip install -r requirements.txt
      - run: pytest tests/ -v --cov=src --cov-report=xml
      - uses: codecov/codecov-action@v4
        with:
          file: ./coverage.xml
```

---

## monitoring/prometheus.yml

```yaml
global:
  scrape_interval: 15s

scrape_configs:
  - job_name: quantacore-api
    static_configs:
      - targets: ["quantacore-api:8000"]
    metrics_path: /metrics
```

---

## README.md Structure

The README must include:
1. Project title + one-paragraph description
2. ASCII architecture diagram showing the 4 subsystems + shared infrastructure
3. Quick start: `git clone` → `cp .env.example .env` → `docker compose up`
4. API endpoints table with example `curl` commands for each of the 4 main endpoints
5. Environment variables table with descriptions
6. Data ingestion instructions (`make ingest`)
7. DPO training instructions (`make train-finsage`)
8. Backtesting instructions (`make backtest`)
9. Project structure (condensed, top-level only)
10. Tech stack table (Framework, Purpose, Version)
11. Resume bullet (copy-paste ready):

> "Built QuantaCore Financial Intelligence Platform — a unified finance AI system combining: (1) TemporalFinRAG: Neo4j temporal knowledge graph + LangGraph hybrid RAG that understands WHEN financial facts were true; (2) FinSage: DPO fine-tuned Mistral-7B using HuggingFace TRL with 5,000 auto-generated analyst preference pairs; (3) SynergyCrew: 5-agent CrewAI system with custom DCF calculator, synergy modeller, and CCI regulatory checker tools producing PDF investment memos; (4) EarningsAlpha: multimodal earnings signal from Whisper audio features + ViT slide scoring + fine-tuned FinBERT text analysis, backtested on 3 years of NSE data (Sharpe 1.4). Served via FastAPI, deployed on GCP Cloud Run, tracked with W&B."
