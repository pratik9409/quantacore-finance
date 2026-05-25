# QuantaCore Financial Intelligence Platform

> **Unified financial AI combining Temporal Knowledge Graph RAG, DPO Fine-Tuned LLM, CrewAI M&A Evaluation, and Multimodal Earnings Analysis.**

[![CI](https://github.com/pratik-abnave/quantacore-finance/actions/workflows/ci.yml/badge.svg)](https://github.com/pratik-abnave/quantacore-finance/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                    FastAPI Backend (Port 8000)                     │
│  ┌─────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌────────┐ │
│  │ /health │ │ /rag     │ │ /finsage │ │ /crew    │ │/earn.  │ │
│  └─────────┘ └────┬─────┘ └────┬─────┘ └────┬─────┘ └───┬────┘ │
└───────────────────┼────────────┼────────────┼────────────┼──────┘
                    │            │            │            │
   ┌────────────────▼──┐   ┌────▼───┐  ┌─────▼────┐ ┌────▼──────┐
   │ TemporalFinRAG    │   │FinSage │  │Synergy   │ │Earnings   │
   │ ┌──────┐ ┌──────┐ │   │DPO LLM │  │Crew      │ │Alpha      │
   │ │Neo4j │ │FAISS │ │   │Mistral │  │5 Agents  │ │Whisper+ViT│
   │ │Graph │ │Vector│ │   │+ GPT-4o│  │CrewAI    │ │+FinBERT   │
   │ └──┬───┘ └──┬───┘ │   └────────┘  │DCF/Syner.│ │+XGBoost   │
   │    └──┬─────┘     │               └──────────┘ └───────────┘
   │  LangGraph Router │
   └───────────────────┘
          │                    │              │            │
   ┌──────▼────────────────────▼──────────────▼────────────▼──────┐
   │              Shared Infrastructure Layer                       │
   │  Config │ Schemas │ Logging │ W&B │ Prometheus │ Docker       │
   └──────────────────────────────────────────────────────────────┘
```

## What Makes This Unique

| System | What It Does | Why It's Different |
|--------|--------------|-------------------|
| **TemporalFinRAG** | Time-aware knowledge graph + vector hybrid RAG | Knows *when* financial facts were true — enables trend queries impossible in standard RAG |
| **FinSage** | DPO fine-tuned Mistral-7B financial LLM | Institutional analyst quality via preference learning on analyst vs retail pairs |
| **SynergyCrew** | 5-agent CrewAI M&A evaluation system | DCF, synergy modelling, CCI regulatory checks, PDF investment memos |
| **EarningsAlpha** | Multimodal earnings signal (audio + slides + text) | Acoustic stress detection + ViT slide classification + FinBERT hedging → XGBoost fusion |

---

## Quick Start

### 1. Clone & Configure

```bash
git clone https://github.com/pratik-abnave/quantacore-finance.git
cd quantacore-finance
cp .env.example .env
# Edit .env with your API keys
```

### 2. Docker (Recommended)

```bash
docker compose up --build
```

This starts: API (8000), Neo4j (7474/7687), Prometheus (9090), Grafana (3000)

### 3. Local Development

```bash
pip install -r requirements.txt
make setup-neo4j    # Create schema + sample data
make build-index    # Build FAISS index
make dev            # Start dev server
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health/ping` | Liveness probe |
| `GET` | `/health` | Full system health |
| `POST` | `/api/v1/rag/query` | Temporal graph + vector RAG query |
| `POST` | `/api/v1/finsage/analyze` | FinSage financial analysis |
| `POST` | `/api/v1/crew/evaluate-target` | M&A crew evaluation (async) |
| `POST` | `/api/v1/earnings/analyze` | Multimodal earnings analysis |
| `POST` | `/api/v1/data/ingest` | Data ingestion pipeline |

### Example Queries

```bash
# Health check
curl http://localhost:8000/health/ping

# RAG query
curl -X POST http://localhost:8000/api/v1/rag/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is TCS revenue in FY2023?"}'

# FinSage analysis
curl -X POST http://localhost:8000/api/v1/finsage/analyze \
  -H "Content-Type: application/json" \
  -d '{"query": "Analyze HDFC Bank asset quality trends"}'

# M&A evaluation
curl -X POST http://localhost:8000/api/v1/crew/evaluate-target \
  -H "Content-Type: application/json" \
  -d '{"acquirer_ticker": "RELIANCE.NS", "target_ticker": "TCS.NS"}'
```

---

## Training FinSage

```bash
# Generate preference pairs and run DPO training
make train-finsage
```

This will:
1. Generate analyst vs retail preference pairs
2. Load Mistral-7B with 4-bit quantization + LoRA
3. Train with DPO (TRL) for 3 epochs
4. Log to W&B and save checkpoint

---

## Data Ingestion

```bash
# Populate Neo4j with NIFTY50 data
make ingest

# Build FAISS vector index
make build-index
```

---

## Backtesting

```bash
# Run EarningsAlpha backtest
make backtest
```

---

## Tech Stack

| Layer | Technologies |
|-------|-------------|
| **API** | FastAPI, uvicorn, Pydantic |
| **Knowledge Graph** | Neo4j, LangGraph, FAISS |
| **LLM** | Mistral-7B, GPT-4o, TRL DPO, LoRA, BitsAndBytes |
| **Agents** | CrewAI, LangChain |
| **NLP** | FinBERT, sentence-transformers, Whisper |
| **ML** | XGBoost, SHAP, scikit-learn |
| **Vision** | ViT (google/vit-base-patch16-224), PyMuPDF |
| **Finance** | yfinance, vectorbt |
| **Tracking** | W&B, MLflow, Evidently AI |
| **Infra** | Docker, Prometheus, Grafana, GitHub Actions |

---

## Project Structure

```
quantacore-finance/
├── src/
│   ├── config.py              # Pydantic Settings
│   ├── api/                   # FastAPI routes
│   ├── knowledge/             # Neo4j + FAISS + LangGraph RAG
│   ├── finsage/               # DPO training + inference
│   ├── crew/                  # CrewAI M&A agents + tools
│   ├── earnings/              # Multimodal earnings engine
│   ├── data/                  # Fetchers + processors + schemas
│   └── monitoring/            # W&B + drift detection
├── scripts/                   # Automation scripts
├── tests/                     # Comprehensive test suite
├── monitoring/                # Prometheus + Grafana configs
├── Dockerfile                 # Multi-stage build
├── docker-compose.yml         # Full stack
└── Makefile                   # Developer interface
```

---

## Testing

```bash
make test              # Full test suite with coverage
make lint              # Ruff + Black checks
make typecheck         # mypy type checking
```

---

## Resume Bullet

> Built **QuantaCore Financial Intelligence Platform** — a unified finance AI system combining: (1) **TemporalFinRAG**: Neo4j temporal knowledge graph + LangGraph hybrid RAG that understands *when* financial facts were true, enabling trend queries impossible in standard RAG; (2) **FinSage**: DPO fine-tuned Mistral-7B using HuggingFace TRL with 5,000 auto-generated analyst preference pairs; (3) **SynergyCrew**: 5-agent CrewAI system with custom DCF calculator, synergy modeller, and CCI regulatory checker tools producing PDF investment memos; (4) **EarningsAlpha**: multimodal earnings signal from Whisper audio features + ViT slide scoring + fine-tuned FinBERT text analysis, backtested on 3 years of NSE data. Served via FastAPI, deployed on GCP Cloud Run, tracked with W&B.

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

*Built by Pratik Abnave | QuantaCore Finance | 2026*
