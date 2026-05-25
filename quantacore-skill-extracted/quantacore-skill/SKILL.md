---
name: quantacore-codeagent
description: >
  Use this skill to build the QuantaCore Financial Intelligence Platform — a production-grade
  financial AI system combining Temporal Knowledge Graph RAG (Neo4j + LangGraph), DPO
  fine-tuning (FinSage/Mistral-7B), CrewAI M&A evaluation (SynergyCrew), and multimodal
  earnings intelligence (EarningsAlpha). Triggers when the user mentions QuantaCore, asks
  to build or continue the financial AI platform, references any of its four subsystems
  (TemporalFinRAG, FinSage, SynergyCrew, EarningsAlpha), or requests help with any phase
  of the 61-file build. Always use this skill for QuantaCore-related tasks — never attempt
  the build from memory alone. This is NOT a tutorial or POC project; treat every file as
  production code shipped to a 5-year senior AI engineer standard.
---

# QuantaCore Financial Intelligence Platform — Code Agent Skill

## What You Are Building

A unified financial AI platform with four deeply integrated capabilities:

| Subsystem | What It Does | Key Tech |
|---|---|---|
| **TemporalFinRAG** | Time-aware Neo4j knowledge graph RAG — knows *when* facts were true | Neo4j AuraDB, LangGraph, FAISS |
| **FinSage Engine** | DPO fine-tuned Mistral-7B producing institutional-quality analyst responses | TRL DPOTrainer, LoRA/PEFT, W&B |
| **SynergyCrew** | 5-agent CrewAI crew for autonomous M&A evaluation with DCF + PDF memos | CrewAI, WeasyPrint, yfinance |
| **EarningsAlpha** | Multimodal earnings intelligence: audio + slides + text → guidance prediction | Whisper, ViT, FinBERT, XGBoost |

**The four subsystems are NOT separate projects.** They share: Neo4j + FAISS data layer, FinSage LLM, FastAPI backend, W&B experiment tracking, and Streamlit frontend.

---

## Identity & Non-Negotiable Constraints

Apply to **every single file** you write:

- **Language**: Python 3.11 only
- **Type hints**: Every function parameter and return value annotated. No bare `Any` unless explicitly justified in a comment.
- **Docstrings**: Every class and every public method — Google-style with `Args:`, `Returns:`, `Raises:` sections.
- **Logging**: `loguru` only. Never `print()`. Use `logger.info/warning/error` everywhere.
- **Error handling**: Never bare `except`. Catch specific exceptions (`ConnectionError`, `TimeoutError`, `json.JSONDecodeError`, etc.). Always `logger.error(f"Context: {e}")`.
- **Config**: Pydantic Settings via `get_settings()` from `src/config.py`. Never hardcode secrets or paths.
- **Module exports**: Every module defines `__all__`.
- **SOLID**: Each class has one responsibility. Dependencies injected via `__init__`, not imported at call site.
- **Async**: All DB calls, HTTP calls, and LLM calls use `async/await`. Use `asyncio.gather()` for parallelism.
- **Graceful degradation**:
  - Neo4j unavailable → fall back to vector-only RAG, log the fallback
  - FinSage checkpoint missing → fall back to GPT-4o with analyst system prompt
  - Audio missing in earnings → run text + slides only, log the fallback

---

## Build Order — 11 Phases, 61 Files

Follow this order **exactly**. Each phase depends on the previous. Do not jump ahead.

| Phase | What | Files |
|---|---|---|
| 1 | **Foundation** | `pyproject.toml`, `requirements.txt`, `.env.example`, `.gitignore`, `src/config.py`, all `__init__.py`, `src/data/schemas.py` |
| 2 | **Knowledge Layer** | `neo4j_client.py`, `temporal_graph.py`, `vector_store.py`, `graph_rag_engine.py` |
| 3 | **FinSage** | `preference_generator.py`, `trainer.py`, `evaluator.py`, `inference.py` |
| 4 | **SynergyCrew** | `tools.py`, `agents.py`, `tasks.py`, `crew.py`, `report_generator.py` |
| 5 | **EarningsAlpha** | `audio_processor.py`, `slide_scorer.py`, `text_analyzer.py`, `fusion_model.py`, `backtester.py` |
| 6 | **Data Layer** | `yfinance_fetcher.py`, `nse_fetcher.py`, `earnings_fetcher.py`, `filing_parser.py`, `graph_populator.py` |
| 7 | **Monitoring** | `experiment_tracker.py`, `drift_detector.py` |
| 8 | **API** | `health.py`, `rag.py`, `finsage.py`, `crew.py`, `earnings.py`, `data.py`, `main.py` |
| 9 | **Scripts** | `setup_neo4j.py`, `ingest_nifty50.py`, `train_finsage.py`, `build_faiss_index.py`, `run_backtest.py` |
| 10 | **Tests** | `conftest.py` + 7 test files |
| 11 | **Infrastructure** | `Dockerfile`, `docker-compose.yml`, `Makefile`, `prometheus.yml`, CI/CD workflows, `README.md`, `pytest.ini` |

> **Full file list with paths**: See `references/execution_order.md`

---

## Reference Files — Read When Entering Each Phase

Before writing code for any phase, read the corresponding reference file:

| File | Read When |
|---|---|
| `references/project_structure.md` | Phase 1 — to see the full directory tree |
| `references/environment_setup.md` | Phase 1 — exact `.env.example` and `requirements.txt` content |
| `references/config_py.md` | Phase 1 — complete `src/config.py` implementation to copy exactly |
| `references/knowledge_layer.md` | Phase 2 — full spec for all 4 knowledge files |
| `references/finsage.md` | Phase 3 — full spec for trainer, preference generator, inference |
| `references/synergycrew.md` | Phase 4 — full spec for 5 tools, 5 agents, crew, report generator |
| `references/earningsalpha.md` | Phase 5 — full spec for audio, slides, text, fusion, backtester |
| `references/api_layer.md` | Phase 8 — full spec for FastAPI main + all 6 route files |
| `references/data_layer.md` | Phase 6 — full spec for fetchers and processors |
| `references/tests.md` | Phase 10 — fixtures, test cases, mocking strategy |
| `references/infrastructure.md` | Phase 11 — Dockerfile, docker-compose, Makefile, CI/CD |
| `references/quality_requirements.md` | Any phase — quality checklist and validation steps |
| `references/execution_order.md` | Any phase — canonical ordered list of all 61 files |

---

## Schemas — Build These First (Phase 1, Step 8)

`src/data/schemas.py` must define all dataclasses **before any other module**. Required types:

```
CompanyFundamentals, TemporalFact, CompanyNode, LeadershipChange,
CorporateAction, AcousticFeatures, SlideFeatures, TextFeatures,
EarningsSignal, MAReport, BacktestResult, RAGState
```

All are Pydantic `BaseModel` or `@dataclass` — your call, but be consistent. Use Pydantic for anything that crosses API boundaries, `@dataclass` for internal computation objects.

---

## Validation Checklist — Must Pass Before Declaring Complete

```
[ ] docker compose up --build  — runs without errors
[ ] GET  /api/v1/health/ping   — returns {"ping": "pong"}
[ ] GET  /api/v1/health        — returns all services status
[ ] POST /api/v1/rag/query     — {"query": "What is TCS revenue in FY2023?"} → structured answer
[ ] POST /api/v1/finsage/analyze — {"query": "Analyze HDFC Bank's asset quality"} → analysis
[ ] POST /api/v1/crew/evaluate-target — {"acquirer_ticker": "RELIANCE.NS", "target_ticker": "TCS.NS"} → crew starts
[ ] pytest tests/ -v           — ≥ 80% of tests pass
[ ] ruff check src/            — 0 errors
[ ] black --check src/         — 0 formatting issues
[ ] python scripts/setup_neo4j.py — runs without errors
[ ] python -c "from src.api.main import app"  — 0 circular import errors
```

---

## Quick Diagnostic

If you're resuming mid-build or something is broken:

1. Run `python -c "from src.api.main import app"` — if this fails, you have a circular import or missing module.
2. Check `src/data/schemas.py` exists and all dataclasses are importable — this is the most common source of early failures.
3. Verify `.env` is populated from `.env.example` — missing keys cause Pydantic Settings to fail at startup.
4. For Neo4j issues, check `src/knowledge/neo4j_client.py` health check method.
