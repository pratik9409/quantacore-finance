# Project Structure — All 61 Files

```
quantacore-finance/
├── .env.example
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── Makefile
├── README.md
├── pyproject.toml
├── requirements.txt
├── pytest.ini
│
├── src/
│   ├── __init__.py
│   ├── config.py                     ← Pydantic Settings, all env vars
│   │
│   ├── api/
│   │   ├── __init__.py
│   │   ├── main.py                   ← FastAPI app, lifespan, all routers
│   │   └── routes/
│   │       ├── __init__.py
│   │       ├── health.py             ← GET /health, GET /health/ping
│   │       ├── rag.py                ← POST /api/v1/rag/query
│   │       ├── finsage.py            ← POST /api/v1/finsage/analyze
│   │       ├── crew.py               ← POST /api/v1/crew/evaluate-target
│   │       ├── earnings.py           ← POST /api/v1/earnings/analyze
│   │       └── data.py               ← POST /api/v1/data/ingest
│   │
│   ├── knowledge/
│   │   ├── __init__.py
│   │   ├── neo4j_client.py           ← Neo4j AuraDB connection + temporal graph ops
│   │   ├── temporal_graph.py         ← Temporal fact storage, Cypher generation
│   │   ├── vector_store.py           ← FAISS index for document RAG
│   │   └── graph_rag_engine.py       ← LangGraph orchestrator: graph + vector hybrid retrieval
│   │
│   ├── finsage/
│   │   ├── __init__.py
│   │   ├── trainer.py                ← DPO training with TRL DPOTrainer + W&B
│   │   ├── preference_generator.py   ← Auto-generate chosen/rejected pairs from SEC + Reddit
│   │   ├── evaluator.py              ← FinanceBench evaluation + custom benchmark
│   │   └── inference.py              ← Inference engine (local checkpoint + GPT-4o fallback)
│   │
│   ├── crew/
│   │   ├── __init__.py
│   │   ├── agents.py                 ← 5 CrewAI agents
│   │   ├── tools.py                  ← 5 custom tools: DCF, Synergy, Comps, Regulatory, Precedent
│   │   ├── crew.py                   ← CrewAI Crew assembly with hierarchical process
│   │   ├── tasks.py                  ← Task definitions for each agent
│   │   └── report_generator.py       ← PDF investment memo (WeasyPrint + Jinja2)
│   │
│   ├── earnings/
│   │   ├── __init__.py
│   │   ├── audio_processor.py        ← Whisper transcription + acoustic feature extraction
│   │   ├── slide_scorer.py           ← ViT slide quality scorer (forward vs backward)
│   │   ├── text_analyzer.py          ← Fine-tuned FinBERT hedging + confidence analysis
│   │   ├── fusion_model.py           ← XGBoost late fusion of 3 modalities
│   │   └── backtester.py             ← Signal backtesting framework (vectorbt)
│   │
│   ├── data/
│   │   ├── __init__.py
│   │   ├── schemas.py                ← ALL Pydantic/dataclass models — build FIRST
│   │   ├── fetchers/
│   │   │   ├── __init__.py
│   │   │   ├── yfinance_fetcher.py
│   │   │   ├── nse_fetcher.py
│   │   │   └── earnings_fetcher.py
│   │   └── processors/
│   │       ├── __init__.py
│   │       ├── filing_parser.py
│   │       └── graph_populator.py
│   │
│   └── monitoring/
│       ├── __init__.py
│       ├── drift_detector.py         ← Evidently AI drift detection
│       └── experiment_tracker.py     ← W&B + MLFlow unified interface
│
├── scripts/
│   ├── setup_neo4j.py
│   ├── ingest_nifty50.py
│   ├── train_finsage.py
│   ├── build_faiss_index.py
│   └── run_backtest.py
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_temporal_graph_demo.ipynb
│   ├── 03_dpo_training_walkthrough.ipynb
│   ├── 04_earnings_analysis_demo.ipynb
│   └── 05_backtest_results.ipynb
│
├── tests/
│   ├── __init__.py
│   ├── conftest.py
│   ├── test_temporal_graph.py
│   ├── test_vector_store.py
│   ├── test_graph_rag_engine.py
│   ├── test_crew_tools.py
│   ├── test_earnings_pipeline.py
│   ├── test_api_routes.py
│   └── test_data_schemas.py
│
├── monitoring/
│   ├── prometheus.yml
│   └── grafana/
│       └── dashboard.json
│
└── .github/
    └── workflows/
        ├── ci.yml
        └── cd.yml
```
