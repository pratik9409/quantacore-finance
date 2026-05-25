# API Layer — Phase 8 Specs

Build order: route files first → `main.py` last.

---

## src/api/main.py

FastAPI application with lifespan initialization.

**Lifespan** (async context manager):
1. Initialize loguru with structured JSON output if `settings.is_production`
2. Connect Neo4j client + run `setup_schema()`
3. Load or create FAISS index
4. Initialize `FinSageInference` (will log checkpoint vs GPT-4o fallback)
5. Initialize `MAEvaluationCrew`
6. Initialize W&B run if `settings.wandb_api_key` is set
7. Store all initialized services in `app.state.*`
8. On shutdown: close Neo4j client, flush W&B

**Middleware**:
- CORS: `allow_origins=["*"]` in dev, specific domains in prod
- `PrometheusInstrumentator().instrument(app).expose(app)`

**Routers** (all prefixed `/api/v1`):
```python
app.include_router(health_router)           # no prefix — /health lives at root
app.include_router(rag_router, prefix="/api/v1")
app.include_router(finsage_router, prefix="/api/v1")
app.include_router(crew_router, prefix="/api/v1")
app.include_router(earnings_router, prefix="/api/v1")
app.include_router(data_router, prefix="/api/v1")
```

**Global exception handler**: Log `traceback` with `logger.error`, return `{"error": str(e), "type": type(e).__name__}` with 500.

**Root route** `GET /`: Return `{"service": "QuantaCore Financial Intelligence Platform", "version": "1.0.0", "status": "healthy"}`.

---

## routes/health.py

```
GET /health/ping     → {"ping": "pong"}
GET /health          → {"status": "healthy", "neo4j": bool, "faiss": bool, "finsage": bool, "uptime_seconds": float}
```

Health check calls each service's own health check method. Never crash — catch all exceptions and return `False` for that service.

---

## routes/rag.py

**`POST /api/v1/rag/query`**

Request body:
```json
{"query": "string", "include_sources": true, "top_k": 5}
```

Steps:
1. Run `GraphRAGEngine` with `query`
2. Log to W&B: `query`, `routing_reason`, `latency_ms`
3. Response:
```json
{
  "answer": "string",
  "sources": [{"title": "...", "date": "...", "excerpt": "..."}],
  "routing_used": "graph|vector|hybrid",
  "latency_ms": 1234
}
```

**`POST /api/v1/rag/ingest`**

Request body: `{"ticker": "TCS.NS", "fiscal_year": "FY2023", "document_type": "annual_report"}`

Steps:
1. Fetch document from NSE EDGAR via `earnings_fetcher`
2. Parse with `pdfplumber` via `filing_parser`
3. Extract structured facts → `temporal_graph.store_fact()`
4. Chunk unstructured text → embed → add to FAISS

---

## routes/finsage.py

**`POST /api/v1/finsage/analyze`**

Request body:
```json
{"query": "string", "context": "", "mode": "analysis"}
```

Steps:
1. Build financial context by running a RAG query for the same topic
2. Pass query + context to `FinSageInference.analyze()`
3. Response:
```json
{
  "analysis": "string",
  "data_sources": ["TCS FY2023 Annual Report", ...],
  "model_used": "finsage-checkpoint|gpt-4o-fallback",
  "tokens_used": 850
}
```

---

## routes/crew.py

**`POST /api/v1/crew/evaluate-target`**

Request body:
```json
{"acquirer_ticker": "RELIANCE.NS", "target_ticker": "TCS.NS"}
```

This is a long-running operation (5–15 minutes). Use `BackgroundTasks` + WebSocket for progress streaming.

1. Start crew evaluation as background task
2. Stream agent status updates via WebSocket at `/api/v1/crew/ws/{job_id}`
3. HTTP response returns immediately: `{"job_id": "uuid", "ws_url": "/api/v1/crew/ws/{job_id}", "status": "started"}`
4. On completion, save PDF to `settings.reports_dir / f"{job_id}.pdf"`
5. Final WebSocket message: `{"status": "complete", "pdf_url": "/api/v1/reports/{job_id}.pdf"}`

---

## routes/earnings.py

**`POST /api/v1/earnings/analyze`** — multipart form

Fields:
- `audio_file` (optional UploadFile)
- `slides_file` (required UploadFile — PDF)
- `ticker: str`
- `quarter: str` (e.g. "Q2FY2024")

Steps:
1. Save uploaded files to temp directory
2. Process audio if provided (Whisper + acoustic features) — skip gracefully if missing
3. Score slides (ViT or GPT-4 Vision fallback)
4. Analyze transcript text from Whisper output (FinBERT)
5. Fusion predict (handle missing audio by zeroing those features)
6. Response:
```json
{
  "signal": "STRONG_SHORT|MODERATE_SHORT|NEUTRAL",
  "revision_probability": 0.84,
  "acoustic_features": {...},
  "slide_features": {...},
  "text_features": {...},
  "shap_explanation": {"feature": "value"},
  "audio_processed": true
}
```

---

## routes/data.py

**`POST /api/v1/data/ingest`** — triggers bulk data ingestion

Request body: `{"tickers": ["TCS.NS", "INFY.NS"], "fiscal_years": ["FY2022", "FY2023", "FY2024"]}`

Runs `GraphPopulator.populate_from_fundamentals()` for each ticker/year combination.
Returns progress as SSE stream.
