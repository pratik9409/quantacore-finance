# Quality Requirements + Validation Checklist

Apply these standards to **every file** before moving to the next phase.

---

## Non-Negotiable Quality Standards

### 1. Type Safety
```python
# ✅ CORRECT
async def get_metric_history(
    ticker: str,
    metric_type: str,
    from_year: str | None = None,
    to_year: str | None = None,
) -> list[TemporalFact]:

# ❌ WRONG — missing return type, using Any
def get_metric_history(ticker, metric_type, from_year=None, to_year=None):
```

### 2. Error Handling
```python
# ✅ CORRECT
try:
    result = await self.neo4j_client.execute_query(cypher, params)
except neo4j.exceptions.ServiceUnavailable as e:
    logger.error(f"Neo4j unavailable during metric history query: {e}")
    return []
except neo4j.exceptions.CypherSyntaxError as e:
    logger.error(f"Invalid Cypher generated for query '{query}': {e}")
    raise ValueError(f"Failed to build Cypher for query: {query}") from e

# ❌ WRONG — bare except
try:
    result = await self.neo4j_client.execute_query(cypher, params)
except:
    return []
```

### 3. Docstrings — Google Style
```python
def store_fact(self, fact: TemporalFact) -> None:
    """Store a temporal financial fact in the Neo4j knowledge graph.

    Args:
        fact: The TemporalFact to persist. Must have non-None value and confidence > 0.

    Raises:
        ValueError: If fact.confidence is outside [0, 1].
        neo4j.exceptions.ServiceUnavailable: If Neo4j connection fails after retries.
    """
```

### 4. No Magic Numbers
```python
# ✅ CORRECT
MAX_RETRY_ATTEMPTS = 3
COSINE_SIMILARITY_THRESHOLD = 0.60
DPO_PAIR_QUALITY_GAP = 3

# ❌ WRONG
if similarity > 0.6:
    if chosen_score - rejected_score >= 3:
```

### 5. Async
```python
# ✅ CORRECT — parallel LLM + DB calls
graph_task = asyncio.create_task(self._graph_retrieval(query))
vector_task = asyncio.create_task(self._vector_retrieval(query))
graph_results, vector_results = await asyncio.gather(graph_task, vector_task)

# ❌ WRONG — sequential (2x slower)
graph_results = await self._graph_retrieval(query)
vector_results = await self._vector_retrieval(query)
```

### 6. Dependency Injection (for testability)
```python
# ✅ CORRECT
class GraphRAGEngine:
    def __init__(
        self,
        neo4j_client: Neo4jClient,
        vector_store: VectorStore,
        temporal_graph: TemporalGraph,
    ) -> None:

# ❌ WRONG — untestable (can't mock)
class GraphRAGEngine:
    def __init__(self) -> None:
        self.neo4j_client = Neo4jClient()  # direct instantiation
```

### 7. Graceful Degradation — Required Fallback Patterns

| Service Down | Required Fallback | Log Message |
|---|---|---|
| Neo4j | Use vector-only RAG | `logger.warning("Neo4j unavailable, falling back to vector-only RAG")` |
| FinSage checkpoint | Use GPT-4o with analyst prompt | `logger.info("FinSage checkpoint not found, using GPT-4o fallback")` |
| Audio file | Run slides + text only | `logger.info("No audio provided, running text+slides only pipeline")` |
| ViT checkpoint | Use GPT-4 Vision API | `logger.info("ViT checkpoint not found, using GPT-4 Vision fallback")` |

### 8. Tenacity for External Calls
```python
from tenacity import retry, stop_after_attempt, wait_exponential

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    reraise=True,
)
async def _call_openai(self, prompt: str) -> str:
    ...
```

---

## Validation Checklist

Run **after completing all 11 phases**:

### Infrastructure
- [ ] `docker compose up --build` — no errors, all 4 services start
- [ ] `docker compose ps` — all services show "healthy"

### API Smoke Tests
```bash
# Health
curl http://localhost:8000/health/ping
# Expected: {"ping": "pong"}

curl http://localhost:8000/health
# Expected: {"status": "healthy", "neo4j": true, ...}

# RAG
curl -X POST http://localhost:8000/api/v1/rag/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is TCS revenue in FY2023?"}'
# Expected: {"answer": "...", "sources": [...], "routing_used": "graph", ...}

# FinSage
curl -X POST http://localhost:8000/api/v1/finsage/analyze \
  -H "Content-Type: application/json" \
  -d '{"query": "Analyze HDFC Bank asset quality"}'
# Expected: {"analysis": "...", "model_used": "..."}

# SynergyCrew (fires background job)
curl -X POST http://localhost:8000/api/v1/crew/evaluate-target \
  -H "Content-Type: application/json" \
  -d '{"acquirer_ticker": "RELIANCE.NS", "target_ticker": "TCS.NS"}'
# Expected: {"job_id": "...", "status": "started", "ws_url": "..."}
```

### Code Quality
```bash
pytest tests/ -v            # ≥ 80% tests pass, ≥ 80% coverage
ruff check src/             # 0 errors
black --check src/          # 0 formatting issues
python -c "from src.api.main import app"  # no circular imports
```

### Data & Scripts
```bash
python scripts/setup_neo4j.py   # creates schema + sample data without errors
```

---

## Common Failure Modes

| Symptom | Likely Cause | Fix |
|---|---|---|
| `ImportError: cannot import name X from src.data.schemas` | Missing schema class | Add to `schemas.py`, update `__all__` |
| `pydantic_settings.env_settings.EnvSettingsError` | Missing `.env` file | `cp .env.example .env` |
| `neo4j.exceptions.AuthError` | Wrong Neo4j credentials | Check `NEO4J_PASSWORD` in `.env` |
| `RuntimeError: FAISS index not found` | Index not built | Run `make build-index` |
| `WeasyPrint: cairo not found` | Missing system library | Install `libcairo2` (in Dockerfile) |
| Circular import on `from src.api.main import app` | Schemas imported at module level before ready | Move all model imports inside functions |
