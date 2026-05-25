# Knowledge Layer — Phase 2 Specs

Build in order: `neo4j_client.py` → `temporal_graph.py` → `vector_store.py` → `graph_rag_engine.py`

---

## neo4j_client.py

Async Neo4j client with connection pool management.

**Required methods:**

| Method | Signature | Notes |
|---|---|---|
| `execute_query` | `async (cypher: str, params: dict) -> list[dict]` | Read queries |
| `execute_write` | `async (cypher: str, params: dict) -> None` | Write queries |
| `health_check` | `async () -> bool` | Ping Neo4j |
| `setup_schema` | `async () -> None` | Create constraints + indexes (see below) |
| `close` | `async () -> None` | Close driver |

**Context manager**: Implement `__aenter__` / `__aexit__`.

**Retry**: Use `tenacity` — 3 retries, exponential backoff, retry on `ServiceUnavailable`.

**`setup_schema()` Cypher** (run all at startup):
```cypher
CREATE CONSTRAINT company_name IF NOT EXISTS FOR (c:Company) REQUIRE c.name IS UNIQUE
CREATE CONSTRAINT metric_type IF NOT EXISTS FOR (m:Metric) REQUIRE m.type IS UNIQUE
CREATE INDEX company_ticker IF NOT EXISTS FOR (c:Company) ON (c.ticker)
CREATE INDEX metric_fact_date IF NOT EXISTS FOR ()-[r:HAD_METRIC]-() ON (r.fiscal_year)
```

**Driver**: `neo4j.AsyncGraphDatabase.driver(uri, auth=(username, password))`

---

## temporal_graph.py

Temporal fact storage and retrieval engine.

### Dataclasses

```python
@dataclass
class TemporalFact:
    company: str        # ticker symbol
    metric_type: str    # e.g. "Revenue", "EBITDA", "NPA_Ratio"
    value: float
    unit: str           # e.g. "INR_Cr", "USD_Mn", "percent"
    fiscal_year: str    # e.g. "FY2023"
    valid_from: str     # ISO date e.g. "2023-04-01"
    valid_to: str       # ISO date e.g. "2024-03-31"
    source_document: str
    confidence: float   # 0.0 to 1.0

@dataclass
class CompanyNode:
    ticker: str
    name: str
    sector: str
    market_cap: float
    listing_exchange: str  # "NSE" or "BSE"

@dataclass
class LeadershipChange:
    company: str
    role: str           # "CEO", "CFO", "MD"
    person_name: str
    effective_date: str  # ISO date
    departure_date: str | None
    change_type: str    # "appointment", "resignation", "retirement"
```

### Methods

**`store_fact(fact: TemporalFact) -> None`**
```cypher
MERGE (c:Company {ticker: $ticker})
MERGE (m:Metric {type: $metric_type})
CREATE (c)-[:HAD_METRIC {
    value: $value, unit: $unit, fiscal_year: $fiscal_year,
    valid_from: $valid_from, valid_to: $valid_to,
    source: $source, confidence: $confidence
}]->(m)
```

**`get_metric_history(ticker, metric_type, from_year=None, to_year=None) -> list[TemporalFact]`**
```cypher
MATCH (c:Company {ticker: $ticker})-[r:HAD_METRIC]->(m:Metric {type: $metric_type})
WHERE r.fiscal_year >= $from_year AND r.fiscal_year <= $to_year
RETURN r, c, m ORDER BY r.fiscal_year
```

**`get_current_metric(ticker, metric_type) -> TemporalFact | None`**
— Returns the fact with the most recent `fiscal_year`.

**`get_leadership_changes(ticker, since_date=None) -> list[LeadershipChange]`**
```cypher
MATCH (c:Company {ticker: $ticker})-[r:HAD_LEADER]->(p:Person)
WHERE r.effective_date >= $since_date
RETURN r, c, p ORDER BY r.effective_date DESC
```

**`detect_metric_changes(ticker, metric_type) -> list[dict]`**
— Returns `{fiscal_year, previous_value, new_value, pct_change}` for each YoY change.

**`cross_company_comparison(tickers, metric_type, fiscal_year) -> list[dict]`**
— Side-by-side metric values for multiple companies in the same year.

**`generate_timeline_cypher(query: str) -> str`**
— Calls GPT-4o-mini to convert a natural language query to Cypher.

System prompt for GPT call:
```
You are a Cypher expert. Generate Neo4j Cypher that respects temporal validity.
Available node labels: Company, Metric, Person.
Relationship types: HAD_METRIC (properties: value, unit, fiscal_year, valid_from, valid_to),
                    HAD_LEADER (properties: role, effective_date, departure_date).
Always filter by temporal properties when time is mentioned in the query.
Return ONLY the Cypher query, no explanation.
```

---

## vector_store.py

FAISS-backed vector store using `sentence-transformers`.

**Model**: `sentence-transformers/all-MiniLM-L6-v2` (384-dim, fast)

**Required methods:**

| Method | Signature | Notes |
|---|---|---|
| `add_documents` | `(docs: list[Document]) -> None` | Embed + upsert |
| `similarity_search` | `async (query: str, k: int = 5) -> list[Document]` | Top-k retrieval |
| `save_index` | `(path: Path) -> None` | Persist to disk |
| `load_index` | `(path: Path) -> None` | Load from disk |

**Document schema**: Use `langchain_core.documents.Document` (has `page_content` + `metadata`).

**Chunking**: Split documents into 512-token chunks with 50-token overlap before embedding.

---

## graph_rag_engine.py

LangGraph orchestrator combining Neo4j temporal graph queries with FAISS vector search.

### State

```python
class RAGState(TypedDict):
    query: str
    temporal_intent: dict          # see intent_classifier output below
    graph_results: list[dict]      # from Neo4j
    vector_results: list[Document] # from FAISS
    reranked_results: list[dict]   # merged and reranked
    answer: str
    sources: list[dict]            # citations with dates and source documents
    routing_reason: str            # why graph vs vector was chosen
```

### Nodes

**`intent_classifier(state) -> dict`**
— Calls GPT-4o-mini to extract temporal intent.
— Returns: `{has_specific_date: bool, date_range: [from, to], is_leadership_query: bool, is_comparison: bool, tickers: list[str], metric_type: str}`

**`temporal_router(state) -> Literal["graph_node", "vector_node", "hybrid_node"]`**
— Rules:
  - `has_specific_date OR is_leadership_query` → `"graph_node"`
  - `is_comparison` with multiple years → `"hybrid_node"`
  - anything else → `"vector_node"`

**`graph_retrieval_node(state) -> dict`**
— Calls `temporal_graph.generate_timeline_cypher(query)` → executes on Neo4j → formats results.

**`vector_retrieval_node(state) -> dict`**
— Queries FAISS with query embedding → returns top-k document chunks.

**`hybrid_retrieval_node(state) -> dict`**
— Runs graph + vector retrieval in parallel via `asyncio.gather()`.

**`result_merger_node(state) -> dict`**
— Merges graph + vector results, deduplicates by source, ranks by relevance + recency.

**`synthesis_node(state) -> dict`**
— Calls GPT-4o to produce the final answer.
— System prompt: "Cite sources with dates. Be explicit about temporal validity — state WHEN each fact was true. Flag if data is incomplete or if you're relying on inference."

### Graph Topology

```
intent_classifier → temporal_router
temporal_router → {graph_retrieval_node | vector_retrieval_node | hybrid_retrieval_node}
all retrieval nodes → result_merger_node → synthesis_node → END
```

Compile with `StateGraph(RAGState)` and `.compile()`. Expose as `graph_rag_engine.astream(inputs)`.
