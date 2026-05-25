# Tests — Phase 10 Specs

**Goal**: All tests pass without real API keys or database connections. Mock all external services.

---

## conftest.py — Shared Fixtures

```python
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from fastapi.testclient import TestClient
import numpy as np
import faiss

@pytest.fixture
def neo4j_client():
    """Mock Neo4j client — no real DB connection."""
    client = AsyncMock()
    client.execute_query.return_value = []
    client.execute_write.return_value = None
    client.health_check.return_value = True
    return client

@pytest.fixture
def faiss_index():
    """Real tiny FAISS index with 5 test vectors (384-dim)."""
    dim = 384
    index = faiss.IndexFlatL2(dim)
    vectors = np.random.randn(5, dim).astype("float32")
    index.add(vectors)
    return index

@pytest.fixture
def sample_company_fundamentals():
    """CompanyFundamentals for TCS with realistic FY2023 data."""
    from src.data.schemas import CompanyFundamentals
    return CompanyFundamentals(
        ticker="TCS.NS",
        name="Tata Consultancy Services",
        sector="Technology",
        market_cap=1_400_000.0,   # INR Cr
        revenue=225_458.0,         # INR Cr
        ebitda=58_000.0,
        net_income=42_147.0,
        fcf=38_000.0,
        total_debt=5_000.0,
        equity=96_000.0,
        eps=114.0,
        ebitda_margin=25.7,
        fiscal_year="FY2023",
    )

@pytest.fixture
def sample_temporal_fact():
    """TemporalFact for HDFC Bank NPA ratio FY2021."""
    from src.data.schemas import TemporalFact
    return TemporalFact(
        company="HDFCBANK.NS",
        metric_type="NPA_Ratio",
        value=1.32,
        unit="percent",
        fiscal_year="FY2021",
        valid_from="2021-04-01",
        valid_to="2022-03-31",
        source_document="HDFC_Bank_AR_2021.pdf",
        confidence=0.95,
    )

@pytest.fixture
def sample_earnings_call(tmp_path):
    """Paths to tiny test audio + PDF slide files."""
    # Create minimal PDF
    import fitz
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 50), "Q2FY2024 Results | Revenue: ₹25,000 Cr | FY2025 Guidance: 12-14% growth")
    pdf_path = tmp_path / "slides.pdf"
    doc.save(str(pdf_path))
    # Create minimal WAV (1 second of silence)
    import soundfile as sf
    import numpy as np
    audio_data = np.zeros(16000, dtype=np.float32)
    audio_path = tmp_path / "earnings.wav"
    sf.write(str(audio_path), audio_data, 16000)
    return {"audio": str(audio_path), "slides": str(pdf_path)}

@pytest.fixture
def test_client():
    """FastAPI TestClient with all external services mocked."""
    with patch("src.knowledge.neo4j_client.Neo4jClient") as mock_neo4j, \
         patch("src.finsage.inference.FinSageInference") as mock_finsage:
        mock_neo4j.return_value.health_check = AsyncMock(return_value=True)
        mock_finsage.return_value.analyze = AsyncMock(return_value="Mock analysis")
        from src.api.main import app
        return TestClient(app)
```

---

## test_temporal_graph.py

```python
async def test_store_and_retrieve_fact(neo4j_client, sample_temporal_fact):
    """Store a TemporalFact, retrieve it back, verify all fields match."""

async def test_get_metric_history_with_date_range(neo4j_client):
    """Store 5 years of Revenue data for TCS, query FY2021-FY2023, get exactly 3 results."""

async def test_current_metric_returns_most_recent(neo4j_client):
    """Store FY2021, FY2022, FY2023 metrics. get_current_metric returns FY2023."""

async def test_leadership_change_detection(neo4j_client):
    """Store 2 leadership changes (CEO + CFO). get_leadership_changes returns both with correct dates."""

async def test_cross_company_comparison(neo4j_client):
    """Store EBITDA_Margin for TCS, INFY, WIPRO in FY2023. cross_company_comparison returns 3 entries."""
```

---

## test_crew_tools.py

```python
def test_dcf_calculator_returns_valid_range():
    """Mock yfinance to return fixed FCF history. Run DCF. Verify output has all required keys."""
    # Expected keys: intrinsic_value, current_price, upside_pct, bear_case, bull_case, key_assumptions

def test_synergy_model_positive_synergies():
    """For any two companies with positive revenue, synergy model returns positive NPV."""

def test_regulatory_checker_cci_threshold_triggered():
    """Combined assets > 1000 Cr: cci_filing_required = True."""

def test_regulatory_checker_below_threshold():
    """Combined assets < 1000 Cr AND turnover < 3000 Cr: cci_filing_required = False."""
```

---

## test_api_routes.py

```python
def test_health_ping_returns_pong(test_client):
    response = test_client.get("/health/ping")
    assert response.status_code == 200
    assert response.json() == {"ping": "pong"}

def test_health_returns_service_status(test_client):
    response = test_client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "neo4j" in data
    assert "faiss" in data

def test_rag_query_returns_answer(test_client):
    """Mock RAG engine. Verify response has answer, sources, routing_used, latency_ms."""
    response = test_client.post("/api/v1/rag/query", json={"query": "What is TCS revenue in FY2023?"})
    assert response.status_code == 200
    data = response.json()
    assert "answer" in data
    assert "routing_used" in data

def test_finsage_analyze_returns_analysis(test_client):
    response = test_client.post("/api/v1/finsage/analyze",
        json={"query": "Analyze HDFC Bank asset quality", "context": ""})
    assert response.status_code == 200
    assert "analysis" in response.json()

def test_earnings_analyze_requires_slides(test_client):
    """Sending no files returns 422 validation error."""
    response = test_client.post("/api/v1/earnings/analyze", data={"ticker": "TCS.NS", "quarter": "Q2FY2024"})
    assert response.status_code == 422
```

---

## test_earnings_pipeline.py

```python
def test_audio_processor_extracts_features(sample_earnings_call):
    """Real audio file → AcousticFeatures with all 6 fields populated (no None)."""

def test_slide_scorer_forward_ratio_range(sample_earnings_call):
    """forward_ratio must be in [0.0, 1.0]."""

def test_text_analyzer_hedging_density_positive():
    """Text with 'we believe', 'approximately', 'subject to' → hedging_density > 0."""

def test_fusion_feature_vector_shape(sample_earnings_call):
    """build_feature_vector returns np.ndarray of shape (13,)."""

def test_fusion_predict_probability_range():
    """predict() returns EarningsSignal with revision_probability in [0.0, 1.0]."""
```

---

## pytest.ini

```ini
[pytest]
asyncio_mode = auto
testpaths = tests
addopts = --cov=src --cov-report=term-missing --cov-fail-under=80
log_cli = true
log_cli_level = WARNING
```
