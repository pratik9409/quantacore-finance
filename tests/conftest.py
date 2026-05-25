"""QuantaCore Test Suite — Shared Fixtures."""

from __future__ import annotations

import os
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

os.environ.setdefault("OPENAI_API_KEY", "sk-test-key")
os.environ.setdefault("NEO4J_URI", "bolt://localhost:7687")
os.environ.setdefault("NEO4J_PASSWORD", "test")
os.environ.setdefault("WANDB_API_KEY", "")
os.environ.setdefault("HF_TOKEN", "")
os.environ.setdefault("APP_ENV", "development")


@pytest.fixture
def mock_settings():
    """Return a mock Settings instance."""
    from src.config import Settings
    return Settings(
        openai_api_key="sk-test-key",
        neo4j_uri="bolt://localhost:7687",
        neo4j_username="neo4j",
        neo4j_password="test",
        app_env="development",
        enable_crew_ma=True,
    )


@pytest.fixture
def neo4j_client():
    """Return a mock Neo4j client."""
    client = MagicMock()
    client.execute_query = AsyncMock(return_value=[])
    client.execute_write = AsyncMock(return_value=None)
    client.connect = AsyncMock()
    client.close = AsyncMock()
    client.setup_schema = AsyncMock()
    client.health_check = AsyncMock(return_value={"status": "healthy"})
    return client


@pytest.fixture
def sample_temporal_fact():
    """Return a sample TemporalFact for HDFC Bank NPA."""
    from src.data.schemas import TemporalFact
    return TemporalFact(
        company="HDFC Bank",
        ticker="HDFCBANK.NS",
        metric_type="NPA_Ratio",
        value=1.17,
        unit="percent",
        fiscal_year="FY2022",
        valid_from="2022-04-01",
        valid_to=None,
        source_document="annual_report_fy2022",
        confidence=0.95,
    )


@pytest.fixture
def sample_company_fundamentals():
    """Return sample CompanyFundamentals for TCS."""
    from src.data.schemas import CompanyFundamentals
    return CompanyFundamentals(
        ticker="TCS.NS",
        name="Tata Consultancy Services",
        sector="Technology",
        market_cap=1350000,
        revenue=240893,
        ebitda=64641,
        net_income=46099,
        free_cash_flow=38500,
        total_debt=5200,
        total_equity=85000,
        enterprise_value=1320000,
        eps=125.4,
        roe=0.52,
        gross_margin=0.42,
        ebitda_margin=0.268,
        pe_ratio=29.5,
        ev_ebitda=20.4,
        fiscal_year="FY2024",
        employee_count=614795,
    )


@pytest.fixture
def faiss_index():
    """Return a small real FAISS index with 5 test vectors."""
    import faiss
    dim = 384
    index = faiss.IndexFlatIP(dim)
    vectors = np.random.rand(5, dim).astype(np.float32)
    faiss.normalize_L2(vectors)
    index.add(vectors)
    return index


@pytest.fixture
def test_client(mock_settings):
    """Return a FastAPI TestClient with mocked services."""
    from fastapi.testclient import TestClient

    with patch("src.api.main._rag_engine", None), \
         patch("src.api.main._finsage_engine", None), \
         patch("src.config.get_settings", return_value=mock_settings):
        from src.api.main import app
        client = TestClient(app, raise_server_exceptions=False)
        yield client


@pytest.fixture
def sample_acoustic_features():
    """Return sample AcousticFeatures."""
    from src.data.schemas import AcousticFeatures
    return AcousticFeatures(
        pause_rate=3.5, speech_rate_variance=15.2,
        filler_density=2.1, pitch_variance=450.0,
        qa_hesitation_delta=1.8, answer_latency=2.3,
    )


@pytest.fixture
def sample_slide_features():
    """Return sample SlideFeatures."""
    from src.data.schemas import SlideFeatures
    return SlideFeatures(
        forward_ratio=0.35, guidance_present=True,
        visual_complexity=0.6, hidden_metrics=2, total_slides=20,
    )


@pytest.fixture
def sample_text_features():
    """Return sample TextFeatures."""
    from src.data.schemas import TextFeatures
    return TextFeatures(
        hedging_density=3.2, guidance_confidence=0.65,
        script_qa_consistency=0.78, negative_language_acceleration=0.8,
    )


@pytest.fixture(autouse=True)
def mock_transformers_pipeline():
    """Mock transformers.pipeline globally for all tests."""
    with patch("transformers.pipeline") as mock_pipeline:
        mock_pipe_instance = MagicMock()
        
        def side_effect(inputs, *args, **kwargs):
            if isinstance(inputs, str):
                return [{"label": "neutral", "score": 0.5}]
            return [{"label": "neutral", "score": 0.5} for _ in inputs]
            
        mock_pipe_instance.side_effect = side_effect
        mock_pipeline.return_value = mock_pipe_instance
        yield mock_pipeline
