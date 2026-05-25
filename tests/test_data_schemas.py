"""Tests for Data Schemas."""

from __future__ import annotations

import pytest

from src.data.schemas import (
    CompanyFundamentals,
    EarningsSignal,
    MAReport,
    RAGQueryRequest,
    TemporalFact,
    FinSageRequest,
    IngestRequest,
    SignalStrength,
)


def test_temporal_fact_creation():
    """TemporalFact should store all fields correctly."""
    fact = TemporalFact(
        company="TCS", ticker="TCS.NS", metric_type="Revenue",
        value=240893, unit="INR_Cr", fiscal_year="FY2024",
        valid_from="2024-04-01",
    )
    assert fact.value == 240893
    assert fact.valid_to is None
    assert fact.confidence == 1.0


def test_company_fundamentals_none_handling():
    """CompanyFundamentals should handle None fields."""
    cf = CompanyFundamentals(ticker="TEST.NS")
    assert cf.revenue is None
    assert cf.ebitda is None
    assert cf.name == ""


def test_earnings_signal_default():
    """EarningsSignal should have sensible defaults."""
    signal = EarningsSignal()
    assert signal.revision_probability == 0.0
    assert signal.signal_strength == SignalStrength.NEUTRAL


def test_rag_query_request_validation():
    """RAGQueryRequest should validate input constraints."""
    req = RAGQueryRequest(query="test query")
    assert req.include_sources is True
    assert req.top_k == 5

    with pytest.raises(Exception):
        RAGQueryRequest(query="")  # min_length=1


def test_finsage_request_mode_validation():
    """FinSageRequest should validate mode values."""
    req = FinSageRequest(query="test", mode="analysis")
    assert req.mode == "analysis"

    with pytest.raises(Exception):
        FinSageRequest(query="test", mode="invalid")


def test_ingest_request_fiscal_year_pattern():
    """IngestRequest should validate fiscal year pattern."""
    req = IngestRequest(ticker="TCS.NS", fiscal_year="FY2024")
    assert req.fiscal_year == "FY2024"

    with pytest.raises(Exception):
        IngestRequest(ticker="TCS.NS", fiscal_year="2024")


def test_ma_report_defaults():
    """MAReport should have empty defaults."""
    report = MAReport()
    assert report.acquirer_ticker == ""
    assert report.valuations == []
    assert report.synergies == []
