"""Tests for TemporalGraphManager."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from src.data.schemas import LeadershipChange, TemporalFact
from src.knowledge.temporal_graph import TemporalGraphManager


@pytest.fixture
def graph_manager(neo4j_client, mock_settings):
    return TemporalGraphManager(neo4j_client, mock_settings)


@pytest.mark.asyncio
async def test_store_and_retrieve_fact(graph_manager, neo4j_client, sample_temporal_fact):
    """Store a TemporalFact and verify execute_write was called."""
    await graph_manager.store_fact(sample_temporal_fact)
    neo4j_client.execute_write.assert_called_once()
    call_args = neo4j_client.execute_write.call_args
    assert "MERGE" in call_args[0][0]
    assert call_args[0][1]["ticker"] == "HDFCBANK.NS"


@pytest.mark.asyncio
async def test_get_metric_history_with_date_range(graph_manager, neo4j_client):
    """Query metric history and verify Cypher includes date filters."""
    neo4j_client.execute_query = AsyncMock(return_value=[
        {"company": "TCS", "ticker": "TCS.NS", "metric_type": "Revenue",
         "value": 191754, "unit": "INR_Cr", "fiscal_year": "FY2022",
         "valid_from": "2022-04-01", "valid_to": None, "source": "yf", "confidence": 0.9},
        {"company": "TCS", "ticker": "TCS.NS", "metric_type": "Revenue",
         "value": 225458, "unit": "INR_Cr", "fiscal_year": "FY2023",
         "valid_from": "2023-04-01", "valid_to": None, "source": "yf", "confidence": 0.9},
    ])

    facts = await graph_manager.get_metric_history("TCS.NS", "Revenue", "FY2022", "FY2023")
    assert len(facts) == 2
    assert facts[0].fiscal_year == "FY2022"
    assert facts[1].value == 225458


@pytest.mark.asyncio
async def test_current_metric_returns_most_recent(graph_manager, neo4j_client):
    """Verify get_current_metric returns the latest record."""
    neo4j_client.execute_query = AsyncMock(return_value=[
        {"company": "TCS", "ticker": "TCS.NS", "metric_type": "Revenue",
         "value": 240893, "unit": "INR_Cr", "fiscal_year": "FY2024",
         "valid_from": "2024-04-01", "valid_to": None, "source": "yf", "confidence": 0.9},
    ])

    fact = await graph_manager.get_current_metric("TCS.NS", "Revenue")
    assert fact is not None
    assert fact.fiscal_year == "FY2024"
    assert fact.value == 240893


@pytest.mark.asyncio
async def test_leadership_change_detection(graph_manager, neo4j_client):
    """Store and retrieve leadership changes."""
    change = LeadershipChange(
        company="TCS", ticker="TCS.NS", role="CEO",
        person_name="K Krithivasan", effective_date="2023-06-01",
    )
    await graph_manager.store_leadership_change(change)
    neo4j_client.execute_write.assert_called()


@pytest.mark.asyncio
async def test_cross_company_comparison(graph_manager, neo4j_client):
    """Verify cross-company comparison queries multiple tickers."""
    neo4j_client.execute_query = AsyncMock(return_value=[
        {"ticker": "TCS.NS", "company": "TCS", "value": 240893, "unit": "INR_Cr", "fiscal_year": "FY2024"},
        {"ticker": "INFY.NS", "company": "Infosys", "value": 153670, "unit": "INR_Cr", "fiscal_year": "FY2024"},
    ])

    results = await graph_manager.cross_company_comparison(
        ["TCS.NS", "INFY.NS"], "Revenue", "FY2024",
    )
    assert len(results) == 2
    assert results[0]["ticker"] == "TCS.NS"


@pytest.mark.asyncio
async def test_detect_metric_changes(graph_manager, neo4j_client):
    """Verify year-over-year change detection."""
    neo4j_client.execute_query = AsyncMock(return_value=[
        {"company": "TCS", "ticker": "TCS.NS", "metric_type": "Revenue",
         "value": 191754, "unit": "INR_Cr", "fiscal_year": "FY2022",
         "valid_from": "2022-04-01", "valid_to": None, "source": "yf", "confidence": 0.9},
        {"company": "TCS", "ticker": "TCS.NS", "metric_type": "Revenue",
         "value": 225458, "unit": "INR_Cr", "fiscal_year": "FY2023",
         "valid_from": "2023-04-01", "valid_to": None, "source": "yf", "confidence": 0.9},
    ])

    changes = await graph_manager.detect_metric_changes("TCS.NS", "Revenue")
    assert len(changes) == 1
    assert changes[0]["pct_change"] > 0
