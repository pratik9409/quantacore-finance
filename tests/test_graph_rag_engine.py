"""Tests for GraphRAGEngine."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.knowledge.graph_rag_engine import GraphRAGEngine


@pytest.fixture
def rag_engine(neo4j_client, mock_settings):
    from src.knowledge.vector_store import VectorStore
    vs = VectorStore(mock_settings)
    vs.add_documents(["TCS revenue was 240893 Cr in FY2024"])
    return GraphRAGEngine(neo4j_client, vs, mock_settings)


def test_temporal_router_graph_for_date_query(rag_engine):
    """Temporal queries should route to graph retrieval."""
    state = {
        "query": "What was TCS revenue in FY2023?",
        "temporal_intent": {"has_specific_date": True, "is_leadership_query": False, "is_comparison": False, "date_range": None},
    }
    result = rag_engine._temporal_router(state)
    assert result == "graph_retrieval"


def test_temporal_router_vector_for_general_query(rag_engine):
    """General queries should route to vector retrieval."""
    state = {
        "query": "Tell me about TCS",
        "temporal_intent": {"has_specific_date": False, "is_leadership_query": False, "is_comparison": False, "date_range": None},
    }
    result = rag_engine._temporal_router(state)
    assert result == "vector_retrieval"


def test_temporal_router_hybrid_for_comparison(rag_engine):
    """Comparison queries with date ranges should route to hybrid."""
    state = {
        "query": "Compare TCS and Infosys revenue over 3 years",
        "temporal_intent": {"has_specific_date": False, "is_leadership_query": False, "is_comparison": True, "date_range": ["FY2022", "FY2024"]},
    }
    result = rag_engine._temporal_router(state)
    assert result == "hybrid_retrieval"


def test_temporal_router_leadership_query(rag_engine):
    """Leadership queries should route to graph."""
    state = {
        "query": "Who is the CEO of TCS?",
        "temporal_intent": {"has_specific_date": False, "is_leadership_query": True, "is_comparison": False, "date_range": None},
    }
    result = rag_engine._temporal_router(state)
    assert result == "graph_retrieval"
