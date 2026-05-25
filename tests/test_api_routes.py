"""Tests for API Routes."""

from __future__ import annotations

import pytest


def test_health_ping(test_client):
    """GET /health/ping should return pong."""
    resp = test_client.get("/health/ping")
    assert resp.status_code == 200
    assert resp.json() == {"ping": "pong"}


def test_health_returns_ok(test_client):
    """GET /health should return healthy status."""
    resp = test_client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "healthy"
    assert data["version"] == "1.0.0"


def test_root_returns_service_info(test_client):
    """GET / should return service info."""
    resp = test_client.get("/")
    assert resp.status_code == 200
    assert "QuantaCore" in resp.json()["service"]


def test_rag_503_when_not_initialised(test_client):
    """RAG returns 503 when engine is not ready."""
    resp = test_client.post("/api/v1/rag/query", json={"query": "test"})
    assert resp.status_code == 503


def test_finsage_503_when_not_initialised(test_client):
    """FinSage returns 503 when engine is not ready."""
    resp = test_client.post("/api/v1/finsage/analyze", json={"query": "test"})
    assert resp.status_code == 503


def test_crew_accepts_request(test_client):
    """Crew endpoint accepts and queues evaluation."""
    resp = test_client.post(
        "/api/v1/crew/evaluate-target",
        json={"acquirer_ticker": "RELIANCE.NS", "target_ticker": "TCS.NS"},
    )
    assert resp.status_code == 200
    assert resp.json()["status"] == "accepted"


def test_data_ingest_validates_input(test_client):
    """Data ingest validates fiscal year format."""
    resp = test_client.post(
        "/api/v1/data/ingest",
        json={"ticker": "TCS.NS", "fiscal_year": "INVALID", "document_type": "annual_report"},
    )
    assert resp.status_code == 422
