"""Tests for VectorStore."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from src.knowledge.vector_store import VectorStore


@pytest.fixture
def vector_store(mock_settings):
    return VectorStore(mock_settings)


def test_add_and_search(vector_store):
    """Add documents and verify search returns relevant results."""
    texts = [
        "TCS reported revenue of INR 240893 Cr in FY2024",
        "HDFC Bank NPA ratio improved to 1.12% in FY2023",
        "Infosys raised guidance for FY2024",
        "Reliance Jio subscriber count crossed 450 million",
        "ICICI Bank ROA of 2.35% is best in class",
    ]
    vector_store.add_documents(texts)
    assert vector_store.total_documents == 5

    results = vector_store.search("What is TCS revenue?", top_k=3)
    assert len(results) > 0
    assert any("TCS" in r["text"] for r in results)


def test_save_and_load(vector_store):
    """Save index to disk and reload it."""
    texts = ["Test document about financial analysis"]
    vector_store.add_documents(texts)

    with tempfile.TemporaryDirectory() as tmp:
        vector_store.save(Path(tmp))

        new_store = VectorStore(vector_store._settings)
        new_store.load(Path(tmp))
        assert new_store.total_documents == 1


def test_empty_search(vector_store):
    """Searching an empty index returns no results."""
    results = vector_store.search("test query")
    assert results == []


def test_add_with_metadata(vector_store):
    """Documents with metadata are stored and retrievable."""
    texts = ["Financial report for Q3"]
    metadatas = [{"source": "annual_report.pdf", "page": 5}]
    vector_store.add_documents(texts, metadatas)

    results = vector_store.search("Q3 report", top_k=1)
    assert len(results) == 1
    assert results[0]["metadata"]["source"] == "annual_report.pdf"
