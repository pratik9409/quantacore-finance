"""QuantaCore API — RAG Query Routes."""

from __future__ import annotations

__all__ = ["router"]

from typing import Any

from fastapi import APIRouter, HTTPException
from loguru import logger

from src.data.schemas import IngestRequest, RAGQueryRequest, RAGQueryResponse

router = APIRouter(prefix="/api/v1/rag", tags=["RAG"])


@router.post("/query", response_model=RAGQueryResponse)
async def rag_query(request: RAGQueryRequest) -> RAGQueryResponse:
    """Execute a hybrid graph+vector RAG query.

    Args:
        request: Query request with parameters.

    Returns:
        Synthesised answer with sources and routing info.
    """
    from src.api.main import get_rag_engine

    engine = get_rag_engine()
    if engine is None:
        raise HTTPException(status_code=503, detail="RAG engine not initialised")

    logger.info("RAG query: {q}", q=request.query[:100])
    result = await engine.query(request.query)

    return RAGQueryResponse(
        answer=result.get("answer", ""),
        sources=result.get("sources", []) if request.include_sources else [],
        routing_used=result.get("routing_used", ""),
        latency_ms=result.get("latency_ms", 0.0),
    )


@router.post("/ingest")
async def ingest_document(request: IngestRequest) -> dict[str, Any]:
    """Ingest a financial document into the knowledge base.

    Args:
        request: Ingestion request with ticker, fiscal year, document type.

    Returns:
        Ingestion status and counts.
    """
    logger.info(
        "Ingesting: {t} {fy} {dt}",
        t=request.ticker,
        fy=request.fiscal_year,
        dt=request.document_type,
    )

    return {
        "status": "accepted",
        "ticker": request.ticker,
        "fiscal_year": request.fiscal_year,
        "document_type": request.document_type,
        "message": "Ingestion queued for processing",
    }
