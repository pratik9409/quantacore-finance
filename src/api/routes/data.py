"""QuantaCore API — Data Ingestion Routes."""

from __future__ import annotations

__all__ = ["router"]

from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, HTTPException
from loguru import logger

if TYPE_CHECKING:
    from src.data.schemas import IngestRequest

router = APIRouter(prefix="/api/v1/data", tags=["Data"])


@router.post("/ingest")
async def ingest_data(request: IngestRequest) -> dict[str, Any]:
    """Trigger data ingestion pipeline for a company.

    Args:
        request: Ingestion parameters.

    Returns:
        Ingestion status.
    """
    logger.info("Data ingestion: {t} {fy}", t=request.ticker, fy=request.fiscal_year)

    try:
        from src.data.fetchers.yfinance_fetcher import YFinanceFetcher

        fetcher = YFinanceFetcher()
        fundamentals = fetcher.fetch_fundamentals(request.ticker)

        return {
            "status": "completed",
            "ticker": request.ticker,
            "fiscal_year": request.fiscal_year,
            "company_name": fundamentals.name,
            "metrics_fetched": sum(
                1
                for field in ["revenue", "ebitda", "net_income", "free_cash_flow"]
                if getattr(fundamentals, field, None) is not None
            ),
        }
    except Exception as exc:
        logger.error("Ingestion failed: {e}", e=exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
