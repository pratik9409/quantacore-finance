"""QuantaCore API — FinSage Analysis Routes."""

from __future__ import annotations

__all__ = ["router"]

from fastapi import APIRouter, HTTPException
from loguru import logger

from src.data.schemas import FinSageRequest, FinSageResponse

router = APIRouter(prefix="/api/v1/finsage", tags=["FinSage"])


@router.post("/analyze", response_model=FinSageResponse)
async def finsage_analyze(request: FinSageRequest) -> FinSageResponse:
    """Generate institutional-quality financial analysis.

    Args:
        request: Analysis request with query and context.

    Returns:
        FinSageResponse with analysis text and metadata.
    """
    from src.api.main import get_finsage_engine

    engine = get_finsage_engine()
    if engine is None:
        raise HTTPException(status_code=503, detail="FinSage engine not initialised")

    logger.info("FinSage analysis: {q}", q=request.query[:100])

    try:
        analysis = await engine.analyze(
            query=request.query,
            context=request.context,
        )

        return FinSageResponse(
            analysis=analysis if isinstance(analysis, str) else str(analysis),
            data_sources=[],
            model_used=engine.model_identifier,
            tokens_used=len(str(analysis).split()) * 2,
        )
    except ConnectionError as exc:
        logger.error("FinSage analysis failed: {e}", e=exc)
        raise HTTPException(status_code=502, detail=str(exc)) from exc
