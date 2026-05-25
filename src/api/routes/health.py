"""QuantaCore API — Health Check Routes."""

from __future__ import annotations

__all__ = ["router"]

import time

from fastapi import APIRouter

from src.data.schemas import HealthResponse

router = APIRouter(tags=["Health"])

_START_TIME = time.time()


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Full system health check.

    Returns:
        HealthResponse with service statuses.
    """
    from src.config import get_settings

    settings = get_settings()

    services: dict[str, str] = {
        "api": "healthy",
        "temporal_rag": "enabled" if settings.enable_temporal_rag else "disabled",
        "finsage": "enabled" if settings.enable_finsage else "disabled",
        "crew_ma": "enabled" if settings.enable_crew_ma else "disabled",
        "earnings_alpha": "enabled" if settings.enable_earnings_alpha else "disabled",
    }

    return HealthResponse(
        status="healthy",
        version="1.0.0",
        environment=settings.app_env,
        services=services,
        uptime_seconds=round(time.time() - _START_TIME, 2),
    )


@router.get("/health/ping")
async def ping() -> dict[str, str]:
    """Simple liveness probe.

    Returns:
        Pong response.
    """
    return {"ping": "pong"}
