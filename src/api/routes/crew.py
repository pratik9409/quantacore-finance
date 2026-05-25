"""QuantaCore API — SynergyCrew M&A Routes."""

from __future__ import annotations

__all__ = ["router"]

import uuid
from typing import Any

from fastapi import APIRouter, BackgroundTasks, HTTPException
from loguru import logger

from src.data.schemas import CrewEvaluationRequest, CrewEvaluationResponse

router = APIRouter(prefix="/api/v1/crew", tags=["SynergyCrew"])

_TASK_RESULTS: dict[str, dict[str, Any]] = {}


@router.post("/evaluate-target", response_model=CrewEvaluationResponse)
async def evaluate_target(
    request: CrewEvaluationRequest,
    background_tasks: BackgroundTasks,
) -> CrewEvaluationResponse:
    """Start M&A target evaluation as a background task.

    Args:
        request: Evaluation request with acquirer and target tickers.
        background_tasks: FastAPI background task manager.

    Returns:
        Accepted response with task ID.
    """
    from src.config import get_settings

    settings = get_settings()
    if not settings.enable_crew_ma:
        raise HTTPException(status_code=503, detail="SynergyCrew M&A is disabled")

    task_id = str(uuid.uuid4())

    logger.info(
        "M&A evaluation queued: {a} → {t} (task={id})",
        a=request.acquirer_ticker,
        t=request.target_ticker,
        id=task_id,
    )

    background_tasks.add_task(
        _run_evaluation,
        task_id,
        request.acquirer_ticker,
        request.target_ticker,
    )

    return CrewEvaluationResponse(
        status="accepted",
        task_id=task_id,
        message=f"M&A evaluation started for {request.acquirer_ticker} → {request.target_ticker}",
    )


@router.get("/task/{task_id}")
async def get_task_status(task_id: str) -> dict[str, Any]:
    """Check status of a running M&A evaluation task.

    Args:
        task_id: UUID of the task.

    Returns:
        Task status and results if complete.
    """
    if task_id not in _TASK_RESULTS:
        return {"status": "running", "task_id": task_id}
    return _TASK_RESULTS[task_id]


async def _run_evaluation(
    task_id: str,
    acquirer: str,
    target: str,
) -> None:
    """Background task to run the M&A evaluation crew."""
    try:
        from src.crew.crew import MAEvaluationCrew

        crew = MAEvaluationCrew()
        report = await crew.evaluate_target(acquirer, target)

        _TASK_RESULTS[task_id] = {
            "status": "completed",
            "task_id": task_id,
            "report": {
                "executive_summary": report.executive_summary,
                "recommendation": report.overall_recommendation,
                "execution_time": report.execution_time_seconds,
            },
        }
        logger.info("M&A evaluation completed: {id}", id=task_id)

    except Exception as exc:
        logger.error("M&A evaluation failed: {e}", e=exc)
        _TASK_RESULTS[task_id] = {
            "status": "failed",
            "task_id": task_id,
            "error": str(exc),
        }
