"""QuantaCore API — FastAPI Application Entry Point.

Production-grade FastAPI application with lifespan management,
middleware, Prometheus instrumentation, and router registration.
"""

from __future__ import annotations

__all__ = ["app", "get_rag_engine", "get_finsage_engine"]

import time
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger

from src.config import get_settings

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

# ── Global state (initialised during lifespan) ──────────────────────────

_rag_engine: Any = None
_finsage_engine: Any = None


def get_rag_engine() -> Any:
    """Return the initialised RAG engine (or None)."""
    return _rag_engine


def get_finsage_engine() -> Any:
    """Return the initialised FinSage engine (or None)."""
    return _finsage_engine


# ── Lifespan ─────────────────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncGenerator[None, None]:
    """Manage application startup and shutdown.

    Initialises: Neo4j client, FAISS index, FinSage inference engine,
    Prometheus instrumentation, and loguru configuration.
    """
    global _rag_engine, _finsage_engine

    settings = get_settings()
    logger.info("Starting QuantaCore Financial Intelligence Platform")
    logger.info("Environment: {env}", env=settings.app_env)

    # ── Configure loguru ──
    if settings.is_production:
        logger.add(
            "logs/quantacore_{time}.log",
            rotation="100 MB",
            retention="30 days",
            serialize=True,
            level=settings.log_level,
        )

    # ── Initialise Knowledge Layer ──
    if settings.enable_temporal_rag:
        try:
            from src.knowledge.graph_rag_engine import GraphRAGEngine
            from src.knowledge.neo4j_client import Neo4jClient
            from src.knowledge.vector_store import VectorStore

            neo4j_client = Neo4jClient(settings)
            await neo4j_client.connect()
            await neo4j_client.setup_schema()

            vector_store = VectorStore(settings)
            if settings.faiss_index_path.exists():
                try:
                    vector_store.load()
                except FileNotFoundError:
                    logger.warning("No FAISS index found, starting with empty store")

            _rag_engine = GraphRAGEngine(neo4j_client, vector_store, settings)
            logger.info("RAG engine initialised")

        except Exception as exc:
            logger.warning("RAG engine init failed (non-fatal): {e}", e=exc)
            _rag_engine = None
    else:
        logger.info("TemporalFinRAG disabled by feature flag")

    # ── Initialise FinSage ──
    if settings.enable_finsage:
        try:
            from src.finsage.inference import FinSageInference

            checkpoint = settings.checkpoints_dir / "finsage" / "best"
            _finsage_engine = FinSageInference(
                checkpoint_path=checkpoint if checkpoint.exists() else None,
                settings=settings,
            )
            logger.info(
                "FinSage initialised (fallback={f})",
                f=_finsage_engine.is_using_fallback,
            )
        except Exception as exc:
            logger.warning("FinSage init failed (non-fatal): {e}", e=exc)
            _finsage_engine = None
    else:
        logger.info("FinSage disabled by feature flag")

    logger.info("QuantaCore startup complete ✓")

    yield

    # ── Shutdown ──
    logger.info("Shutting down QuantaCore...")
    if _rag_engine is not None:
        try:
            neo4j = getattr(_rag_engine, "_neo4j", None)
            if neo4j:
                await neo4j.close()
        except Exception as exc:
            logger.warning("Neo4j close failed: {e}", e=exc)

    _rag_engine = None
    _finsage_engine = None
    logger.info("QuantaCore shutdown complete")


# ── Application ──────────────────────────────────────────────────────────

app = FastAPI(
    title="QuantaCore Financial Intelligence Platform",
    description=(
        "Unified financial AI platform combining Temporal Knowledge Graph RAG, "
        "DPO Fine-Tuned LLM, CrewAI M&A Evaluation, and Multimodal Earnings Analysis."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# ── Middleware ────────────────────────────────────────────────────────────

settings = get_settings()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if not settings.is_production else ["https://quantacore.ai"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Prometheus ────────────────────────────────────────────────────────────

try:
    from prometheus_fastapi_instrumentator import Instrumentator

    Instrumentator().instrument(app).expose(app, endpoint="/metrics")
except ImportError:
    logger.warning("Prometheus instrumentator not available")


# ── Request logging middleware ────────────────────────────────────────────


@app.middleware("http")
async def log_requests(request: Request, call_next: Any) -> Any:
    """Log all incoming requests with timing."""
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = (time.perf_counter() - start) * 1000
    logger.info(
        "{method} {path} → {status} ({ms:.0f}ms)",
        method=request.method,
        path=request.url.path,
        status=response.status_code,
        ms=elapsed,
    )
    return response


# ── Exception handler ─────────────────────────────────────────────────────


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Catch-all exception handler with structured logging."""
    logger.error(
        "Unhandled error on {method} {path}: {exc}",
        method=request.method,
        path=request.url.path,
        exc=str(exc),
    )
    return JSONResponse(
        status_code=500,
        content={
            "detail": "Internal server error",
            "type": type(exc).__name__,
        },
    )


# ── Register Routers ─────────────────────────────────────────────────────

from src.api.routes.crew import router as crew_router  # noqa: E402
from src.api.routes.data import router as data_router  # noqa: E402
from src.api.routes.earnings import router as earnings_router  # noqa: E402
from src.api.routes.finsage import router as finsage_router  # noqa: E402
from src.api.routes.health import router as health_router  # noqa: E402
from src.api.routes.rag import router as rag_router  # noqa: E402

app.include_router(health_router)
app.include_router(rag_router)
app.include_router(finsage_router)
app.include_router(crew_router)
app.include_router(earnings_router)
app.include_router(data_router)


# ── Root ──────────────────────────────────────────────────────────────────


@app.get("/")
async def root() -> dict[str, str]:
    """Root endpoint with service info."""
    return {
        "service": "QuantaCore Financial Intelligence Platform",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
    }
