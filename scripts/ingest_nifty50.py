"""Ingest NIFTY50 financial data into the knowledge graph."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from loguru import logger
from src.config import get_settings
from src.knowledge.neo4j_client import Neo4jClient
from src.knowledge.temporal_graph import TemporalGraphManager
from src.data.processors.graph_populator import GraphPopulator


async def main() -> None:
    """Run full NIFTY50 data ingestion pipeline."""
    settings = get_settings()
    logger.info("Starting NIFTY50 data ingestion")

    async with Neo4jClient(settings) as client:
        graph = TemporalGraphManager(client, settings)
        populator = GraphPopulator(graph, settings)
        results = await populator.populate_nifty50(
            fiscal_years=["FY2022", "FY2023", "FY2024"],
        )
        total = sum(results.values())
        logger.info("Ingestion complete: {t} total facts across {n} companies",
                     t=total, n=len(results))


if __name__ == "__main__":
    asyncio.run(main())
