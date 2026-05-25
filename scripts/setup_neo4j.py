"""Setup Neo4j schema and populate sample data for development."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from loguru import logger

from src.config import get_settings
from src.data.schemas import LeadershipChange, TemporalFact
from src.knowledge.neo4j_client import Neo4jClient
from src.knowledge.temporal_graph import TemporalGraphManager


async def main() -> None:
    """Create Neo4j schema and insert sample data."""
    settings = get_settings()
    logger.info("Setting up Neo4j at {uri}", uri=settings.neo4j_uri)

    async with Neo4jClient(settings) as client:
        await client.setup_schema()
        logger.info("Schema created successfully")

        graph = TemporalGraphManager(client, settings)

        sample_data: list[TemporalFact] = [
            # TCS FY2022-2024
            TemporalFact("Tata Consultancy Services", "TCS.NS", "Revenue", 191754, "INR_Cr", "FY2022", "2022-04-01"),
            TemporalFact("Tata Consultancy Services", "TCS.NS", "Revenue", 225458, "INR_Cr", "FY2023", "2023-04-01"),
            TemporalFact("Tata Consultancy Services", "TCS.NS", "Revenue", 240893, "INR_Cr", "FY2024", "2024-04-01"),
            TemporalFact("Tata Consultancy Services", "TCS.NS", "EBITDA", 51773, "INR_Cr", "FY2022", "2022-04-01"),
            TemporalFact("Tata Consultancy Services", "TCS.NS", "EBITDA", 60372, "INR_Cr", "FY2023", "2023-04-01"),
            TemporalFact("Tata Consultancy Services", "TCS.NS", "EBITDA", 64641, "INR_Cr", "FY2024", "2024-04-01"),
            # HDFC Bank FY2022-2024
            TemporalFact("HDFC Bank", "HDFCBANK.NS", "Revenue", 158064, "INR_Cr", "FY2022", "2022-04-01"),
            TemporalFact("HDFC Bank", "HDFCBANK.NS", "Revenue", 195530, "INR_Cr", "FY2023", "2023-04-01"),
            TemporalFact("HDFC Bank", "HDFCBANK.NS", "Revenue", 282700, "INR_Cr", "FY2024", "2024-04-01"),
            TemporalFact("HDFC Bank", "HDFCBANK.NS", "NPA_Ratio", 1.17, "percent", "FY2022", "2022-04-01"),
            TemporalFact("HDFC Bank", "HDFCBANK.NS", "NPA_Ratio", 1.12, "percent", "FY2023", "2023-04-01"),
            TemporalFact("HDFC Bank", "HDFCBANK.NS", "NPA_Ratio", 1.24, "percent", "FY2024", "2024-04-01"),
            # Infosys FY2022-2024
            TemporalFact("Infosys", "INFY.NS", "Revenue", 121641, "INR_Cr", "FY2022", "2022-04-01"),
            TemporalFact("Infosys", "INFY.NS", "Revenue", 146767, "INR_Cr", "FY2023", "2023-04-01"),
            TemporalFact("Infosys", "INFY.NS", "Revenue", 153670, "INR_Cr", "FY2024", "2024-04-01"),
            TemporalFact("Infosys", "INFY.NS", "EBITDA_Margin", 24.5, "percent", "FY2022", "2022-04-01"),
            TemporalFact("Infosys", "INFY.NS", "EBITDA_Margin", 21.8, "percent", "FY2023", "2023-04-01"),
            TemporalFact("Infosys", "INFY.NS", "EBITDA_Margin", 21.2, "percent", "FY2024", "2024-04-01"),
        ]

        for fact in sample_data:
            await graph.store_fact(fact)

        sample_leaders = [
            LeadershipChange("Tata Consultancy Services", "TCS.NS", "CEO", "K Krithivasan", "2023-06-01"),
            LeadershipChange("HDFC Bank", "HDFCBANK.NS", "CEO", "Sashidhar Jagdishan", "2020-10-27"),
            LeadershipChange("Infosys", "INFY.NS", "CEO", "Salil Parekh", "2018-01-02"),
        ]

        for leader in sample_leaders:
            await graph.store_leadership_change(leader)

        logger.info("Sample data inserted: {n} facts, {l} leaders",
                     n=len(sample_data), l=len(sample_leaders))

    logger.info("Neo4j setup complete ✓")


if __name__ == "__main__":
    asyncio.run(main())
