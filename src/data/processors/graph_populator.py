"""QuantaCore Data Processors — Graph Populator.

Transforms CompanyFundamentals into TemporalFacts and persists them
in the Neo4j temporal knowledge graph.
"""

from __future__ import annotations

__all__ = ["GraphPopulator"]

from datetime import UTC, datetime
from typing import TYPE_CHECKING

from loguru import logger
from tqdm import tqdm

from src.config import NIFTY50_TICKERS, Settings, get_settings
from src.data.fetchers.yfinance_fetcher import YFinanceFetcher
from src.data.schemas import CompanyFundamentals, TemporalFact

if TYPE_CHECKING:
    from src.knowledge.temporal_graph import TemporalGraphManager

_METRIC_MAPPINGS: list[tuple[str, str, str]] = [
    ("revenue", "Revenue", "INR_Cr"),
    ("ebitda", "EBITDA", "INR_Cr"),
    ("net_income", "Net_Income", "INR_Cr"),
    ("free_cash_flow", "FCF", "INR_Cr"),
    ("total_debt", "Total_Debt", "INR_Cr"),
    ("total_equity", "Equity", "INR_Cr"),
    ("eps", "EPS", "INR"),
    ("roe", "ROE", "percent"),
    ("gross_margin", "Gross_Margin", "percent"),
    ("ebitda_margin", "EBITDA_Margin", "percent"),
    ("pe_ratio", "PE_Ratio", "multiple"),
    ("ev_ebitda", "EV_EBITDA", "multiple"),
]


class GraphPopulator:
    """Populates the Neo4j temporal graph from financial fundamentals.

    Args:
        temporal_graph: TemporalGraphManager instance.
        settings: Application settings.
    """

    def __init__(
        self,
        temporal_graph: TemporalGraphManager,
        settings: Settings | None = None,
    ) -> None:
        self._temporal = temporal_graph
        self._settings = settings or get_settings()
        self._fetcher = YFinanceFetcher()

    async def populate_from_fundamentals(
        self,
        fundamentals: CompanyFundamentals,
        ticker: str,
        fiscal_year: str,
    ) -> int:
        """Create TemporalFacts from fundamentals and store in graph.

        Args:
            fundamentals: Company financial data.
            ticker: Company ticker.
            fiscal_year: Fiscal year label (e.g. ``"FY2024"``).

        Returns:
            Number of facts stored.
        """
        stored = 0
        now_iso = datetime.now(UTC).strftime("%Y-%m-%d")

        for attr_name, metric_type, unit in _METRIC_MAPPINGS:
            value = getattr(fundamentals, attr_name, None)
            if value is None:
                continue

            fact = TemporalFact(
                company=fundamentals.name or ticker,
                ticker=ticker,
                metric_type=metric_type,
                value=float(value),
                unit=unit,
                fiscal_year=fiscal_year,
                valid_from=now_iso,
                valid_to=None,
                source_document=f"yfinance_{ticker}_{fiscal_year}",
                confidence=0.85,
            )

            try:
                await self._temporal.store_fact(fact)
                stored += 1
            except Exception as exc:
                logger.warning(
                    "Failed to store {metric} for {ticker}: {e}",
                    metric=metric_type,
                    ticker=ticker,
                    e=exc,
                )

        logger.info(
            "Populated {n} facts for {ticker} ({fy})",
            n=stored,
            ticker=ticker,
            fy=fiscal_year,
        )
        return stored

    async def populate_nifty50(
        self,
        fiscal_years: list[str] | None = None,
    ) -> dict[str, int]:
        """Batch-populate graph for all NIFTY50 companies.

        Args:
            fiscal_years: List of fiscal years to populate.

        Returns:
            Dict mapping ticker to number of facts stored.
        """
        if fiscal_years is None:
            fiscal_years = ["FY2024"]

        results: dict[str, int] = {}

        for ticker in tqdm(NIFTY50_TICKERS, desc="Populating NIFTY50"):
            total_stored = 0
            try:
                fundamentals = self._fetcher.fetch_fundamentals(ticker)
                for fy in fiscal_years:
                    stored = await self.populate_from_fundamentals(
                        fundamentals,
                        ticker,
                        fy,
                    )
                    total_stored += stored
            except Exception as exc:
                logger.warning(
                    "Failed to populate {ticker}: {e}",
                    ticker=ticker,
                    e=exc,
                )
            results[ticker] = total_stored

        total = sum(results.values())
        logger.info("NIFTY50 population complete: {t} total facts", t=total)
        return results
