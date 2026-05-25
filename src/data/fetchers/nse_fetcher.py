"""QuantaCore Data Fetchers — NSE EDGAR Filing Scraper."""

from __future__ import annotations

__all__ = ["NSEFetcher"]

from typing import Any, ClassVar

import httpx
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential


class NSEFetcher:
    """Scrapes SEBI EDGAR / NSE India for public filings.

    Args:
        timeout: HTTP request timeout in seconds.
    """

    BASE_URL = "https://www.nseindia.com"
    HEADERS: ClassVar[dict[str, str]] = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "application/json",
    }

    def __init__(self, timeout: float = 30.0) -> None:
        self._timeout = timeout

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=2, max=10))
    async def fetch_annual_reports(
        self,
        symbol: str,
        from_year: int = 2022,
        to_year: int = 2024,
    ) -> list[dict[str, Any]]:
        """Fetch annual report filing URLs from NSE.

        Args:
            symbol: NSE stock symbol (e.g. ``"TCS"``).
            from_year: Start year.
            to_year: End year.

        Returns:
            List of filing metadata dicts.
        """
        logger.info("Fetching annual reports for {s} ({f}-{t})", s=symbol, f=from_year, t=to_year)
        filings: list[dict[str, Any]] = []

        try:
            async with httpx.AsyncClient(timeout=self._timeout, headers=self.HEADERS) as client:
                await client.get(self.BASE_URL)

                resp = await client.get(
                    f"{self.BASE_URL}/api/corporates-corporateActions",
                    params={"index": "equities", "symbol": symbol},
                )
                if resp.status_code == 200:
                    data = resp.json()
                    for item in data if isinstance(data, list) else []:
                        filings.append(
                            {
                                "symbol": symbol,
                                "subject": item.get("subject", ""),
                                "date": item.get("exDate", ""),
                                "url": item.get("url", ""),
                            }
                        )
        except (httpx.HTTPError, httpx.TimeoutException) as exc:
            logger.warning("NSE fetch failed for {s}: {e}", s=symbol, e=exc)

        logger.info("Found {n} filings for {s}", n=len(filings), s=symbol)
        return filings

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=2, max=10))
    async def fetch_quarterly_results(
        self,
        symbol: str,
    ) -> list[dict[str, Any]]:
        """Fetch quarterly financial results.

        Args:
            symbol: NSE stock symbol.

        Returns:
            List of quarterly result metadata.
        """
        logger.info("Fetching quarterly results for {s}", s=symbol)
        results: list[dict[str, Any]] = []

        try:
            async with httpx.AsyncClient(timeout=self._timeout, headers=self.HEADERS) as client:
                await client.get(self.BASE_URL)
                resp = await client.get(
                    f"{self.BASE_URL}/api/corporates-financial-results-data",
                    params={"index": "equities", "symbol": symbol, "period": "Quarterly"},
                )
                if resp.status_code == 200:
                    data = resp.json()
                    for item in data.get("results", []) if isinstance(data, dict) else []:
                        results.append(
                            {
                                "symbol": symbol,
                                "period": item.get("re_broadCatDesc", ""),
                                "from_date": item.get("re_fromDate", ""),
                                "to_date": item.get("re_toDate", ""),
                                "xbrl_url": item.get("re_xbrl", ""),
                            }
                        )
        except (httpx.HTTPError, httpx.TimeoutException) as exc:
            logger.warning("NSE quarterly fetch failed: {e}", e=exc)

        return results
