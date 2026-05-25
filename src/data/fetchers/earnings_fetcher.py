"""QuantaCore Data Fetchers — Earnings Call Audio/Slides Fetcher."""

from __future__ import annotations

__all__ = ["EarningsFetcher"]


from typing import TYPE_CHECKING

import httpx
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

from src.config import Settings, get_settings

if TYPE_CHECKING:
    from pathlib import Path


class EarningsFetcher:
    """Fetches earnings call audio and slide deck files from IR pages.

    Args:
        settings: Application settings.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._download_dir = self._settings.data_raw_dir / "earnings"
        self._download_dir.mkdir(parents=True, exist_ok=True)

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=2, max=10))
    async def fetch_earnings_call(
        self,
        ticker: str,
        quarter: str,
    ) -> dict[str, Path | None]:
        """Fetch earnings call audio and slides for a given quarter.

        Args:
            ticker: Company ticker symbol.
            quarter: Quarter label (e.g. ``"Q3FY2024"``).

        Returns:
            Dict with audio_path and slides_path (None if not found).
        """
        logger.info("Fetching earnings call: {t} {q}", t=ticker, q=quarter)
        company_dir = self._download_dir / ticker.replace(".NS", "") / quarter
        company_dir.mkdir(parents=True, exist_ok=True)

        result: dict[str, Path | None] = {
            "audio_path": None,
            "slides_path": None,
        }

        ir_urls = self._get_ir_urls(ticker)

        async with httpx.AsyncClient(timeout=60.0) as client:
            for url_info in ir_urls:
                try:
                    resp = await client.get(url_info["url"])
                    if resp.status_code == 200:
                        file_type = url_info.get("type", "unknown")
                        if file_type == "audio":
                            path = company_dir / "earnings_call.mp3"
                            path.write_bytes(resp.content)
                            result["audio_path"] = path
                        elif file_type == "slides":
                            path = company_dir / "earnings_slides.pdf"
                            path.write_bytes(resp.content)
                            result["slides_path"] = path
                except (httpx.HTTPError, httpx.TimeoutException) as exc:
                    logger.warning("Download failed for {u}: {e}", u=url_info["url"], e=exc)

        return result

    def _get_ir_urls(self, ticker: str) -> list[dict[str, str]]:
        """Get IR page URLs for a company (placeholder mappings)."""
        ir_mapping: dict[str, list[dict[str, str]]] = {
            "TCS.NS": [
                {"url": "https://www.tcs.com/investor-relations", "type": "slides"},
            ],
            "INFY.NS": [
                {"url": "https://www.infosys.com/investors", "type": "slides"},
            ],
        }
        return ir_mapping.get(ticker, [])
