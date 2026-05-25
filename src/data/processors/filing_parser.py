"""QuantaCore Data Processors — PDF Filing Parser."""

from __future__ import annotations

__all__ = ["FilingParser"]

import re
from pathlib import Path
from typing import Any

from loguru import logger


class FilingParser:
    """Parses PDF annual reports using pdfplumber to extract text and tables.

    Extracts structured financial data and unstructured text chunks
    for downstream graph population and vector indexing.
    """

    def parse(self, pdf_path: str | Path) -> dict[str, Any]:
        """Parse a PDF filing and extract text + structured data.

        Args:
            pdf_path: Path to the PDF file.

        Returns:
            Dict with full_text, pages, tables, metrics.
        """
        import pdfplumber

        pdf_path = Path(pdf_path)
        logger.info("Parsing PDF: {p}", p=pdf_path)

        pages: list[str] = []
        tables: list[list[list[str]]] = []
        full_text_parts: list[str] = []

        try:
            with pdfplumber.open(str(pdf_path)) as pdf:
                for _i, page in enumerate(pdf.pages):
                    text = page.extract_text() or ""
                    pages.append(text)
                    full_text_parts.append(text)

                    page_tables = page.extract_tables()
                    if page_tables:
                        tables.extend(page_tables)

        except Exception as exc:
            logger.error("PDF parsing failed for {p}: {e}", p=pdf_path, e=exc)
            return {"full_text": "", "pages": [], "tables": [], "metrics": {}}

        full_text = "\n\n".join(full_text_parts)
        metrics = self._extract_metrics(full_text)

        logger.info(
            "Parsed {n} pages, {t} tables, {m} metrics from {p}",
            n=len(pages),
            t=len(tables),
            m=len(metrics),
            p=pdf_path.name,
        )

        return {
            "full_text": full_text,
            "pages": pages,
            "tables": tables,
            "metrics": metrics,
        }

    def chunk_text(
        self,
        text: str,
        chunk_size: int = 500,
        overlap: int = 50,
    ) -> list[str]:
        """Split text into overlapping chunks for embedding.

        Args:
            text: Full document text.
            chunk_size: Words per chunk.
            overlap: Overlapping words between chunks.

        Returns:
            List of text chunks.
        """
        words = text.split()
        chunks: list[str] = []
        start = 0
        while start < len(words):
            end = start + chunk_size
            chunk = " ".join(words[start:end])
            if len(chunk.strip()) > 50:
                chunks.append(chunk)
            start = end - overlap

        logger.debug("Created {n} chunks from text ({w} words)", n=len(chunks), w=len(words))
        return chunks

    def _extract_metrics(self, text: str) -> dict[str, float]:
        """Extract common financial metrics from text using regex."""
        metrics: dict[str, float] = {}
        patterns = {
            "Revenue": r"(?:revenue|total income|turnover)\s*(?:of|:)?\s*(?:INR|Rs\.?|₹)?\s*([\d,]+(?:\.\d+)?)\s*(?:cr|crore)",
            "EBITDA": r"(?:ebitda)\s*(?:of|:)?\s*(?:INR|Rs\.?|₹)?\s*([\d,]+(?:\.\d+)?)\s*(?:cr|crore)",
            "PAT": r"(?:pat|profit after tax|net profit)\s*(?:of|:)?\s*(?:INR|Rs\.?|₹)?\s*([\d,]+(?:\.\d+)?)\s*(?:cr|crore)",
            "EPS": r"(?:eps|earnings per share)\s*(?:of|:)?\s*(?:INR|Rs\.?|₹)?\s*([\d,]+(?:\.\d+)?)",
        }

        for metric_name, pattern in patterns.items():
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                try:
                    value = float(match.group(1).replace(",", ""))
                    metrics[metric_name] = value
                except ValueError:
                    continue

        return metrics
