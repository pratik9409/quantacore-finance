"""QuantaCore Knowledge Layer — Temporal Graph Manager.

Provides temporal fact storage/retrieval over Neo4j with time-anchored
financial data, leadership tracking, and NL-to-Cypher generation.
"""

from __future__ import annotations

__all__ = ["TemporalGraphManager"]

from typing import TYPE_CHECKING, Any

import httpx
from loguru import logger

from src.config import Settings, get_settings
from src.data.schemas import LeadershipChange, TemporalFact

if TYPE_CHECKING:
    from src.knowledge.neo4j_client import Neo4jClient


class TemporalGraphManager:
    """Manages temporal fact lifecycle in the Neo4j knowledge graph.

    Args:
        neo4j_client: Async Neo4j client instance.
        settings: Application settings (for OpenAI API key).
    """

    def __init__(
        self,
        neo4j_client: Neo4jClient,
        settings: Settings | None = None,
    ) -> None:
        self._client = neo4j_client
        self._settings = settings or get_settings()

    async def store_fact(self, fact: TemporalFact) -> None:
        """Persist a temporal financial fact as a graph relationship.

        Args:
            fact: The temporal fact to store.
        """
        cypher = """
        MERGE (c:Company {ticker: $ticker})
          ON CREATE SET c.name = $company_name
        MERGE (m:Metric {type: $metric_type})
        CREATE (c)-[:HAD_METRIC {
            value: $value, unit: $unit, fiscal_year: $fiscal_year,
            valid_from: $valid_from, valid_to: $valid_to,
            source: $source, confidence: $confidence
        }]->(m)
        """
        params = {
            "ticker": fact.ticker,
            "company_name": fact.company,
            "metric_type": fact.metric_type,
            "value": fact.value,
            "unit": fact.unit,
            "fiscal_year": fact.fiscal_year,
            "valid_from": fact.valid_from,
            "valid_to": fact.valid_to or "",
            "source": fact.source_document,
            "confidence": fact.confidence,
        }
        await self._client.execute_write(cypher, params)
        logger.info(
            "Stored temporal fact: {ticker} {metric} = {value} {unit} ({fy})",
            ticker=fact.ticker,
            metric=fact.metric_type,
            value=fact.value,
            unit=fact.unit,
            fy=fact.fiscal_year,
        )

    async def store_leadership_change(self, change: LeadershipChange) -> None:
        """Record a leadership change in the knowledge graph.

        Args:
            change: The leadership change event to store.
        """
        cypher = """
        MERGE (c:Company {ticker: $ticker})
          ON CREATE SET c.name = $company_name
        MERGE (p:Person {name: $person_name})
        CREATE (c)-[:HAD_LEADER {
            role: $role, effective_date: $effective_date,
            departure_date: $departure_date, change_type: $change_type
        }]->(p)
        """
        params = {
            "ticker": change.ticker,
            "company_name": change.company,
            "person_name": change.person_name,
            "role": change.role,
            "effective_date": change.effective_date,
            "departure_date": change.departure_date or "",
            "change_type": (
                change.change_type.value
                if hasattr(change.change_type, "value")
                else change.change_type
            ),
        }
        await self._client.execute_write(cypher, params)
        logger.info(
            "Stored leadership change: {company} {role} = {person}",
            company=change.company,
            role=change.role,
            person=change.person_name,
        )

    async def get_metric_history(
        self,
        ticker: str,
        metric_type: str,
        from_year: str | None = None,
        to_year: str | None = None,
    ) -> list[TemporalFact]:
        """Retrieve full history of a metric for a company.

        Args:
            ticker: Company ticker symbol.
            metric_type: Canonical metric name.
            from_year: Inclusive start fiscal year.
            to_year: Inclusive end fiscal year.

        Returns:
            Chronologically ordered list of temporal facts.
        """
        cypher = """
        MATCH (c:Company {ticker: $ticker})-[r:HAD_METRIC]->(m:Metric {type: $metric_type})
        WHERE ($from_year IS NULL OR r.fiscal_year >= $from_year)
          AND ($to_year IS NULL OR r.fiscal_year <= $to_year)
        RETURN c.name AS company, c.ticker AS ticker, m.type AS metric_type,
               r.value AS value, r.unit AS unit, r.fiscal_year AS fiscal_year,
               r.valid_from AS valid_from, r.valid_to AS valid_to,
               r.source AS source, r.confidence AS confidence
        ORDER BY r.fiscal_year
        """
        params = {
            "ticker": ticker,
            "metric_type": metric_type,
            "from_year": from_year,
            "to_year": to_year,
        }
        records = await self._client.execute_query(cypher, params)
        return [
            TemporalFact(
                company=r["company"],
                ticker=r["ticker"],
                metric_type=r["metric_type"],
                value=r["value"],
                unit=r["unit"],
                fiscal_year=r["fiscal_year"],
                valid_from=r["valid_from"],
                valid_to=r.get("valid_to"),
                source_document=r.get("source", ""),
                confidence=r.get("confidence", 1.0),
            )
            for r in records
        ]

    async def get_current_metric(
        self,
        ticker: str,
        metric_type: str,
    ) -> TemporalFact | None:
        """Return the most recent temporal fact for a given metric.

        Args:
            ticker: Company ticker symbol.
            metric_type: Metric name.

        Returns:
            The latest TemporalFact or None if no data exists.
        """
        cypher = """
        MATCH (c:Company {ticker: $ticker})-[r:HAD_METRIC]->(m:Metric {type: $metric_type})
        RETURN c.name AS company, c.ticker AS ticker, m.type AS metric_type,
               r.value AS value, r.unit AS unit, r.fiscal_year AS fiscal_year,
               r.valid_from AS valid_from, r.valid_to AS valid_to,
               r.source AS source, r.confidence AS confidence
        ORDER BY r.fiscal_year DESC LIMIT 1
        """
        records = await self._client.execute_query(
            cypher, {"ticker": ticker, "metric_type": metric_type}
        )
        if not records:
            return None
        r = records[0]
        return TemporalFact(
            company=r["company"],
            ticker=r["ticker"],
            metric_type=r["metric_type"],
            value=r["value"],
            unit=r["unit"],
            fiscal_year=r["fiscal_year"],
            valid_from=r["valid_from"],
            valid_to=r.get("valid_to"),
            source_document=r.get("source", ""),
            confidence=r.get("confidence", 1.0),
        )

    async def get_leadership_changes(
        self,
        ticker: str,
        since_date: str | None = None,
    ) -> list[LeadershipChange]:
        """Retrieve leadership changes for a company.

        Args:
            ticker: Company ticker symbol.
            since_date: Optional ISO-8601 date filter.

        Returns:
            List of leadership change records.
        """
        cypher = """
        MATCH (c:Company {ticker: $ticker})-[r:HAD_LEADER]->(p:Person)
        WHERE ($since_date IS NULL OR r.effective_date >= $since_date)
        RETURN c.name AS company, c.ticker AS ticker,
               r.role AS role, p.name AS person_name,
               r.effective_date AS effective_date,
               r.departure_date AS departure_date,
               r.change_type AS change_type
        ORDER BY r.effective_date DESC
        """
        records = await self._client.execute_query(
            cypher, {"ticker": ticker, "since_date": since_date}
        )
        return [
            LeadershipChange(
                company=r["company"],
                ticker=r["ticker"],
                role=r["role"],
                person_name=r["person_name"],
                effective_date=r["effective_date"],
                departure_date=r.get("departure_date") or None,
                change_type=r.get("change_type", "appointment"),
            )
            for r in records
        ]

    async def detect_metric_changes(
        self,
        ticker: str,
        metric_type: str,
    ) -> list[dict[str, Any]]:
        """Compute year-over-year changes for a metric.

        Args:
            ticker: Company ticker symbol.
            metric_type: Metric name.

        Returns:
            List of dicts with fiscal_year, previous_value, new_value, pct_change.
        """
        facts = await self.get_metric_history(ticker, metric_type)
        if len(facts) < 2:
            return []
        changes: list[dict[str, Any]] = []
        for i in range(1, len(facts)):
            prev, curr = facts[i - 1], facts[i]
            pct = ((curr.value - prev.value) / abs(prev.value) * 100.0) if prev.value != 0 else 0.0
            changes.append(
                {
                    "fiscal_year": curr.fiscal_year,
                    "previous_value": prev.value,
                    "new_value": curr.value,
                    "pct_change": round(pct, 2),
                }
            )
        return changes

    async def cross_company_comparison(
        self,
        tickers: list[str],
        metric_type: str,
        fiscal_year: str,
    ) -> list[dict[str, Any]]:
        """Compare the same metric across companies for a given year.

        Args:
            tickers: List of company ticker symbols.
            metric_type: Metric name to compare.
            fiscal_year: Fiscal year to compare.

        Returns:
            List of dicts with ticker, company, value, unit, fiscal_year.
        """
        cypher = """
        MATCH (c:Company)-[r:HAD_METRIC]->(m:Metric {type: $metric_type})
        WHERE c.ticker IN $tickers AND r.fiscal_year = $fiscal_year
        RETURN c.ticker AS ticker, c.name AS company,
               r.value AS value, r.unit AS unit, r.fiscal_year AS fiscal_year
        ORDER BY r.value DESC
        """
        return await self._client.execute_query(
            cypher,
            {"tickers": tickers, "metric_type": metric_type, "fiscal_year": fiscal_year},
        )

    async def generate_timeline_cypher(self, query: str) -> str:
        """Convert a natural-language query to temporal Cypher via GPT-4o.

        Args:
            query: Natural-language financial question.

        Returns:
            Generated Cypher query string.

        Raises:
            ConnectionError: If the OpenAI API is unreachable.
        """
        system_prompt = (
            "You are a Cypher expert. Generate Neo4j Cypher that respects temporal "
            "validity. Available node labels: Company, Metric, Person. "
            "Relationship types: HAD_METRIC (properties: value, unit, fiscal_year, "
            "valid_from, valid_to, source, confidence), HAD_LEADER (properties: role, "
            "effective_date, departure_date, change_type). "
            "Always filter by temporal properties when time is mentioned. "
            "Return ONLY the Cypher query, no explanation."
        )
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self._settings.openai_api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": self._settings.openai_model,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": query},
                        ],
                        "temperature": 0.0,
                        "max_tokens": 500,
                    },
                )
                resp.raise_for_status()
                cypher = resp.json()["choices"][0]["message"]["content"].strip()
                if cypher.startswith("```"):
                    lines = cypher.split("\n")
                    cypher = "\n".join(line for line in lines if not line.startswith("```")).strip()
                logger.info("Generated Cypher: {c}", c=cypher[:120])
                return cypher
        except httpx.HTTPStatusError as exc:
            logger.error("OpenAI API error: {s}", s=exc.response.status_code)
            raise ConnectionError(f"OpenAI API returned {exc.response.status_code}") from exc
        except httpx.TimeoutException as exc:
            logger.error("OpenAI API timeout during Cypher generation")
            raise ConnectionError("OpenAI API timeout") from exc
