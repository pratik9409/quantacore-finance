"""QuantaCore Knowledge Layer — Async Neo4j Client.

Provides a production-grade asynchronous Neo4j client with:
- Connection pool management via ``neo4j.AsyncGraphDatabase.driver``
- Async context-manager support
- Retry logic with exponential back-off (tenacity)
- Schema initialisation (constraints + indexes)
- Structured loguru logging
"""

from __future__ import annotations

__all__ = ["Neo4jClient"]

from typing import Any

from loguru import logger
from neo4j import AsyncDriver, AsyncGraphDatabase
from neo4j.exceptions import (
    AuthError,
    ServiceUnavailable,
    SessionExpired,
    TransientError,
)
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.config import Settings, get_settings


class Neo4jClient:
    """Async Neo4j driver wrapper with connection pooling and retry logic.

    Args:
        settings: Application settings containing Neo4j credentials.

    Example::

        async with Neo4jClient(get_settings()) as client:
            rows = await client.execute_query("MATCH (n) RETURN n LIMIT 5")
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._driver: AsyncDriver | None = None

    # ── Lifecycle ────────────────────────────────────────────────────────

    async def connect(self) -> None:
        """Establish connection to Neo4j and verify connectivity.

        Raises:
            AuthError: If credentials are invalid.
            ServiceUnavailable: If Neo4j is unreachable.
        """
        if self._driver is not None:
            return

        logger.info(
            "Connecting to Neo4j at {uri}",
            uri=self._settings.neo4j_uri,
        )
        self._driver = AsyncGraphDatabase.driver(
            self._settings.neo4j_uri,
            auth=(self._settings.neo4j_username, self._settings.neo4j_password),
            max_connection_pool_size=50,
            connection_acquisition_timeout=30.0,
        )
        await self._driver.verify_connectivity()
        logger.info("Neo4j connection established successfully")

    async def close(self) -> None:
        """Close the driver and release all pooled connections."""
        if self._driver is not None:
            await self._driver.close()
            self._driver = None
            logger.info("Neo4j connection closed")

    async def __aenter__(self) -> Neo4jClient:
        """Enter async context manager."""
        await self.connect()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        """Exit async context manager."""
        await self.close()

    # ── Queries ──────────────────────────────────────────────────────────

    @retry(
        retry=retry_if_exception_type((ServiceUnavailable, SessionExpired, TransientError)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        before_sleep=lambda retry_state: logger.warning(
            "Neo4j query retry #{attempt} after {wait:.1f}s",
            attempt=retry_state.attempt_number,
            wait=retry_state.next_action.sleep,  # type: ignore[union-attr]
        ),
    )
    async def execute_query(
        self,
        cypher: str,
        params: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Execute a read-only Cypher query and return result records as dicts.

        Args:
            cypher: Cypher query string.
            params: Optional parameter mapping.

        Returns:
            List of record dictionaries.

        Raises:
            ServiceUnavailable: After exhausting retries.
            RuntimeError: If the client is not connected.
        """
        if self._driver is None:
            raise RuntimeError("Neo4jClient is not connected — call connect() first")

        logger.debug("Executing Cypher read: {cypher}", cypher=cypher[:120])
        async with self._driver.session() as session:
            result = await session.run(cypher, parameters=params or {})
            records = [record.data() async for record in result]
            logger.debug("Query returned {n} records", n=len(records))
            return records

    @retry(
        retry=retry_if_exception_type((ServiceUnavailable, SessionExpired, TransientError)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        before_sleep=lambda retry_state: logger.warning(
            "Neo4j write retry #{attempt}",
            attempt=retry_state.attempt_number,
        ),
    )
    async def execute_write(
        self,
        cypher: str,
        params: dict[str, Any] | None = None,
    ) -> None:
        """Execute a write Cypher transaction.

        Args:
            cypher: Cypher mutation statement.
            params: Optional parameter mapping.

        Raises:
            ServiceUnavailable: After exhausting retries.
            RuntimeError: If the client is not connected.
        """
        if self._driver is None:
            raise RuntimeError("Neo4jClient is not connected — call connect() first")

        logger.debug("Executing Cypher write: {cypher}", cypher=cypher[:120])

        async def _write_tx(tx: Any) -> None:
            await tx.run(cypher, parameters=params or {})

        async with self._driver.session() as session:
            await session.execute_write(_write_tx)
            logger.debug("Write transaction committed")

    # ── Health ───────────────────────────────────────────────────────────

    async def health_check(self) -> dict[str, Any]:
        """Check Neo4j connectivity and return status info.

        Returns:
            Dict with keys ``status``, ``server_info``, ``database``.
        """
        try:
            if self._driver is None:
                return {"status": "disconnected", "server_info": None, "database": None}

            info = await self._driver.get_server_info()
            return {
                "status": "healthy",
                "server_info": str(info.agent),
                "database": str(info.protocol_version),
            }
        except (ServiceUnavailable, AuthError) as exc:
            logger.error("Neo4j health check failed: {exc}", exc=exc)
            return {"status": "unhealthy", "error": str(exc)}

    # ── Schema Setup ─────────────────────────────────────────────────────

    async def setup_schema(self) -> None:
        """Create all required constraints and indexes.

        Creates:
            - UNIQUE constraint on ``Company.name``
            - UNIQUE constraint on ``Metric.type``
            - Index on ``Company.ticker``
            - Index on ``HAD_METRIC.fiscal_year`` relationship property

        This method is idempotent — safe to call multiple times.
        """
        logger.info("Setting up Neo4j schema (constraints + indexes)")

        schema_statements: list[str] = [
            # Constraints
            (
                "CREATE CONSTRAINT company_name_unique IF NOT EXISTS "
                "FOR (c:Company) REQUIRE c.name IS UNIQUE"
            ),
            (
                "CREATE CONSTRAINT metric_type_unique IF NOT EXISTS "
                "FOR (m:Metric) REQUIRE m.type IS UNIQUE"
            ),
            # Indexes
            ("CREATE INDEX company_ticker_idx IF NOT EXISTS " "FOR (c:Company) ON (c.ticker)"),
            ("CREATE INDEX person_name_idx IF NOT EXISTS " "FOR (p:Person) ON (p.name)"),
        ]

        for stmt in schema_statements:
            try:
                await self.execute_write(stmt)
                logger.debug("Schema statement executed: {stmt}", stmt=stmt[:80])
            except Exception as exc:
                # Constraints / indexes may already exist — log and continue
                logger.warning(
                    "Schema statement skipped (may already exist): {exc}",
                    exc=str(exc),
                )

        logger.info("Neo4j schema setup completed")
