"""QuantaCore SynergyCrew — Crew Assembly & Execution.

Assembles the 5-agent M&A evaluation crew, runs hierarchical evaluation,
and generates PDF investment memos.
"""

from __future__ import annotations

__all__ = ["MAEvaluationCrew"]

import time
from datetime import UTC, datetime
from typing import Any

from crewai import Crew, Process
from langchain_openai import ChatOpenAI
from loguru import logger

from src.config import Settings, get_settings
from src.crew.agents import create_agents
from src.crew.report_generator import ReportGenerator
from src.crew.tasks import create_tasks
from src.data.schemas import MAReport


class MAEvaluationCrew:
    """Orchestrates the 5-agent M&A evaluation pipeline.

    Args:
        settings: Application settings.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._report_generator = ReportGenerator(self._settings)

    async def evaluate_target(
        self,
        acquirer_ticker: str,
        target_ticker: str,
    ) -> MAReport:
        """Run the full M&A evaluation crew.

        Args:
            acquirer_ticker: Acquirer company ticker.
            target_ticker: Target company ticker.

        Returns:
            Completed MAReport with all agent outputs.
        """
        start = time.perf_counter()
        logger.info(
            "Starting M&A evaluation: {a} → {t}",
            a=acquirer_ticker,
            t=target_ticker,
        )

        agents = create_agents(self._settings)
        tasks = create_tasks(agents, acquirer_ticker, target_ticker)

        manager_llm = ChatOpenAI(
            model=self._settings.openai_model,
            api_key=self._settings.openai_api_key,
            temperature=0.1,
        )

        crew = Crew(
            agents=list(agents.values()),
            tasks=tasks,
            process=Process.hierarchical,
            manager_llm=manager_llm,
            memory=True,
            verbose=True,
            max_rpm=10,
        )

        result = crew.kickoff(
            inputs={"acquirer": acquirer_ticker, "target": target_ticker},
        )

        elapsed = time.perf_counter() - start
        report = self._parse_result(
            result,
            acquirer_ticker,
            target_ticker,
            elapsed,
        )

        logger.info(
            "M&A evaluation completed in {t:.1f}s: {rec}",
            t=elapsed,
            rec=report.overall_recommendation,
        )
        return report

    def _parse_result(
        self,
        crew_result: Any,
        acquirer: str,
        target: str,
        elapsed: float,
    ) -> MAReport:
        """Parse CrewAI result into structured MAReport.

        Args:
            crew_result: Raw crew output.
            acquirer: Acquirer ticker.
            target: Target ticker.
            elapsed: Execution time in seconds.

        Returns:
            Structured MAReport.
        """
        result_text = str(crew_result)

        report = MAReport(
            acquirer_ticker=acquirer,
            target_ticker=target,
            acquirer_name=acquirer.replace(".NS", ""),
            target_name=target.replace(".NS", ""),
            executive_summary=result_text[:1000],
            target_analysis=result_text,
            overall_recommendation="CONDITIONAL",
            generated_at=datetime.now(UTC).isoformat(),
            execution_time_seconds=round(elapsed, 2),
        )
        return report

    def generate_pdf_memo(self, report: MAReport) -> bytes:
        """Generate a professional PDF investment memorandum.

        Args:
            report: Completed MAReport.

        Returns:
            PDF file content as bytes.
        """
        return self._report_generator.generate_pdf(report)
