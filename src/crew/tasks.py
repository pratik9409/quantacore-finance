"""QuantaCore SynergyCrew — Task Definitions.

Defines structured tasks for each M&A evaluation agent with
clear expected outputs and context dependencies.
"""

from __future__ import annotations

__all__ = ["create_tasks"]

from crewai import Agent, Task
from loguru import logger


def create_tasks(
    agents: dict[str, Agent],
    acquirer_ticker: str,
    target_ticker: str,
) -> list[Task]:
    """Create the M&A evaluation task pipeline.

    Args:
        agents: Dict of named agents from create_agents().
        acquirer_ticker: Acquirer company ticker.
        target_ticker: Target company ticker.

    Returns:
        Ordered list of CrewAI tasks.
    """
    target_analysis_task = Task(
        description=(
            f"Perform a comprehensive fundamental analysis of {target_ticker} as an "
            f"acquisition target. Include: revenue trends, profitability, growth "
            f"trajectory, competitive positioning, management quality, and DCF "
            f"valuation. Run DCF with base case WACC=10%, growth=10%, terminal=3%."
        ),
        expected_output=(
            "Detailed fundamental analysis with DCF valuation, including intrinsic "
            "value per share, upside/downside, bear/bull case scenarios, and 3 key "
            "investment thesis points."
        ),
        agent=agents["target_analyst"],
    )

    comps_analysis_task = Task(
        description=(
            f"Find comparable companies to {target_ticker} and analyse their "
            f"trading multiples (EV/EBITDA, P/E, EV/Revenue). Also find precedent "
            f"M&A transactions in the same sector. Calculate implied valuation range."
        ),
        expected_output=(
            "Table of comparable company multiples, median multiples, implied "
            "valuation range for the target, and table of precedent transactions "
            "with deal multiples."
        ),
        agent=agents["comps_analyst"],
        context=[target_analysis_task],
    )

    synergy_task = Task(
        description=(
            f"Model the revenue and cost synergies if {acquirer_ticker} acquires "
            f"{target_ticker}. Include cross-sell revenue, market expansion, "
            f"headcount overlap, IT savings, and procurement scale. Use a 3-year "
            f"phase-in schedule and calculate NPV at WACC=10%."
        ),
        expected_output=(
            "Year-by-year synergy projections (revenue and cost separately), "
            "total synergy NPV, synergy drivers breakdown, key assumptions, "
            "and integration risks."
        ),
        agent=agents["synergy_modeller"],
        context=[target_analysis_task],
    )

    risk_task = Task(
        description=(
            f"Assess all regulatory and strategic risks if {acquirer_ticker} "
            f"acquires {target_ticker}. Check CCI filing requirements, "
            f"sector-specific approvals (RBI/TRAI/DCGI if applicable), "
            f"estimate approval timeline, and flag anti-trust concerns."
        ),
        expected_output=(
            "Regulatory risk assessment with CCI filing requirement, "
            "sector approvals needed, estimated timeline, risk level "
            "(LOW/MEDIUM/HIGH), and mitigation strategies."
        ),
        agent=agents["risk_assessor"],
        context=[target_analysis_task],
    )

    deal_structure_task = Task(
        description=(
            f"Based on all analyses, recommend the optimal deal structure for "
            f"{acquirer_ticker} to acquire {target_ticker}. Include: recommended "
            f"offer price, premium to market, cash/stock mix, financing structure, "
            f"key conditions, and final Go/No-Go recommendation with rationale."
        ),
        expected_output=(
            "Investment memorandum-quality recommendation with: recommended price, "
            "premium %, payment structure, financing plan, conditions precedent, "
            "and final recommendation (GO / NO-GO / CONDITIONAL) with supporting "
            "rationale from all workstreams."
        ),
        agent=agents["deal_structurer"],
        context=[target_analysis_task, comps_analysis_task, synergy_task, risk_task],
    )

    tasks = [
        target_analysis_task,
        comps_analysis_task,
        synergy_task,
        risk_task,
        deal_structure_task,
    ]

    logger.info("Created {n} M&A evaluation tasks", n=len(tasks))
    return tasks
