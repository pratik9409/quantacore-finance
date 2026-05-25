"""QuantaCore SynergyCrew — Agent Definitions.

Five specialised CrewAI agents for M&A target evaluation, each with
domain-specific roles, backstories, and tool assignments.
"""

from __future__ import annotations

__all__ = ["create_agents"]


from crewai import Agent
from langchain_openai import ChatOpenAI
from loguru import logger

from src.config import Settings, get_settings
from src.crew.tools import (
    ComparablesFetcherTool,
    DCFCalculatorTool,
    PrecedentTransactionsTool,
    RegulatoryCheckerTool,
    SynergyModelTool,
)


def create_agents(settings: Settings | None = None) -> dict[str, Agent]:
    """Create the five M&A evaluation agents.

    Args:
        settings: Application settings.

    Returns:
        Dict mapping agent name to Agent instance.
    """
    _settings = settings or get_settings()
    llm = ChatOpenAI(
        model=_settings.openai_model,
        api_key=_settings.openai_api_key,
        temperature=0.2,
    )

    dcf_tool = DCFCalculatorTool()
    comps_tool = ComparablesFetcherTool()
    synergy_tool = SynergyModelTool()
    regulatory_tool = RegulatoryCheckerTool()
    precedent_tool = PrecedentTransactionsTool()

    target_analyst = Agent(
        role="Senior Financial Analyst",
        goal="Provide comprehensive fundamental analysis of the acquisition target",
        backstory=(
            "You are a 10-year buy-side analyst specialising in Indian equities. "
            "You have covered NIFTY50 companies across sectors and have a deep "
            "understanding of Indian market dynamics, regulatory environment, and "
            "corporate governance. You always ground your analysis in data."
        ),
        tools=[dcf_tool, comps_tool],
        llm=llm,
        verbose=True,
        allow_delegation=False,
        max_iter=5,
        memory=True,
    )

    comps_analyst = Agent(
        role="Comparable Transactions Specialist",
        goal="Identify relevant comparable companies and precedent transactions",
        backstory=(
            "You specialise in relative valuation and M&A precedent analysis. "
            "You have analysed over 200 Indian M&A transactions and maintain "
            "a proprietary database of deal multiples. You understand sector "
            "nuances and can identify the most relevant comparables."
        ),
        tools=[comps_tool, precedent_tool],
        llm=llm,
        verbose=True,
        allow_delegation=False,
        max_iter=5,
        memory=True,
    )

    synergy_modeller = Agent(
        role="M&A Integration Specialist",
        goal="Quantify revenue and cost synergies with detailed assumptions",
        backstory=(
            "You are an M&A integration expert who has led post-merger "
            "integration for 15+ deals. You understand the realistic timelines "
            "and challenges of capturing synergies. You are conservative in "
            "estimates and always flag integration risks."
        ),
        tools=[synergy_tool],
        llm=llm,
        verbose=True,
        allow_delegation=False,
        max_iter=5,
        memory=True,
    )

    risk_assessor = Agent(
        role="Regulatory and Risk Analyst",
        goal="Identify and score all deal risks including regulatory hurdles",
        backstory=(
            "You are a regulatory affairs expert with deep knowledge of CCI "
            "(Competition Commission of India), SEBI, RBI, and sector-specific "
            "regulators. You have advised on regulatory filings for billion-dollar "
            "deals and understand the nuances of Indian competition law."
        ),
        tools=[regulatory_tool],
        llm=llm,
        verbose=True,
        allow_delegation=False,
        max_iter=5,
        memory=True,
    )

    deal_structurer = Agent(
        role="Investment Banking Managing Director",
        goal="Recommend optimal deal structure, pricing, and financing",
        backstory=(
            "You are a Managing Director at a top-3 investment bank in India "
            "with 20 years of experience in M&A advisory. You have structured "
            "deals ranging from INR 500 Cr to INR 50,000 Cr. You synthesise "
            "inputs from all team members to produce a final recommendation."
        ),
        tools=[dcf_tool, synergy_tool],
        llm=llm,
        verbose=True,
        allow_delegation=True,
        max_iter=7,
        memory=True,
    )

    agents = {
        "target_analyst": target_analyst,
        "comps_analyst": comps_analyst,
        "synergy_modeller": synergy_modeller,
        "risk_assessor": risk_assessor,
        "deal_structurer": deal_structurer,
    }

    logger.info("Created {n} CrewAI agents", n=len(agents))
    return agents
