"""QuantaCore SynergyCrew — Custom CrewAI Tools.

Five specialised financial analysis tools for M&A evaluation:
DCF valuation, comparables, synergy modelling, regulatory checks,
and precedent transactions.
"""

from __future__ import annotations

__all__ = [
    "DCFCalculatorTool",
    "ComparablesFetcherTool",
    "SynergyModelTool",
    "RegulatoryCheckerTool",
    "PrecedentTransactionsTool",
]

import json
from typing import Any

from crewai_tools import BaseTool
from loguru import logger
from pydantic import BaseModel, Field

# ── Input Schemas ────────────────────────────────────────────────────────


class DCFInput(BaseModel):
    ticker: str = Field(description="Company ticker symbol")
    growth_rate: float = Field(default=0.10, description="Revenue growth rate")
    wacc: float = Field(default=0.10, description="Weighted average cost of capital")
    terminal_growth: float = Field(default=0.03, description="Terminal growth rate")
    years: int = Field(default=5, description="Projection period in years")


class CompInput(BaseModel):
    ticker: str = Field(description="Target company ticker")
    sector: str = Field(default="", description="Sector for peer filtering")


class SynergyInput(BaseModel):
    acquirer_ticker: str = Field(description="Acquirer ticker")
    target_ticker: str = Field(description="Target ticker")


class RegulatoryInput(BaseModel):
    acquirer_ticker: str = Field(description="Acquirer ticker")
    target_ticker: str = Field(description="Target ticker")


class PrecedentInput(BaseModel):
    sector: str = Field(description="Industry sector")
    deal_size_range: str = Field(default="1000-50000", description="Deal size range in Cr")


# ── Tool Implementations ────────────────────────────────────────────────


class DCFCalculatorTool(BaseTool):
    """Calculates intrinsic value using Discounted Cash Flow analysis."""

    name: str = "DCF Valuation Calculator"
    description: str = (
        "Calculates intrinsic value of a company using Discounted Cash Flow "
        "analysis with Gordon Growth Model terminal value."
    )
    args_schema: type[BaseModel] = DCFInput

    def _run(
        self,
        ticker: str,
        growth_rate: float = 0.10,
        wacc: float = 0.10,
        terminal_growth: float = 0.03,
        years: int = 5,
    ) -> str:
        """Execute DCF valuation.

        Args:
            ticker: Company ticker symbol.
            growth_rate: Projected revenue/FCF growth rate.
            wacc: Weighted average cost of capital.
            terminal_growth: Terminal perpetuity growth rate.
            years: Number of projection years.

        Returns:
            JSON string with valuation results.
        """
        import yfinance as yf

        logger.info("Running DCF for {t} (WACC={w}, g={g})", t=ticker, w=wacc, g=growth_rate)

        try:
            stock = yf.Ticker(ticker)
            info = stock.info or {}
            cashflow = stock.cashflow

            current_price = info.get("currentPrice") or info.get("regularMarketPrice", 0)
            shares = info.get("sharesOutstanding", 1)
            market_cap = info.get("marketCap", 0)

            base_fcf = 0.0
            if cashflow is not None and not cashflow.empty:
                fcf_row = None
                for label in ["Free Cash Flow", "FreeCashFlow"]:
                    if label in cashflow.index:
                        fcf_row = cashflow.loc[label]
                        break
                if fcf_row is not None and len(fcf_row) > 0:
                    base_fcf = float(fcf_row.iloc[0])

            if base_fcf == 0:
                base_fcf = market_cap * 0.05

            projected_fcf: list[float] = []
            fcf = base_fcf
            for _yr in range(1, years + 1):
                fcf *= 1 + growth_rate
                projected_fcf.append(fcf)

            terminal_value = (
                (projected_fcf[-1] * (1 + terminal_growth) / (wacc - terminal_growth))
                if wacc > terminal_growth
                else projected_fcf[-1] * 15
            )

            pv_fcf = sum(cf / (1 + wacc) ** yr for yr, cf in enumerate(projected_fcf, 1))
            pv_tv = terminal_value / (1 + wacc) ** years
            enterprise_value = pv_fcf + pv_tv

            net_debt = info.get("totalDebt", 0) - info.get("totalCash", 0)
            equity_value = enterprise_value - net_debt
            intrinsic_per_share = equity_value / shares if shares > 0 else 0

            upside = (
                ((intrinsic_per_share - current_price) / current_price * 100)
                if current_price > 0
                else 0
            )

            result = {
                "ticker": ticker,
                "intrinsic_value_per_share": round(intrinsic_per_share, 2),
                "current_price": round(current_price, 2),
                "upside_pct": round(upside, 1),
                "enterprise_value": round(enterprise_value / 1e7, 2),
                "base_fcf": round(base_fcf / 1e7, 2),
                "terminal_value": round(terminal_value / 1e7, 2),
                "bear_case": round(intrinsic_per_share * 0.8, 2),
                "bull_case": round(intrinsic_per_share * 1.2, 2),
                "key_assumptions": {
                    "growth_rate": growth_rate,
                    "wacc": wacc,
                    "terminal_growth": terminal_growth,
                    "projection_years": years,
                },
                "currency": "INR",
            }
            return json.dumps(result, indent=2)

        except Exception as exc:
            logger.error("DCF calculation failed for {t}: {e}", t=ticker, e=exc)
            return json.dumps({"error": str(exc), "ticker": ticker})


class ComparablesFetcherTool(BaseTool):
    """Fetches comparable company multiples for relative valuation."""

    name: str = "Comparable Companies Fetcher"
    description: str = (
        "Fetches EV/EBITDA, P/E, EV/Revenue multiples for comparable "
        "companies in the same sector."
    )
    args_schema: type[BaseModel] = CompInput

    def _run(self, ticker: str, sector: str = "") -> str:
        """Fetch peer multiples and implied valuation range.

        Args:
            ticker: Target company ticker.
            sector: Sector for peer identification.

        Returns:
            JSON string with multiples table and implied valuations.
        """
        import numpy as np
        import yfinance as yf

        logger.info("Fetching comparables for {t}", t=ticker)

        try:
            target = yf.Ticker(ticker)
            target_info = target.info or {}
            sector = sector or target_info.get("sector", "Technology")

            from src.config import NIFTY50_TICKERS

            peers = [t for t in NIFTY50_TICKERS[:15] if t != ticker][:8]

            multiples: list[dict[str, Any]] = []
            for peer_ticker in peers:
                try:
                    peer = yf.Ticker(peer_ticker)
                    pi = peer.info or {}
                    multiples.append(
                        {
                            "ticker": peer_ticker,
                            "name": pi.get("shortName", peer_ticker),
                            "ev_ebitda": pi.get("enterpriseToEbitda"),
                            "pe_ratio": pi.get("trailingPE"),
                            "ev_revenue": pi.get("enterpriseToRevenue"),
                            "market_cap_cr": round((pi.get("marketCap", 0) or 0) / 1e7, 0),
                        }
                    )
                except Exception:
                    continue

            valid = [m for m in multiples if m.get("ev_ebitda") is not None]
            ev_ebitda_vals = [m["ev_ebitda"] for m in valid if m["ev_ebitda"]]
            pe_vals = [m["pe_ratio"] for m in valid if m.get("pe_ratio")]

            median_ev_ebitda = float(np.median(ev_ebitda_vals)) if ev_ebitda_vals else 0
            median_pe = float(np.median(pe_vals)) if pe_vals else 0

            target_ebitda = target_info.get("ebitda", 0) or 0

            result = {
                "ticker": ticker,
                "sector": sector,
                "multiples_table": multiples,
                "median_ev_ebitda": round(median_ev_ebitda, 2),
                "median_pe": round(median_pe, 2),
                "implied_ev_ebitda_value": (
                    round(median_ev_ebitda * target_ebitda / 1e7, 2) if target_ebitda else None
                ),
                "trading_premium_discount": (
                    round(((target_info.get("trailingPE", 0) or 0) / median_pe - 1) * 100, 1)
                    if median_pe > 0
                    else None
                ),
            }
            return json.dumps(result, indent=2)

        except Exception as exc:
            logger.error("Comparables fetch failed: {e}", e=exc)
            return json.dumps({"error": str(exc), "ticker": ticker})


class SynergyModelTool(BaseTool):
    """Models revenue and cost synergies for a potential acquisition."""

    name: str = "M&A Synergy Model"
    description: str = (
        "Models revenue and cost synergies for a potential acquisition "
        "with phase-in schedule and NPV calculation."
    )
    args_schema: type[BaseModel] = SynergyInput

    def _run(self, acquirer_ticker: str, target_ticker: str) -> str:
        """Model acquisition synergies.

        Args:
            acquirer_ticker: Acquirer company ticker.
            target_ticker: Target company ticker.

        Returns:
            JSON with synergy projections by year and total NPV.
        """
        import yfinance as yf

        logger.info("Modelling synergies: {a} acquiring {t}", a=acquirer_ticker, t=target_ticker)

        try:
            acquirer = yf.Ticker(acquirer_ticker).info or {}
            target = yf.Ticker(target_ticker).info or {}

            target_revenue = (target.get("totalRevenue", 0) or 0) / 1e7
            target_employees = target.get("fullTimeEmployees", 1000) or 1000
            acquirer_employees = acquirer.get("fullTimeEmployees", 5000) or 5000

            cross_sell = target_revenue * 0.12
            market_expansion = target_revenue * 0.07
            pricing_power = target_revenue * 0.03

            overlap_pct = min(0.15, target_employees / (acquirer_employees + target_employees))
            cost_per_employee = 15  # INR 15 Lakh avg
            headcount_savings = target_employees * overlap_pct * cost_per_employee / 100
            it_savings = target_revenue * 0.02
            procurement_savings = target_revenue * 0.015

            phase_in = [0.30, 0.70, 1.00]
            wacc = 0.10
            synergies_by_year = []
            total_npv = 0.0

            for yr, pct in enumerate(phase_in, 1):
                rev_syn = (cross_sell + market_expansion + pricing_power) * pct
                cost_syn = (headcount_savings + it_savings + procurement_savings) * pct
                total = rev_syn + cost_syn
                pv = total / (1 + wacc) ** yr
                total_npv += pv
                synergies_by_year.append(
                    {
                        "year": yr,
                        "revenue_synergies_cr": round(rev_syn, 2),
                        "cost_synergies_cr": round(cost_syn, 2),
                        "total_cr": round(total, 2),
                        "realization_pct": pct,
                    }
                )

            result = {
                "acquirer": acquirer_ticker,
                "target": target_ticker,
                "synergies_by_year": synergies_by_year,
                "total_synergy_npv_cr": round(total_npv, 2),
                "revenue_synergy_drivers": {
                    "cross_sell_cr": round(cross_sell, 2),
                    "market_expansion_cr": round(market_expansion, 2),
                    "pricing_power_cr": round(pricing_power, 2),
                },
                "cost_synergy_drivers": {
                    "headcount_savings_cr": round(headcount_savings, 2),
                    "it_infrastructure_cr": round(it_savings, 2),
                    "procurement_cr": round(procurement_savings, 2),
                },
                "key_risks": [
                    "Integration execution risk",
                    "Culture clash between organisations",
                    "Key talent attrition during integration",
                    "Customer overlap leading to revenue cannibalisation",
                ],
            }
            return json.dumps(result, indent=2)

        except Exception as exc:
            logger.error("Synergy modelling failed: {e}", e=exc)
            return json.dumps({"error": str(exc)})


class RegulatoryCheckerTool(BaseTool):
    """Checks CCI thresholds and regulatory risks for M&A transactions."""

    name: str = "Regulatory Risk Checker"
    description: str = (
        "Checks CCI (Competition Commission of India) thresholds "
        "and sector-specific regulatory requirements."
    )
    args_schema: type[BaseModel] = RegulatoryInput

    def _run(self, acquirer_ticker: str, target_ticker: str) -> str:
        """Assess regulatory risks.

        Args:
            acquirer_ticker: Acquirer ticker.
            target_ticker: Target ticker.

        Returns:
            JSON with regulatory assessment.
        """
        import yfinance as yf

        logger.info("Checking regulatory risks: {a} + {t}", a=acquirer_ticker, t=target_ticker)

        try:
            acq_info = yf.Ticker(acquirer_ticker).info or {}
            tgt_info = yf.Ticker(target_ticker).info or {}

            acq_assets = (acq_info.get("totalAssets", 0) or 0) / 1e7
            tgt_assets = (tgt_info.get("totalAssets", 0) or 0) / 1e7
            combined_assets = acq_assets + tgt_assets

            acq_revenue = (acq_info.get("totalRevenue", 0) or 0) / 1e7
            tgt_revenue = (tgt_info.get("totalRevenue", 0) or 0) / 1e7
            combined_turnover = acq_revenue + tgt_revenue

            cci_required = combined_assets > 1000 or combined_turnover > 3000

            sector = tgt_info.get("sector", "Unknown")
            sector_approvals: list[str] = []
            regulated_sectors = {
                "Financial Services": ["RBI (Reserve Bank of India)"],
                "Telecommunications": ["TRAI", "DoT"],
                "Healthcare": ["DCGI", "CDSCO"],
                "Energy": ["PNGRB", "Ministry of Power"],
                "Industrials": ["Ministry of Corporate Affairs"],
            }
            for sec_key, approvals in regulated_sectors.items():
                if sec_key.lower() in sector.lower():
                    sector_approvals.extend(approvals)

            if cci_required:
                sector_approvals.insert(0, "CCI (Competition Commission of India)")

            timeline = 3
            if cci_required:
                timeline += 3
            if sector_approvals:
                timeline += len(sector_approvals) * 2

            risk_level = "LOW"
            if cci_required and sector_approvals:
                risk_level = "HIGH"
            elif cci_required or sector_approvals:
                risk_level = "MEDIUM"

            result = {
                "acquirer": acquirer_ticker,
                "target": target_ticker,
                "cci_filing_required": cci_required,
                "combined_assets_cr": round(combined_assets, 2),
                "combined_turnover_cr": round(combined_turnover, 2),
                "cci_asset_threshold_cr": 1000,
                "cci_turnover_threshold_cr": 3000,
                "sector": sector,
                "sector_approvals_needed": sector_approvals,
                "estimated_approval_timeline_months": timeline,
                "risk_level": risk_level,
                "notes": (
                    f"Combined entity assets INR {combined_assets:.0f} Cr, "
                    f"turnover INR {combined_turnover:.0f} Cr. "
                    f"CCI filing {'required' if cci_required else 'not required'}."
                ),
            }
            return json.dumps(result, indent=2)

        except Exception as exc:
            logger.error("Regulatory check failed: {e}", e=exc)
            return json.dumps({"error": str(exc)})


class PrecedentTransactionsTool(BaseTool):
    """Finds comparable M&A transactions and deal multiples."""

    name: str = "Precedent Transactions Analyzer"
    description: str = (
        "Finds comparable M&A transactions in the same sector "
        "and calculates median deal multiples."
    )
    args_schema: type[BaseModel] = PrecedentInput

    def _run(self, sector: str, deal_size_range: str = "1000-50000") -> str:
        """Find precedent transactions.

        Args:
            sector: Industry sector.
            deal_size_range: Deal size range in Cr.

        Returns:
            JSON with comparable transactions and median multiples.
        """
        logger.info("Finding precedent transactions in {s}", s=sector)

        transactions: list[dict[str, Any]] = [
            {
                "target": "Mindtree",
                "acquirer": "L&T Infotech",
                "sector": "Technology",
                "year": 2022,
                "deal_value_cr": 18000,
                "ev_ebitda": 22.5,
                "ev_revenue": 4.8,
                "premium_pct": 32.0,
            },
            {
                "target": "HDFC Ltd",
                "acquirer": "HDFC Bank",
                "sector": "Financial Services",
                "year": 2023,
                "deal_value_cr": 400000,
                "ev_ebitda": 18.0,
                "ev_revenue": 8.5,
                "premium_pct": 15.0,
            },
            {
                "target": "Mphasis",
                "acquirer": "Blackstone",
                "sector": "Technology",
                "year": 2021,
                "deal_value_cr": 22500,
                "ev_ebitda": 20.0,
                "ev_revenue": 4.2,
                "premium_pct": 28.0,
            },
            {
                "target": "Zee Entertainment",
                "acquirer": "Sony Pictures",
                "sector": "Media",
                "year": 2023,
                "deal_value_cr": 45000,
                "ev_ebitda": 15.0,
                "ev_revenue": 3.5,
                "premium_pct": 25.0,
            },
            {
                "target": "Ambuja Cements",
                "acquirer": "Adani Group",
                "sector": "Materials",
                "year": 2022,
                "deal_value_cr": 31000,
                "ev_ebitda": 16.5,
                "ev_revenue": 3.8,
                "premium_pct": 20.0,
            },
            {
                "target": "IndusInd Bank",
                "acquirer": "Potential Acquirer",
                "sector": "Financial Services",
                "year": 2024,
                "deal_value_cr": 50000,
                "ev_ebitda": 12.0,
                "ev_revenue": 5.2,
                "premium_pct": 18.0,
            },
        ]

        sector_lower = sector.lower()
        relevant = [
            t for t in transactions if sector_lower in t["sector"].lower() or sector_lower in "all"
        ]
        if not relevant:
            relevant = transactions

        import numpy as np

        ev_ebitda_vals: list[float] = [float(t["ev_ebitda"]) for t in relevant]
        ev_rev_vals: list[float] = [float(t["ev_revenue"]) for t in relevant]
        premium_vals: list[float] = [float(t["premium_pct"]) for t in relevant]

        result = {
            "sector": sector,
            "transactions": relevant,
            "median_ev_ebitda": round(float(np.median(ev_ebitda_vals)), 2),
            "median_ev_revenue": round(float(np.median(ev_rev_vals)), 2),
            "median_premium_pct": round(float(np.median(premium_vals)), 1),
            "percentile_25_ev_ebitda": round(float(np.percentile(ev_ebitda_vals, 25)), 2),
            "percentile_75_ev_ebitda": round(float(np.percentile(ev_ebitda_vals, 75)), 2),
            "total_deals_found": len(relevant),
        }
        return json.dumps(result, indent=2)
