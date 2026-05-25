"""Tests for CrewAI Tools."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest


def test_dcf_calculator_returns_valid_range():
    """DCF calculator should return all required output fields."""
    with patch("yfinance.Ticker") as mock_ticker:
        mock_info = {
            "currentPrice": 3500, "sharesOutstanding": 366e7,
            "marketCap": 1.28e12, "totalDebt": 5000e7, "totalCash": 45000e7,
        }
        mock_ticker.return_value.info = mock_info
        mock_ticker.return_value.cashflow = MagicMock()
        mock_ticker.return_value.cashflow.empty = True

        from src.crew.tools import DCFCalculatorTool
        tool = DCFCalculatorTool()
        result = json.loads(tool._run("TCS.NS", 0.10, 0.10, 0.03, 5))

        assert "intrinsic_value_per_share" in result
        assert "current_price" in result
        assert "upside_pct" in result
        assert "bear_case" in result
        assert "bull_case" in result
        assert result["current_price"] == 3500


def test_synergy_model_positive_synergies():
    """Synergy model should return positive synergy values."""
    with patch("yfinance.Ticker") as mock_ticker:
        mock_ticker.return_value.info = {
            "totalRevenue": 50000e7, "fullTimeEmployees": 5000,
        }

        from src.crew.tools import SynergyModelTool
        tool = SynergyModelTool()
        result = json.loads(tool._run("RELIANCE.NS", "TCS.NS"))

        assert "synergies_by_year" in result
        assert len(result["synergies_by_year"]) == 3
        assert result["total_synergy_npv_cr"] > 0


def test_regulatory_checker_cci_threshold():
    """Regulatory checker should detect CCI filing requirements."""
    with patch("yfinance.Ticker") as mock_ticker:
        # Large companies above CCI threshold
        mock_ticker.return_value.info = {
            "totalAssets": 100000e7, "totalRevenue": 200000e7,
            "sector": "Technology",
        }

        from src.crew.tools import RegulatoryCheckerTool
        tool = RegulatoryCheckerTool()
        result = json.loads(tool._run("RELIANCE.NS", "TCS.NS"))

        assert result["cci_filing_required"] is True
        assert result["risk_level"] in ["LOW", "MEDIUM", "HIGH"]


def test_precedent_transactions_returns_deals():
    """Precedent transactions tool should return deal data."""
    from src.crew.tools import PrecedentTransactionsTool
    tool = PrecedentTransactionsTool()
    result = json.loads(tool._run("Technology", "1000-50000"))

    assert "transactions" in result
    assert len(result["transactions"]) > 0
    assert "median_ev_ebitda" in result
