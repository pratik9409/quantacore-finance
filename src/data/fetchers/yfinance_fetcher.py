"""QuantaCore Data Fetchers — YFinance Integration.

Fetches fundamentals, price history, and corporate actions from Yahoo Finance.
"""

from __future__ import annotations

__all__ = ["YFinanceFetcher"]


from typing import TYPE_CHECKING

import yfinance as yf
from loguru import logger

from src.data.schemas import CompanyFundamentals, CorporateAction

if TYPE_CHECKING:
    import pandas as pd


class YFinanceFetcher:
    """Fetches financial data from Yahoo Finance via yfinance.

    All methods handle missing data gracefully — yfinance returns None
    for many fields, especially for Indian stocks.
    """

    def fetch_fundamentals(self, ticker: str) -> CompanyFundamentals:
        """Fetch company fundamentals.

        Args:
            ticker: Exchange ticker symbol (e.g. ``"TCS.NS"``).

        Returns:
            CompanyFundamentals with all available fields.
        """
        logger.info("Fetching fundamentals for {t}", t=ticker)
        stock = yf.Ticker(ticker)
        info = stock.info or {}

        def _safe(key: str, divisor: float = 1.0) -> float | None:
            val = info.get(key)
            if val is None:
                return None
            try:
                return float(val) / divisor
            except (TypeError, ValueError):
                return None

        return CompanyFundamentals(
            ticker=ticker,
            name=info.get("shortName", info.get("longName", ticker)),
            sector=info.get("sector", ""),
            market_cap=_safe("marketCap", 1e7),
            revenue=_safe("totalRevenue", 1e7),
            ebitda=_safe("ebitda", 1e7),
            net_income=_safe("netIncomeToCommon", 1e7),
            free_cash_flow=_safe("freeCashflow", 1e7),
            total_debt=_safe("totalDebt", 1e7),
            total_equity=_safe("totalStockholderEquity", 1e7),
            enterprise_value=_safe("enterpriseValue", 1e7),
            eps=_safe("trailingEps"),
            roe=_safe("returnOnEquity"),
            gross_margin=_safe("grossMargins"),
            ebitda_margin=_safe("ebitdaMargins"),
            pe_ratio=_safe("trailingPE"),
            ev_ebitda=_safe("enterpriseToEbitda"),
            ev_revenue=_safe("enterpriseToRevenue"),
            dividend_yield=_safe("dividendYield"),
            beta=_safe("beta"),
            employee_count=info.get("fullTimeEmployees"),
            currency="INR",
        )

    def fetch_price_history(
        self,
        ticker: str,
        years: int = 5,
    ) -> pd.DataFrame:
        """Fetch price history with rolling metrics.

        Args:
            ticker: Exchange ticker symbol.
            years: Years of history to fetch.

        Returns:
            DataFrame with Close, daily_return, rolling_volatility, rolling_beta.
        """
        logger.info("Fetching {y}yr price history for {t}", y=years, t=ticker)
        period = f"{years}y"
        df = yf.download(ticker, period=period, auto_adjust=True, progress=False)

        if df.empty:
            logger.warning("No price data for {t}", t=ticker)
            return df

        df["daily_return"] = df["Close"].pct_change()
        df["rolling_volatility_21d"] = df["daily_return"].rolling(21).std() * (252**0.5)

        try:
            nifty = yf.download("^NSEI", period=period, auto_adjust=True, progress=False)
            if not nifty.empty:
                nifty["nifty_return"] = nifty["Close"].pct_change()
                merged = df[["daily_return"]].join(nifty[["nifty_return"]], how="inner")
                rolling_cov = merged["daily_return"].rolling(252).cov(merged["nifty_return"])
                rolling_var = merged["nifty_return"].rolling(252).var()
                df["rolling_beta"] = rolling_cov / rolling_var
        except Exception as exc:
            logger.warning("Beta computation failed: {e}", e=exc)

        return df

    def fetch_corporate_actions(self, ticker: str) -> list[CorporateAction]:
        """Fetch dividends, stock splits, and other corporate actions.

        Args:
            ticker: Exchange ticker symbol.

        Returns:
            List of CorporateAction records.
        """
        logger.info("Fetching corporate actions for {t}", t=ticker)
        stock = yf.Ticker(ticker)
        actions: list[CorporateAction] = []

        divs = stock.dividends
        if divs is not None and not divs.empty:
            for date, value in divs.items():
                actions.append(
                    CorporateAction(
                        ticker=ticker,
                        action_type="dividend",
                        ex_date=str(date.date()),
                        value=float(value),
                        description=f"Dividend of {value} per share",
                    )
                )

        splits = stock.splits
        if splits is not None and not splits.empty:
            for date, ratio in splits.items():
                actions.append(
                    CorporateAction(
                        ticker=ticker,
                        action_type="split",
                        ex_date=str(date.date()),
                        value=float(ratio),
                        description=f"Stock split {ratio}:1",
                    )
                )

        logger.info("Found {n} corporate actions for {t}", n=len(actions), t=ticker)
        return actions
