"""Run EarningsAlpha backtesting."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from loguru import logger

from src.config import get_settings
from src.data.fetchers.yfinance_fetcher import YFinanceFetcher
from src.data.schemas import AcousticFeatures, EarningsSignal, SignalStrength, SlideFeatures, TextFeatures
from src.earnings.backtester import EarningsAlphaBacktester


def main() -> None:
    """Run backtest with synthetic signals and real price data."""
    settings = get_settings()
    logger.info("Starting EarningsAlpha backtest")

    fetcher = YFinanceFetcher()

    tickers = ["TCS.NS", "INFY.NS", "HDFCBANK.NS"]
    all_signals: list[EarningsSignal] = []
    all_prices = pd.DataFrame()

    for ticker in tickers:
        prices = fetcher.fetch_price_history(ticker, years=3)
        if not prices.empty:
            if all_prices.empty:
                all_prices = prices
            else:
                all_prices = pd.concat([all_prices, prices])

        for q in ["Q1FY2024", "Q2FY2024", "Q3FY2024"]:
            signal = EarningsSignal(
                ticker=ticker,
                quarter=q,
                revision_probability=float(np.random.uniform(0.3, 0.9)),
                signal_strength=SignalStrength.NEUTRAL,
                text_features=TextFeatures(hedging_density=float(np.random.uniform(1.0, 5.0))),
            )
            all_signals.append(signal)

    if all_prices.empty:
        logger.warning("No price data available, skipping backtest")
        return

    backtester = EarningsAlphaBacktester(settings)
    result = backtester.run_backtest(all_signals, all_prices, threshold=0.65)

    logger.info("Backtest Results:")
    logger.info("  Total Return: {r:.2%}", r=result.total_return)
    logger.info("  Sharpe Ratio: {s:.2f}", s=result.sharpe_ratio)
    logger.info("  Max Drawdown: {d:.2%}", d=result.max_drawdown)
    logger.info("  Win Rate: {w:.2%}", w=result.win_rate)
    logger.info("  Total Trades: {t}", t=result.total_trades)


if __name__ == "__main__":
    main()
