"""Tests for EarningsAlpha Pipeline."""

from __future__ import annotations

import numpy as np
import pytest

from src.data.schemas import AcousticFeatures, SlideFeatures, TextFeatures
from src.earnings.fusion_model import EarningsAlphaFusionModel


def test_fusion_build_feature_vector(
    sample_acoustic_features, sample_slide_features, sample_text_features,
):
    """Feature vector should have shape (13,)."""
    model = EarningsAlphaFusionModel()
    vector = model.build_feature_vector(
        sample_acoustic_features, sample_slide_features, sample_text_features,
    )
    assert vector.shape == (13,)
    assert vector.dtype == np.float32


def test_fusion_predict_returns_signal(
    sample_acoustic_features, sample_slide_features, sample_text_features,
):
    """Prediction should return valid EarningsSignal."""
    model = EarningsAlphaFusionModel()
    signal = model.predict(
        sample_acoustic_features, sample_slide_features, sample_text_features,
        ticker="TCS.NS", quarter="Q3FY2024",
    )
    assert 0.0 <= signal.revision_probability <= 1.0
    assert signal.ticker == "TCS.NS"
    assert signal.quarter == "Q3FY2024"
    assert signal.signal_strength is not None


def test_fusion_heuristic_predict():
    """Heuristic prediction should work without trained model."""
    model = EarningsAlphaFusionModel()
    X = np.random.rand(13).astype(np.float32)
    prob = model._heuristic_predict(X)
    assert 0.01 <= prob <= 0.99


def test_text_analyzer_hedging_density():
    """Text analyzer should detect hedging phrases."""
    from src.earnings.text_analyzer import EarningsTextAnalyzer
    analyzer = EarningsTextAnalyzer()
    text = (
        "We believe that approximately we expect the results may be subject to "
        "market conditions. We could potentially see growth if conditions permit."
    )
    features = analyzer.analyze(text)
    assert features.hedging_density > 0


def test_backtester_empty_signals():
    """Backtester with empty signals should return zero trades."""
    import pandas as pd
    from src.earnings.backtester import EarningsAlphaBacktester

    backtester = EarningsAlphaBacktester()
    result = backtester.run_backtest([], pd.DataFrame(), threshold=0.7)
    assert result.total_trades == 0
