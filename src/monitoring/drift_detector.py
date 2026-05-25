"""QuantaCore Monitoring — Model Drift Detector.

Uses Evidently AI to detect distribution drift in FinSage model
inputs and outputs over time.
"""

from __future__ import annotations

__all__ = ["DriftDetector"]

from typing import TYPE_CHECKING, Any

from loguru import logger

from src.config import Settings, get_settings

if TYPE_CHECKING:
    import pandas as pd


class DriftDetector:
    """Detects data and prediction drift using Evidently AI.

    Args:
        settings: Application settings.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    def detect_data_drift(
        self,
        reference_data: pd.DataFrame,
        current_data: pd.DataFrame,
    ) -> dict[str, Any]:
        """Detect feature-level data drift between reference and current data.

        Args:
            reference_data: Historical baseline data.
            current_data: Recent production data.

        Returns:
            Dict with drift_detected, drift_score, per-feature drift results.
        """
        logger.info(
            "Running drift detection (ref={r} rows, curr={c} rows)",
            r=len(reference_data),
            c=len(current_data),
        )

        try:
            from evidently.metric_preset import DataDriftPreset
            from evidently.report import Report

            report = Report(metrics=[DataDriftPreset()])
            report.run(reference_data=reference_data, current_data=current_data)

            result_dict = report.as_dict()
            metrics = result_dict.get("metrics", [{}])
            drift_result = metrics[0].get("result", {}) if metrics else {}

            drift_detected = drift_result.get("dataset_drift", False)
            drift_share = drift_result.get("share_of_drifted_columns", 0.0)

            output = {
                "drift_detected": drift_detected,
                "drift_share": round(drift_share, 4),
                "n_features": len(reference_data.columns),
                "n_drifted": int(drift_share * len(reference_data.columns)),
            }

            logger.info("Drift detection result: {r}", r=output)
            return output

        except Exception as exc:
            logger.error("Drift detection failed: {e}", e=exc)
            return {
                "drift_detected": False,
                "error": str(exc),
            }

    def detect_prediction_drift(
        self,
        reference_predictions: pd.Series,
        current_predictions: pd.Series,
    ) -> dict[str, Any]:
        """Detect drift in model prediction distributions.

        Args:
            reference_predictions: Historical prediction values.
            current_predictions: Recent prediction values.

        Returns:
            Dict with drift detection results.
        """
        logger.info("Running prediction drift detection")

        try:
            from scipy import stats

            ks_stat, ks_pvalue = stats.ks_2samp(
                reference_predictions.values,
                current_predictions.values,
            )

            drift_detected = ks_pvalue < 0.05

            output = {
                "drift_detected": drift_detected,
                "ks_statistic": round(float(ks_stat), 4),
                "ks_pvalue": round(float(ks_pvalue), 4),
                "ref_mean": round(float(reference_predictions.mean()), 4),
                "curr_mean": round(float(current_predictions.mean()), 4),
                "ref_std": round(float(reference_predictions.std()), 4),
                "curr_std": round(float(current_predictions.std()), 4),
            }

            logger.info("Prediction drift: {r}", r=output)
            return output

        except Exception as exc:
            logger.error("Prediction drift detection failed: {e}", e=exc)
            return {"drift_detected": False, "error": str(exc)}
