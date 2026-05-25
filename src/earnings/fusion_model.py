"""QuantaCore EarningsAlpha — XGBoost Fusion Model.

Late fusion of acoustic, slide, and text features for earnings
guidance revision prediction, with SHAP explainability.
"""

from __future__ import annotations

__all__ = ["EarningsAlphaFusionModel"]

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import numpy as np
from loguru import logger

from src.config import Settings, get_settings
from src.data.schemas import (
    AcousticFeatures,
    EarningsSignal,
    FeatureContribution,
    SignalStrength,
    SlideFeatures,
    TextFeatures,
)

if TYPE_CHECKING:
    from pathlib import Path

_FEATURE_NAMES = [
    "pause_rate",
    "speech_rate_variance",
    "filler_density",
    "pitch_variance",
    "qa_hesitation_delta",
    "answer_latency",
    "forward_ratio",
    "guidance_present",
    "visual_complexity",
    "hedging_density",
    "guidance_confidence",
    "script_qa_consistency",
    "negative_language_acceleration",
]


def _classify_signal(prob: float) -> SignalStrength:
    """Classify probability into signal strength."""
    if prob >= 0.80:
        return SignalStrength.STRONG_BEARISH
    elif prob >= 0.65:
        return SignalStrength.BEARISH
    elif prob >= 0.45:
        return SignalStrength.NEUTRAL
    elif prob >= 0.30:
        return SignalStrength.BULLISH
    else:
        return SignalStrength.STRONG_BULLISH


class EarningsAlphaFusionModel:
    """XGBoost late fusion model for multimodal earnings signal prediction.

    Args:
        checkpoint_path: Path to saved XGBoost model.
        settings: Application settings.
    """

    def __init__(
        self,
        checkpoint_path: Path | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._model: Any = None
        self._model_version = "v0.0.0"

        if checkpoint_path and checkpoint_path.exists():
            self._load_model(checkpoint_path)

    def _load_model(self, path: Path) -> None:
        """Load a trained XGBoost model from disk."""
        try:
            import xgboost as xgb

            self._model = xgb.XGBClassifier()
            self._model.load_model(str(path))
            self._model_version = path.stem
            logger.info("Loaded fusion model from {p}", p=path)
        except Exception as exc:
            logger.warning("Failed to load fusion model: {e}", e=exc)
            self._model = None

    def build_feature_vector(
        self,
        acoustic: AcousticFeatures,
        slides: SlideFeatures,
        text: TextFeatures,
    ) -> np.ndarray:
        """Concatenate features from all three modalities.

        Args:
            acoustic: Acoustic features from audio.
            slides: Slide features from PDF.
            text: Text features from transcript.

        Returns:
            Numpy array of shape (13,).
        """
        vector = np.array(
            [
                acoustic.pause_rate,
                acoustic.speech_rate_variance,
                acoustic.filler_density,
                acoustic.pitch_variance,
                acoustic.qa_hesitation_delta,
                acoustic.answer_latency,
                slides.forward_ratio,
                float(slides.guidance_present),
                slides.visual_complexity,
                text.hedging_density,
                text.guidance_confidence,
                text.script_qa_consistency,
                text.negative_language_acceleration,
            ],
            dtype=np.float32,
        )

        return vector

    def predict(
        self,
        acoustic: AcousticFeatures,
        slides: SlideFeatures,
        text: TextFeatures,
        ticker: str = "",
        quarter: str = "",
    ) -> EarningsSignal:
        """Generate an earnings signal from multimodal features.

        Args:
            acoustic: Acoustic features.
            slides: Slide features.
            text: Text features.
            ticker: Company ticker.
            quarter: Quarter label.

        Returns:
            EarningsSignal with prediction and SHAP explanation.
        """
        X = self.build_feature_vector(acoustic, slides, text)

        if self._model is not None:
            prob = float(self._model.predict_proba(X.reshape(1, -1))[0][1])
            contributions = self._shap_explain(X)
        else:
            prob = self._heuristic_predict(X)
            contributions = [
                FeatureContribution(
                    feature_name=name,
                    shap_value=0.0,
                    feature_value=float(X[i]),
                )
                for i, name in enumerate(_FEATURE_NAMES)
            ]

        signal = EarningsSignal(
            ticker=ticker,
            quarter=quarter,
            revision_probability=round(prob, 4),
            signal_strength=_classify_signal(prob),
            feature_contributions=contributions,
            acoustic_features=acoustic,
            slide_features=slides,
            text_features=text,
            model_version=self._model_version,
            generated_at=datetime.now(UTC).isoformat(),
        )

        logger.info(
            "Prediction for {t}/{q}: prob={p:.3f}, signal={s}",
            t=ticker,
            q=quarter,
            p=prob,
            s=signal.signal_strength.value,
        )
        return signal

    def _heuristic_predict(self, X: np.ndarray) -> float:
        """Heuristic prediction when no trained model is available."""
        weights = np.array(
            [
                0.10,
                0.05,
                0.12,
                0.05,
                0.08,
                0.05,
                -0.15,
                -0.10,
                0.03,
                0.15,
                -0.10,
                -0.05,
                0.12,
            ]
        )
        raw = float(np.dot(X, weights))
        prob = 1.0 / (1.0 + np.exp(-raw))
        return float(np.clip(prob, 0.01, 0.99))

    def _shap_explain(self, X: np.ndarray) -> list[FeatureContribution]:
        """Compute SHAP feature contributions."""
        try:
            import shap

            explainer = shap.TreeExplainer(self._model)
            shap_values = explainer.shap_values(X.reshape(1, -1))
            if isinstance(shap_values, list):
                values = shap_values[1][0]
            else:
                values = shap_values[0]
            return [
                FeatureContribution(
                    feature_name=name,
                    shap_value=round(float(values[i]), 4),
                    feature_value=round(float(X[i]), 4),
                )
                for i, name in enumerate(_FEATURE_NAMES)
            ]
        except Exception as exc:
            logger.warning("SHAP explanation failed: {e}", e=exc)
            return [
                FeatureContribution(
                    feature_name=name,
                    shap_value=0.0,
                    feature_value=round(float(X[i]), 4),
                )
                for i, name in enumerate(_FEATURE_NAMES)
            ]

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        run_name: str = "earnings-fusion",
    ) -> dict[str, float]:
        """Train the XGBoost fusion model.

        Args:
            X_train: Training features of shape (n, 13).
            y_train: Binary labels of shape (n,).
            run_name: W&B run name.

        Returns:
            Dict with cv_auc, cv_precision, cv_recall, feature_importances.
        """
        import xgboost as xgb
        from sklearn.model_selection import cross_val_score

        logger.info("Training fusion model with {n} samples", n=len(X_train))

        pos_count = int(np.sum(y_train))
        neg_count = len(y_train) - pos_count
        scale_weight = neg_count / max(pos_count, 1)

        self._model = xgb.XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            scale_pos_weight=scale_weight,
            eval_metric="aucpr",
            use_label_encoder=False,
            random_state=42,
        )

        cv_auc = float(
            np.mean(
                cross_val_score(
                    self._model,
                    X_train,
                    y_train,
                    cv=5,
                    scoring="roc_auc",
                )
            )
        )
        cv_precision = float(
            np.mean(
                cross_val_score(
                    self._model,
                    X_train,
                    y_train,
                    cv=5,
                    scoring="precision",
                )
            )
        )
        cv_recall = float(
            np.mean(
                cross_val_score(
                    self._model,
                    X_train,
                    y_train,
                    cv=5,
                    scoring="recall",
                )
            )
        )

        self._model.fit(X_train, y_train)

        importances = dict(
            zip(
                _FEATURE_NAMES,
                self._model.feature_importances_.tolist(),
                strict=False,
            )
        )

        checkpoint_dir = self._settings.checkpoints_dir / "earnings"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        model_path = checkpoint_dir / f"{run_name}.json"
        self._model.save_model(str(model_path))
        self._model_version = run_name

        try:
            import wandb

            if self._settings.wandb_api_key:
                wandb.init(
                    project=self._settings.wandb_project,
                    name=run_name,
                    config={"n_estimators": 300, "max_depth": 6, "lr": 0.05},
                )
                wandb.log(
                    {
                        "cv_auc": cv_auc,
                        "cv_precision": cv_precision,
                        "cv_recall": cv_recall,
                        **importances,
                    }
                )
                wandb.finish()
        except Exception as exc:
            logger.warning("W&B logging failed: {e}", e=exc)

        metrics = {
            "cv_auc": round(cv_auc, 4),
            "cv_precision": round(cv_precision, 4),
            "cv_recall": round(cv_recall, 4),
            "feature_importances": importances,
        }
        logger.info("Training complete: {m}", m=metrics)
        return metrics
