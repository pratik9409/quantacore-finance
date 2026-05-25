"""QuantaCore Monitoring — Unified Experiment Tracker.

Provides a unified interface for W&B and MLflow experiment tracking.
"""

from __future__ import annotations

__all__ = ["ExperimentTracker"]

from typing import Any

from loguru import logger

from src.config import Settings, get_settings


class ExperimentTracker:
    """Unified experiment tracking interface for W&B and MLflow.

    Args:
        settings: Application settings.
        backend: Tracking backend — ``"wandb"``, ``"mlflow"``, or ``"both"``.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        backend: str = "wandb",
    ) -> None:
        self._settings = settings or get_settings()
        self._backend = backend
        self._wandb_run: Any = None
        self._mlflow_run_id: str | None = None

    def start_run(
        self,
        run_name: str,
        config: dict[str, Any] | None = None,
    ) -> None:
        """Start a new experiment run.

        Args:
            run_name: Name for this run.
            config: Run configuration parameters.
        """
        if self._backend in ("wandb", "both") and self._settings.wandb_api_key:
            try:
                import wandb

                self._wandb_run = wandb.init(
                    project=self._settings.wandb_project,
                    entity=self._settings.wandb_entity or None,
                    name=run_name,
                    config=config or {},
                )
                logger.info("W&B run started: {n}", n=run_name)
            except Exception as exc:
                logger.warning("W&B init failed: {e}", e=exc)

        if self._backend in ("mlflow", "both"):
            try:
                import mlflow

                mlflow.set_experiment(self._settings.wandb_project)
                run = mlflow.start_run(run_name=run_name)
                self._mlflow_run_id = run.info.run_id
                if config:
                    mlflow.log_params(config)
                logger.info("MLflow run started: {n}", n=run_name)
            except Exception as exc:
                logger.warning("MLflow init failed: {e}", e=exc)

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        """Log metrics to active backends.

        Args:
            metrics: Key-value metric pairs.
            step: Optional step number.
        """
        if self._backend in ("wandb", "both") and self._wandb_run:
            try:
                import wandb

                wandb.log(metrics, step=step)
            except Exception as exc:
                logger.warning("W&B log failed: {e}", e=exc)

        if self._backend in ("mlflow", "both") and self._mlflow_run_id:
            try:
                import mlflow

                mlflow.log_metrics(metrics, step=step or 0)
            except Exception as exc:
                logger.warning("MLflow log failed: {e}", e=exc)

    def log_artifact(self, artifact_path: str, artifact_type: str = "model") -> None:
        """Log an artifact file.

        Args:
            artifact_path: Path to the artifact.
            artifact_type: Type label for the artifact.
        """
        if self._backend in ("wandb", "both") and self._wandb_run:
            try:
                import wandb

                artifact = wandb.Artifact(artifact_type, type=artifact_type)
                artifact.add_file(artifact_path)
                self._wandb_run.log_artifact(artifact)
            except Exception as exc:
                logger.warning("W&B artifact log failed: {e}", e=exc)

        if self._backend in ("mlflow", "both") and self._mlflow_run_id:
            try:
                import mlflow

                mlflow.log_artifact(artifact_path)
            except Exception as exc:
                logger.warning("MLflow artifact log failed: {e}", e=exc)

    def end_run(self) -> None:
        """End the active experiment run."""
        if self._wandb_run:
            try:
                import wandb

                wandb.finish()
                self._wandb_run = None
                logger.info("W&B run finished")
            except Exception as exc:
                logger.warning("W&B finish failed: {e}", e=exc)

        if self._mlflow_run_id:
            try:
                import mlflow

                mlflow.end_run()
                self._mlflow_run_id = None
                logger.info("MLflow run finished")
            except Exception as exc:
                logger.warning("MLflow finish failed: {e}", e=exc)
