"""MLflow tracking utilities."""

from contextlib import contextmanager
from typing import Any

import mlflow


class ExperimentTracker:
    """Wrapper for MLflow experiment tracking."""

    def __init__(self, experiment_name: str, tracking_uri: str | None = None):
        """Initialize the experiment tracker.

        Args:
            experiment_name: Name of the MLflow experiment
            tracking_uri: Optional MLflow tracking URI (defaults to local mlruns/)
        """
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)

        mlflow.set_experiment(experiment_name)
        self.experiment_name = experiment_name

    @contextmanager
    def run(self, run_name: str | None = None, tags: dict[str, str] | None = None):
        """Context manager for an MLflow run.

        Args:
            run_name: Optional name for this run
            tags: Optional tags to add to the run

        Yields:
            The active MLflow run
        """
        with mlflow.start_run(run_name=run_name, tags=tags) as run:
            yield run

    @staticmethod
    def log_params(params: dict[str, Any]) -> None:
        """Log parameters to the active run."""
        mlflow.log_params(params)

    @staticmethod
    def log_metrics(metrics: dict[str, float], step: int | None = None) -> None:
        """Log metrics to the active run."""
        mlflow.log_metrics(metrics, step=step)

    @staticmethod
    def log_artifact(local_path: str, artifact_path: str | None = None) -> None:
        """Log an artifact to the active run."""
        mlflow.log_artifact(local_path, artifact_path)
