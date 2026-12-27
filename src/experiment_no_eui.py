"""Controlled sensitivity experiment: Panther baseline excluding the EUI feature.

This module evaluates model performance when the undocumented 'eui' feature is
excluded from the baseline model's feature set.
"""

from __future__ import annotations

import json
from pathlib import Path

try:
    from train_baseline import (
        CATEGORICAL_FEATURES,
        NUMERIC_FEATURES,
        make_pipeline,
        run_training,
    )
except ModuleNotFoundError:
    from .train_baseline import (
        CATEGORICAL_FEATURES,
        NUMERIC_FEATURES,
        make_pipeline,
        run_training,
    )

WORKSPACE = Path(__file__).resolve().parents[1]
EXPERIMENT_MODEL_PATH = WORKSPACE / "models" / "panther_baseline_no_eui.joblib"
EXPERIMENT_METRICS_PATH = WORKSPACE / "reports" / "baseline_no_eui_metrics.json"
EXPERIMENT_REPORT_PATH = WORKSPACE / "reports" / "baseline_no_eui_evaluation.md"
EXPERIMENT_PREDICTIONS_PATH = (
    WORKSPACE / "reports" / "baseline_no_eui_test_predictions.csv"
)

# Explicitly exclude eui from numeric features for this experiment
EXPERIMENTAL_NUMERIC_FEATURES = [col for col in NUMERIC_FEATURES if col != "eui"]
EXPERIMENTAL_CATEGORICAL_FEATURES = list(CATEGORICAL_FEATURES)
EXPERIMENTAL_FEATURE_COLUMNS = (
    EXPERIMENTAL_NUMERIC_FEATURES + EXPERIMENTAL_CATEGORICAL_FEATURES
)


def make_experiment_pipeline():
    """Build a model pipeline configured for the no-eui feature set."""
    return make_pipeline(
        numeric_features=EXPERIMENTAL_NUMERIC_FEATURES,
        categorical_features=EXPERIMENTAL_CATEGORICAL_FEATURES,
    )


def run_experiment() -> dict:
    """Train and evaluate the baseline without eui, writing separate outputs."""
    report = run_training(
        numeric_features=EXPERIMENTAL_NUMERIC_FEATURES,
        categorical_features=EXPERIMENTAL_CATEGORICAL_FEATURES,
        model_path=EXPERIMENT_MODEL_PATH,
        metrics_path=EXPERIMENT_METRICS_PATH,
        report_path=EXPERIMENT_REPORT_PATH,
        predictions_path=EXPERIMENT_PREDICTIONS_PATH,
        excluded_features=["eui"],
        report_title="Enpres.x Baseline Sensitivity Experiment: Excluding EUI",
    )
    return report


def main() -> None:
    report = run_experiment()
    print(json.dumps(report, indent=2))
    print(f"MODEL={EXPERIMENT_MODEL_PATH}")
    print(f"METRICS={EXPERIMENT_METRICS_PATH}")
    print(f"REPORT={EXPERIMENT_REPORT_PATH}")
    print(f"PREDICTIONS={EXPERIMENT_PREDICTIONS_PATH}")


if __name__ == "__main__":
    main()
