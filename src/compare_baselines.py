"""Compare the saved one-hour-ahead model against previous-hour and previous-day baselines.

Reads ``reports/baseline_test_predictions.csv`` and evaluates all three methods
on the exact same subset of held-out test rows that have a valid strictly
one-hour-prior observed electricity reading for the same building.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


WORKSPACE = Path(__file__).resolve().parents[1]
PREDICTIONS_PATH = WORKSPACE / "reports" / "baseline_test_predictions.csv"


def _error_metrics(actual: pd.Series, predicted: pd.Series) -> dict[str, float]:
    errors = actual - predicted
    return {
        "mae": float(errors.abs().mean()),
        "rmse": float(np.sqrt((errors.pow(2)).mean())),
    }


def compare_baselines(predictions: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Compare model, previous-hour, and same-hour-previous-day on common rows."""
    required = {
        "timestamp",
        "building_id",
        "electricity",
        "model_prediction",
        "same_hour_previous_day",
    }
    missing = sorted(required - set(predictions.columns))
    if missing:
        raise ValueError("Predictions frame is missing columns: " + ", ".join(missing))

    data = predictions.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    for column in ("electricity", "model_prediction", "same_hour_previous_day"):
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data = data.sort_values(["building_id", "timestamp"]).reset_index(drop=True)
    grouped = data.groupby("building_id", sort=False)
    prev_timestamp = grouped["timestamp"].shift(1)
    prev_electricity = grouped["electricity"].shift(1)
    data["previous_hour"] = prev_electricity.where(
        (data["timestamp"] - prev_timestamp) == pd.Timedelta(hours=1)
    )

    common = data.dropna(
        subset=[
            "electricity",
            "model_prediction",
            "previous_hour",
            "same_hour_previous_day",
        ]
    ).copy()
    if common.empty:
        raise ValueError("No common eligible rows remain for baseline comparison")

    actual = common["electricity"]
    results = {
        "source_rows": int(len(data)),
        "common_rows": int(len(common)),
        "dropped_rows_without_contiguous_prev_hour": int(len(data) - len(common)),
        "test_start": str(common["timestamp"].min()),
        "test_end": str(common["timestamp"].max()),
        "model": _error_metrics(actual, common["model_prediction"]),
        "previous_hour": _error_metrics(actual, common["previous_hour"]),
        "same_hour_previous_day": _error_metrics(actual, common["same_hour_previous_day"]),
    }
    return common, results


def main() -> None:
    predictions = pd.read_csv(PREDICTIONS_PATH, parse_dates=["timestamp"])
    _, results = compare_baselines(predictions)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
