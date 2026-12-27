"""Unit tests verifying that the experimental feature set excludes eui."""

import unittest

import numpy as np
import pandas as pd

from src.experiment_no_eui import (
    EXPERIMENTAL_FEATURE_COLUMNS,
    EXPERIMENTAL_NUMERIC_FEATURES,
    make_experiment_pipeline,
)
from src.train_baseline import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    WEATHER_COLUMNS,
    build_features,
)


class ExperimentNoEuiTests(unittest.TestCase):
    def test_experimental_feature_set_excludes_eui(self):
        """Confirm that eui is excluded from both numeric and overall feature lists."""
        self.assertNotIn("eui", EXPERIMENTAL_NUMERIC_FEATURES)
        self.assertNotIn("eui", EXPERIMENTAL_FEATURE_COLUMNS)

    def test_experimental_feature_set_preserves_all_other_features(self):
        """Confirm all other baseline features are preserved in exact order."""
        expected_numeric = [col for col in NUMERIC_FEATURES if col != "eui"]
        self.assertEqual(EXPERIMENTAL_NUMERIC_FEATURES, expected_numeric)
        self.assertEqual(
            EXPERIMENTAL_FEATURE_COLUMNS, expected_numeric + CATEGORICAL_FEATURES
        )

    def test_make_experiment_pipeline_excludes_eui(self):
        """Confirm the pipeline preprocessor does not expect or transform eui."""
        pipeline = make_experiment_pipeline()
        preprocessor = pipeline.named_steps["preprocessor"]
        numeric_columns = None
        for name, _, columns in preprocessor.transformers:
            if name == "numeric":
                numeric_columns = columns
                break
        self.assertIsNotNone(numeric_columns)
        self.assertNotIn("eui", numeric_columns)
        self.assertEqual(numeric_columns, EXPERIMENTAL_NUMERIC_FEATURES)

    def test_build_features_does_not_require_eui(self):
        """Confirm build_features succeeds even if eui is absent from the input DataFrame."""
        frame = pd.DataFrame(
            {
                "timestamp": pd.date_range("2017-01-01", periods=5, freq="h"),
                "building_id": ["Panther_lodging_Kirk"] * 5,
                "electricity": [10.0, 12.0, 14.0, 16.0, 18.0],
                "sqm": [1000.0] * 5,
                "yearbuilt": [2000.0] * 5,
                # Note: 'eui' is intentionally omitted
            }
        )
        for col in WEATHER_COLUMNS:
            frame[col] = 1.0

        featured = build_features(frame)
        self.assertIn("lag_1", featured.columns)
        self.assertIn("hour", featured.columns)
        self.assertNotIn("eui", featured.columns)


if __name__ == "__main__":
    unittest.main()
