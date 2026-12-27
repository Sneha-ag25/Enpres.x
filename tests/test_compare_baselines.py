"""Unit tests for the one-hour-ahead baseline comparison helper."""

import unittest

import pandas as pd

from src.compare_baselines import compare_baselines


class CompareBaselinesTests(unittest.TestCase):
    def test_aligns_model_previous_hour_and_previous_day_on_contiguous_rows(self):
        predictions = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(
                    [
                        "2017-09-13 08:00:00",  # dropped: no prior hour
                        "2017-09-13 09:00:00",  # kept
                        "2017-09-13 11:00:00",  # dropped: 2-hour gap
                        "2017-09-13 12:00:00",  # kept
                    ]
                ),
                "building_id": ["Panther_A"] * 4,
                "electricity": [10.0, 12.0, 20.0, 24.0],
                "model_prediction": [10.0, 11.0, 19.0, 22.0],
                "same_hour_previous_day": [8.0, 8.0, 16.0, 16.0],
            }
        )

        common, results = compare_baselines(predictions)

        self.assertEqual(len(common), 2)
        self.assertEqual(results["common_rows"], 2)
        self.assertEqual(results["dropped_rows_without_contiguous_prev_hour"], 2)
        # Rows kept: 09:00 (err: model=1, prev_h=2, prev_d=4) and 12:00 (err: model=2, prev_h=4, prev_d=8)
        self.assertAlmostEqual(results["model"]["mae"], 1.5)
        self.assertAlmostEqual(results["previous_hour"]["mae"], 3.0)
        self.assertAlmostEqual(results["same_hour_previous_day"]["mae"], 6.0)


if __name__ == "__main__":
    unittest.main()
