import unittest

import numpy as np
import pandas as pd

from src.lagging import add_exp_lag_features, add_time_lag_features


class LaggingFeatureTests(unittest.TestCase):
    def test_exp_lags_use_elapsed_time_per_group(self):
        frame = pd.DataFrame(
            {
                "market_slug": ["b", "a", "b", "a", "b", "a", "b", "a", "a"],
                "timestamp": pd.date_range("2026-01-01", periods=9, freq="min"),
                "value": [10.0, 1.0, 11.0, 2.0, np.nan, 3.0, 13.0, 4.0, 5.0],
            }
        )
        lookback = 3
        taus = (2, 4)

        actual = add_exp_lag_features(
            frame,
            ["value"],
            taus=taus,
            L=lookback,
            group_col="market_slug",
        )

        for tau in taus:
            name = f"value_lag_tau{tau}"

            for _, group in actual.groupby("market_slug", sort=False):
                values = group["value"].to_numpy()
                times = (
                    group["timestamp"] - group["timestamp"].iloc[0]
                ).dt.total_seconds().to_numpy() / 60
                expected = np.full(len(group), np.nan)
                for i in range(1, len(group)):
                    if times[i] < lookback:
                        continue
                    in_window = (times[:i] >= times[i] - lookback) & (
                        times[:i] < times[i]
                    )
                    past_values = values[:i][in_window]
                    past_times = times[:i][in_window]
                    elapsed_weights = np.exp(
                        -(times[i] - past_times) / tau
                    )
                    expected[i] = np.dot(
                        elapsed_weights,
                        past_values,
                    ) / elapsed_weights.sum()
                np.testing.assert_allclose(
                    group[name].to_numpy(),
                    expected,
                    equal_nan=True,
                )

    def test_regular_minute_lags_match_finite_weighted_windows(self):
        frame = pd.DataFrame(
            {
                "market_slug": ["a"] * 5,
                "timestamp": pd.date_range("2026-01-01", periods=5, freq="min"),
                "value": [1.0, 2.0, 4.0, 8.0, 16.0],
            }
        )
        tau = 2
        lookback = 3

        actual = add_exp_lag_features(
            frame,
            ["value"],
            taus=(tau,),
            L=lookback,
            group_col="market_slug",
        )

        weights = np.exp(-np.arange(1, lookback + 1) / tau)
        weights /= weights.sum()
        expected = np.full(len(frame), np.nan)
        for i in range(lookback, len(frame)):
            expected[i] = np.dot(weights, frame["value"].iloc[i - lookback : i][::-1])
        np.testing.assert_allclose(
            actual["value_lag_tau2"].to_numpy(),
            expected,
            equal_nan=True,
        )

    def test_inplace_mode_appends_features_to_input(self):
        frame = pd.DataFrame(
            {
                "market_slug": ["a"] * 4,
                "timestamp": pd.date_range("2026-01-01", periods=4, freq="min"),
                "value": [1.0, 2.0, 4.0, 8.0],
            }
        )

        actual = add_exp_lag_features(
            frame,
            ["value"],
            taus=(1,),
            L=2,
            group_col="market_slug",
            sort=False,
            inplace=True,
        )

        self.assertIs(actual, frame)
        self.assertIn("value_lag_tau1", frame.columns)

    def test_time_lag_with_no_time_features_returns_without_sorting(self):
        frame = pd.DataFrame(
            {"timestamp": [2, 1], "value": [20, 10]},
            index=[5, 3],
        )

        actual = add_time_lag_features(frame, feature_cols=["value"])

        self.assertIs(actual, frame)
        pd.testing.assert_frame_equal(actual, frame)


if __name__ == "__main__":
    unittest.main()
