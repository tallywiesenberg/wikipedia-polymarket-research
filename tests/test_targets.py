import unittest

import numpy as np
import pandas as pd

from src.targets import add_directional_targets


class DirectionalTargetTests(unittest.TestCase):
    def test_targets_and_forward_volatility_stay_within_market(self):
        frame = pd.DataFrame(
            {
                "market_slug": ["b", "a", "b", "a", "b", "a", "b", "a"],
                "timestamp": pd.date_range("2026-01-01", periods=8, freq="min"),
                "price": [0.2, 0.1, 0.4, 0.2, 0.5, 0.15, 0.3, 0.25],
            }
        )

        actual = add_directional_targets(frame, horizons=(1, 2), theta=0.1)
        expected = frame.sort_values(["market_slug", "timestamp"]).copy()
        returns = expected.groupby("market_slug")["price"].diff()

        for horizon in (1, 2):
            future_price = expected.groupby("market_slug")["price"].shift(-horizon)
            future_return = future_price - expected["price"]
            direction = np.select(
                [future_return > 0.1, future_return < -0.1],
                [1, -1],
                default=0,
            ).astype(float)
            direction[future_price.isna().to_numpy()] = np.nan
            future_volatility = returns.groupby(expected["market_slug"]).transform(
                lambda values: values.shift(-horizon).rolling(horizon).std()
            )

            pd.testing.assert_series_equal(
                actual[f"price_fwd_{horizon}min"],
                future_price.rename(f"price_fwd_{horizon}min"),
            )
            pd.testing.assert_series_equal(
                actual[f"ret_fwd_{horizon}min"],
                future_return.rename(f"ret_fwd_{horizon}min"),
            )
            np.testing.assert_allclose(
                actual[f"dir_fwd_{horizon}min"],
                direction,
                equal_nan=True,
            )
            np.testing.assert_allclose(
                actual[f"future_volatility_{horizon}min"],
                future_volatility,
                equal_nan=True,
            )

    def test_inplace_mode_reuses_sorted_input(self):
        frame = pd.DataFrame(
            {
                "market_slug": ["a"] * 4,
                "timestamp": pd.date_range("2026-01-01", periods=4, freq="min"),
                "price": [0.1, 0.2, 0.3, 0.4],
            }
        )

        actual = add_directional_targets(
            frame,
            horizons=(1,),
            sort=False,
            inplace=True,
        )

        self.assertIs(actual, frame)
        self.assertIn("ret_fwd_1min", frame.columns)


if __name__ == "__main__":
    unittest.main()
