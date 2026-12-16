# src/targets.py

from __future__ import annotations

import numpy as np
import pandas as pd


def add_directional_targets(
    panel: pd.DataFrame,
    horizons: tuple[int, ...] = (1, 5, 15, 30, 60),
    theta: float = 0.01,
    market_col: str = "market_slug",
    time_col: str = "timestamp",
    price_col: str = "price",
    sort: bool = True,
    inplace: bool = False,
) -> pd.DataFrame:
    """
    Add future price-change and direction-label targets.

    For each market m and time t:

        ret_fwd_tmins = price_{now+t} - price_t

    Direction label:

        +1 if future return > theta
        -1 if future return < -theta
         0 if move is small/noisy

    The 0 class can be dropped before training.

    Set sort=False only when the input is already sorted by market and time.
    Set inplace=True to append targets directly to the input dataframe.
    """
    out = panel if inplace else panel.copy()
    if sort:
        out.sort_values([market_col, time_col], inplace=True)

    # Ensure timestamps are actual datetimes
    out[time_col] = pd.to_datetime(out[time_col], utc=True)

    # Important: group by market so future prices do not cross markets
    grouped = out.groupby(market_col, sort=False, group_keys=False)
    market_positions = list(out.groupby(market_col, sort=False).indices.values())
    returns = grouped[price_col].diff()
    return_values = returns.to_numpy(dtype=np.float64, na_value=np.nan)

    for t in horizons:
        future_price = grouped[price_col].shift(-t)
        ret = future_price - out[price_col]

        out[f"price_fwd_{t}min"] = future_price.to_numpy()
        out[f"ret_fwd_{t}min"] = ret.to_numpy()
        direction = np.select(
            [ret > theta, ret < -theta],
            [1, -1],
            default=0,
        ).astype(float)

        # If future price is missing, target should also be missing
        direction[future_price.isna().to_numpy()] = np.nan
        out[f"dir_fwd_{t}min"] = direction

        future_volatility = np.full(len(out), np.nan)
        for positions in market_positions:
            market_returns = pd.Series(return_values[positions])
            future_volatility[positions] = (
                market_returns.shift(-t).rolling(t).std().to_numpy()
            )
        out[f"future_volatility_{t}min"] = future_volatility

    return out
