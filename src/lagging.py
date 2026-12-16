from collections.abc import Sequence

import numpy as np
import pandas as pd


def add_exp_lag_features(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    taus: Sequence[float] = (2, 12),
    L: int = 60,
    time_col: str = "timestamp",
    group_col: str | None = None,
    sort: bool = True,
    inplace: bool = False,
) -> pd.DataFrame:
    """
    Add finite-window, time-aware exponentially weighted lagged features.

    L and taus are in minutes. For each row, observations from the preceding
    L minutes are weighted by their actual timestamp distance. If group_col
    is set, each group's history is computed independently. When sort=False,
    rows must already be ordered by group and timestamp. inplace=True appends
    the features directly to df to reduce memory use.
    """
    if L < 1:
        raise ValueError("L must be greater than zero")
    if any(tau <= 0 for tau in taus):
        raise ValueError("All taus must be greater than zero")

    feature_cols = list(feature_cols)
    taus = tuple(taus)
    if not feature_cols or not taus:
        return df
    if df.empty:
        return df if inplace else df.copy()

    timestamps = pd.to_datetime(df[time_col], utc=True)
    if timestamps.isna().any():
        raise ValueError(f"{time_col} must not contain missing timestamps")

    out = df if inplace else df.copy()
    out[time_col] = timestamps
    sort_cols = [group_col, time_col] if group_col is not None else time_col
    if sort:
        out.sort_values(sort_cols, inplace=True)
    if group_col is None:
        groups = [np.arange(len(out))]
    else:
        groups = list(out.groupby(group_col, sort=False).indices.values())

    minute_ns = pd.Timedelta(minutes=1).value
    lookback_minutes = float(L)
    time_ns = out[time_col].astype("int64").to_numpy()
    group_data = []
    for positions in groups:
        group_ns = time_ns[positions]
        group_minutes = (group_ns - group_ns[0]).astype(np.float64) / minute_ns
        is_minutely_regular = len(positions) > 1 and np.all(
            np.diff(group_ns) == minute_ns
        )
        group_data.append((positions, group_minutes, is_minutely_regular))

    for tau_label in taus:
        tau = float(tau_label)
        decay = np.exp(-1.0 / tau)
        finite_weight_sum = -np.expm1(-L / tau) / (1.0 - decay)
        weight_sums_by_size = {}

        for col in feature_cols:
            values = out[col].to_numpy(dtype=np.float64, na_value=np.nan)
            result = np.full(len(out), np.nan)

            for positions, group_minutes, is_minutely_regular in group_data:
                group_values = values[positions]
                size = len(positions)
                if size < 2:
                    continue

                group_result = result[positions]
                if is_minutely_regular:
                    shifted = np.empty(size, dtype=np.float64)
                    shifted[0] = 0.0
                    shifted[1:] = group_values[:-1]
                    shifted = np.where(np.isnan(shifted), 0.0, shifted)

                    ewm_mean = (
                        pd.Series(shifted)
                        .ewm(alpha=1.0 - decay, adjust=True)
                        .mean()
                        .to_numpy()
                    )
                    if size not in weight_sums_by_size:
                        weight_sums_by_size[size] = (
                            -np.expm1(-np.arange(1, size + 1) / tau)
                            / (1.0 - decay)
                        )
                    all_weight_sums = weight_sums_by_size[size]
                    weighted_prefix = ewm_mean * all_weight_sums
                    group_result[L:] = (
                        weighted_prefix[L:]
                        - decay**L * weighted_prefix[:-L]
                    ) / finite_weight_sum

                    missing_prefix = np.concatenate(
                        ([0], np.isnan(group_values).cumsum())
                    )
                    invalid_windows = (
                        missing_prefix[L:size] - missing_prefix[: size - L]
                    )
                    group_result[L:][invalid_windows > 0] = np.nan
                else:
                    chunk_minutes = max(1.0, 600.0 * tau)
                    chunk_ids = np.floor(group_minutes / chunk_minutes).astype(
                        np.int64
                    )
                    chunk_starts = np.r_[
                        0, np.flatnonzero(np.diff(chunk_ids)) + 1
                    ]
                    chunk_ends = np.r_[chunk_starts[1:], size]

                    for chunk_start, chunk_end in zip(chunk_starts, chunk_ends):
                        chunk_origin = chunk_ids[chunk_start] * chunk_minutes
                        source_start = np.searchsorted(
                            group_minutes,
                            chunk_origin - lookback_minutes,
                            side="left",
                        )
                        source_times = group_minutes[source_start:chunk_end]
                        weights = np.exp((source_times - chunk_origin) / tau)
                        weight_prefix = np.r_[0.0, np.cumsum(weights)]

                        output_positions = np.arange(chunk_start, chunk_end)
                        window_starts = np.searchsorted(
                            group_minutes,
                            group_minutes[output_positions] - lookback_minutes,
                            side="left",
                        )
                        local_starts = window_starts - source_start
                        local_ends = output_positions - source_start
                        weight_sums = (
                            weight_prefix[local_ends] - weight_prefix[local_starts]
                        )

                        source_values = group_values[source_start:chunk_end]
                        valid_values = np.where(
                            np.isnan(source_values), 0.0, source_values
                        )
                        value_prefix = np.r_[
                            0.0, np.cumsum(weights * valid_values)
                        ]
                        weighted_sums = (
                            value_prefix[local_ends] - value_prefix[local_starts]
                        )

                        missing_prefix = np.r_[
                            0, np.isnan(source_values).cumsum()
                        ]
                        missing_windows = (
                            missing_prefix[local_ends] - missing_prefix[local_starts]
                        )
                        warmed_up = group_minutes[output_positions] >= L
                        valid_windows = (
                            warmed_up & (weight_sums > 0) & (missing_windows == 0)
                        )
                        chunk_result = np.full(len(output_positions), np.nan)
                        chunk_result[valid_windows] = (
                            weighted_sums[valid_windows] / weight_sums[valid_windows]
                        )
                        group_result[output_positions] = chunk_result

                result[positions] = group_result

            out[f"{col}_lag_tau{tau_label}"] = result

    return out


def add_time_lag_features(
    df: pd.DataFrame,
    feature_cols: Sequence[str] | None = None,
    L: int = 60,
    time_col: str = "timestamp",
    group_col: str | None = None,
) -> pd.DataFrame:
    """
    Add simple lagged values for datetime or timedelta features.
    """
    if feature_cols is None:
        feature_cols = [
            col
            for col in df.columns
            if pd.api.types.is_datetime64_any_dtype(df[col].dtype)
            or pd.api.types.is_timedelta64_dtype(df[col].dtype)
        ]
    else:
        feature_cols = [
            col
            for col in feature_cols
            if pd.api.types.is_datetime64_any_dtype(df[col].dtype)
            or pd.api.types.is_timedelta64_dtype(df[col].dtype)
        ]

    if not feature_cols:
        return df

    sort_cols = [group_col, time_col] if group_col is not None else time_col
    out = df.sort_values(sort_cols).copy()
    grouped = out.groupby(group_col, sort=False) if group_col is not None else None
    lagged = {}
    for col in feature_cols:
        for lag in range(1, L + 1):
            name = f"{col}_lag_{lag}"
            lagged[name] = (
                grouped[col].shift(lag) if grouped is not None else out[col].shift(lag)
            )

    lagged_frame = pd.DataFrame(lagged, index=out.index)
    out = out.drop(columns=lagged_frame.columns, errors="ignore")
    return out.join(lagged_frame)


def add_rolling_sum(
    df: pd.DataFrame,
    columns: Sequence[str],
    window: int = 6,
) -> pd.DataFrame:
    """
    Calculate rolling sum for specified columns in a pandas dataframe.
    """
    df = df.copy()
    for col in columns:
        df[f"{col}_rolling_sum_{window}"] = (
            df[col].shift(1).rolling(window=window).sum()
        )
    return df
