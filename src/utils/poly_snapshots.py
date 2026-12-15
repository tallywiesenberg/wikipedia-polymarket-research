"""Single-outcome snapshots and within-bar statistics for notebook 03."""

import json
import re
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from .poly import fetch_event_by_slug, find_yes_market
from .poly_trades import (
    aggregate_fills,
    get_json,
    normalize_trades,
    prepare_fills,
    trade_pages,
)

CACHE_SCHEMA = "condition-taker-default-min-v1"
RAW_FIELDS = [
    "token_id",
    "condition_id",
    "timestamp",
    "price",
    "size",
    "side",
    "transaction_hash",
    "outcome",
    "outcome_index",
    "slug",
]


def utc(value):
    # Numeric input is always epoch seconds; naïve strings/datetimes are UTC.
    if isinstance(value, (int, float, np.integer, np.floating)):
        return pd.to_datetime(value, unit="s", utc=True)
    t = pd.Timestamp(value)
    if pd.isna(t):
        raise ValueError(f"Invalid timestamp: {value!r}")
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def resolve_token(token_id, request=get_json):
    if not isinstance(token_id, str) or not re.fullmatch(r"[1-9][0-9]*", token_id):
        raise ValueError("Paste the exact decimal token ID as a quoted string.")
    rows = request("/v2/tokens", {"token_id": token_id}).get("data")
    matches = [r for r in (rows or []) if r.get("token_id") == token_id]
    if len(matches) != 1 or not matches[0].get("condition_id"):
        raise ValueError(f"Could not uniquely resolve outcome token {token_id}.")
    return matches[0]


def normalize(raw):
    df = normalize_trades(raw, RAW_FIELDS)
    df["outcome_index"] = pd.to_numeric(df["outcome_index"]).astype("Int64")
    return df


def fetch_window(token, start, end, request=get_json, max_pages=250):
    start, end = utc(start), utc(end)
    if start >= end:
        raise ValueError("Use a nonempty interval.")
    condition = token["condition_id"]
    raw = []
    pages = trade_pages(condition, start, request, max_pages=max_pages)
    for page_number, rows in enumerate(pages, start=1):
        if page_number == 1 and not rows:
            raise ValueError(
                "Empty condition feed: cannot distinguish missing history from inactivity."
            )
        for row in rows:
            if row.get("condition_id", "").lower() != condition.lower():
                raise ValueError("Unexpected condition in trade feed.")
            if not isinstance(row.get("token_id"), str):
                raise ValueError("Invalid token ID in trade feed.")
            if (
                row["token_id"] == token["token_id"]
                and start <= utc(row["timestamp"]) < end
            ):
                raw.append(row)
    # Reverse the feed to preserve same-second fill order.
    return normalize(raw[::-1]), page_number


def read_snapshot(folder):
    pointer = folder / "CURRENT"
    if not pointer.exists():
        return None, None
    snapshot = folder / pointer.read_text(encoding="utf-8").strip()
    meta = json.loads((snapshot / "coverage.json").read_text(encoding="utf-8"))
    if meta["schema"] != CACHE_SCHEMA:
        raise ValueError("Cache schema differs; choose a fresh cache path.")
    return pd.read_parquet(snapshot / "trades.parquet"), meta


def write_snapshot(folder, data, meta):
    folder.mkdir(parents=True, exist_ok=True)
    name = "snapshot-" + uuid.uuid4().hex
    target = folder / name
    target.mkdir()
    data.to_parquet(target / "trades.parquet", index=False, engine="pyarrow")
    (target / "coverage.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    tmp = folder / (name + ".pointer")
    tmp.write_text(name, encoding="utf-8")
    tmp.replace(folder / "CURRENT")


def update_cache(
    token,
    start,
    end,
    root,
    overlap="1h",
    safety_lag="1h",
    request=get_json,
    max_pages=250,
    now=None,
):
    start, end = utc(start), utc(end)
    now = pd.Timestamp.now(tz="UTC") if now is None else utc(now)
    lag, overlap = pd.Timedelta(safety_lag), pd.Timedelta(overlap)
    if start >= end or lag < pd.Timedelta(0) or overlap < pd.Timedelta(0):
        raise ValueError("Use a nonempty interval and nonnegative lag/overlap.")
    folder = Path(root) / ("token=" + token["token_id"])
    old, meta = read_snapshot(folder)
    if meta and meta["condition_id"] != token["condition_id"]:
        raise ValueError("Cached condition differs for this token.")
    if meta:
        lo, hi = utc(meta["start"]), utc(meta["end"])
        if lo <= start and end <= hi:
            return old, meta, 0
    else:
        lo = hi = None

    # Conservative guard near the rolling-window boundary.
    fetchable_since = now - pd.DateOffset(years=3) + pd.Timedelta(days=1)
    if end > now - lag:
        raise ValueError(
            "END_UTC falls inside SAFETY_LAG. End earlier to avoid a fresh edge."
        )
    fetch_start, fetch_end = start, end
    keep = old is not None and start <= hi and end >= lo
    if keep and start >= lo and end > hi:
        fetch_start = max(lo, hi - overlap)
    if fetch_start < fetchable_since:
        if keep and lo <= fetchable_since <= hi and start >= lo and end > hi:
            fetch_start = fetchable_since
        else:
            raise ValueError(
                "Requested backfill approaches or predates the rolling three-year retention window."
            )

    fresh, page_count = fetch_window(token, fetch_start, fetch_end, request, max_pages)
    if keep:
        retained = old.loc[(old.timestamp < fetch_start) | (old.timestamp >= fetch_end)]
        data = pd.concat([retained, fresh], ignore_index=True)
        start, end = min(lo, fetch_start), max(hi, fetch_end)
    else:
        data, start, end = fresh, fetch_start, fetch_end
    data = data.sort_values("timestamp", kind="stable").reset_index(drop=True)
    meta = {
        "schema": CACHE_SCHEMA,
        "token_id": token["token_id"],
        "condition_id": token["condition_id"],
        "start": start.isoformat(),
        "end": end.isoformat(),
        "downloaded_at": now.isoformat(),
        "taker_only": True,
        "minimum_fill_shares_documented": 0.01,
    }
    write_snapshot(folder, data, meta)
    return data, meta, page_count


def make_bars(trades, coverage, start, end, freq, market_slug):
    start, end = utc(start), utc(end)
    w = pd.tseries.frequencies.to_offset(freq)
    if start >= end or w.nanos <= 0:
        raise ValueError("Use a positive fixed width and nonempty interval.")
    lo, hi = utc(coverage["start"]), utc(coverage["end"])
    aligned_start = start.floor(freq)
    # Include earlier cached fills as a causal seed when the cache covers the boundary.
    seed_boundary = aligned_start if not (lo < aligned_start <= hi) else lo.floor(freq)
    labels = pd.date_range(aligned_start + w, end.ceil(freq), freq=w)
    bars = pd.DataFrame(index=labels.rename("timestamp"))
    bars["covered"] = (labels - w >= max(lo, start)) & (labels <= min(hi, end))
    x = trades.loc[
        (trades.timestamp >= max(lo, seed_boundary)) & (trades.timestamp < min(hi, end))
    ].copy()
    x = x.sort_values("timestamp", kind="stable")
    x = prepare_fills(x, w)
    ohlc = aggregate_fills(x)

    def realized(s):
        p = s.to_numpy()
        return (
            np.sqrt(np.square(np.diff(np.log(p))).sum())
            if len(p) > 1 and (p > 0).all()
            else np.nan
        )

    ohlc["realized_volatility"] = x.groupby("bucket")["price"].agg(realized)
    bars = bars.join(ohlc)
    bars["coverage_status"] = np.where(
        ~bars.covered,
        "uncovered",
        np.where(
            bars.trade_count.isna(), "covered_no_observed_fill", "covered_with_fill"
        ),
    )
    for c in ohlc.columns:
        bars[c] = bars[c].where(bars.covered)
    for c in ["volume", "dollar_volume", "trade_count"]:
        bars.loc[bars.covered, c] = bars.loc[bars.covered, c].fillna(0)
    bars["trade_count"] = bars.trade_count.astype("Int64")
    bars["price"] = bars.close.groupby((~bars.covered).cumsum()).ffill()
    # If coverage includes the requested start, use the last actual fill strictly
    # before the first full bar as its causal seed. Never cross an uncovered gap.
    full = bars.index[bars.covered]
    if len(full):
        first_left = full[0] - w
        prior = x.loc[x.timestamp < first_left, "price"]
        if len(prior):
            segment = (~bars.covered).cumsum()
            mask = bars.covered & segment.eq(segment.loc[full[0]]) & bars.price.isna()
            bars.loc[mask, "price"] = prior.iloc[-1]
    bars["price"] = bars.price.where(bars.covered)
    bars["market_slug"] = market_slug
    return bars.reset_index()[
        ["market_slug", "timestamp", "price"]
        + [c for c in bars if c not in {"market_slug", "price"}]
    ]


def compare_hourly(bars_hourly, legacy, label="right"):
    """Read-only comparison on exact timestamps (never nearest-neighbor)."""
    if label not in {"left", "right"}:
        raise ValueError("LEGACY_LABEL must be left or right.")
    keys = ["market_slug", "timestamp"]
    check_cols = keys + ["price"]
    old = legacy[check_cols].copy()
    old["timestamp"] = old.timestamp.map(
        lambda t: (
            utc(float(t))
            if isinstance(t, str) and re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", t)
            else utc(t)
        )
    )
    old["price"] = pd.to_numeric(old.price, errors="raise")
    if label == "left":
        old["timestamp"] += pd.Timedelta(hours=1)
    new = bars_hourly[check_cols].copy()
    old = old.loc[
        old.market_slug.isin(new.market_slug)
        & old.timestamp.between(new.timestamp.min(), new.timestamp.max())
    ]
    merged = new.merge(
        old,
        how="outer",
        on=keys,
        suffixes=("_trade", "_legacy"),
        validate="one_to_one",
        indicator=True,
    ).sort_values(keys)
    merged["abs_difference"] = (merged.price_trade - merged.price_legacy).abs()
    stats = {
        "matched_timestamps": int(merged["_merge"].eq("both").sum()),
        "trade_only": int(merged["_merge"].eq("left_only").sum()),
        "legacy_only": int(merged["_merge"].eq("right_only").sum()),
        "matched_with_both_prices": int(merged.abs_difference.count()),
        "mean_absolute_difference": merged.abs_difference.mean(),
        "max_absolute_difference": merged.abs_difference.max(),
    }
    return merged, pd.Series(stats, name="hourly_comparison")


def get_trade_bars_from_slug(
    slug,
    start,
    end,
    cache_root,
    frequency="1h",
    market_question_contains=None,
    *,
    overlap="1h",
    safety_lag="1h",
    max_pages=250,
    request=get_json,
    now=None,
):
    """Resolve an event's Yes token and return cached, trade-derived bars."""
    event = fetch_event_by_slug(slug)
    market, tokens = find_yes_market(event, market_question_contains)
    token = resolve_token(str(tokens["yes"]), request=request)

    market_condition = str(market.get("conditionId") or "").lower()
    if market_condition and token["condition_id"].lower() != market_condition:
        raise ValueError("Resolved token condition differs from the event market.")

    trades, coverage, pages = update_cache(
        token,
        start,
        end,
        cache_root,
        overlap=overlap,
        safety_lag=safety_lag,
        request=request,
        max_pages=max_pages,
        now=now,
    )
    bars = make_bars(
        trades,
        coverage,
        start,
        end,
        frequency,
        market_slug=slug,
    )
    return bars, {
        "event_title": event.get("title"),
        "event_slug": event.get("slug") or slug,
        "market_slug": market.get("slug") or slug,
        "market_question": market.get("question"),
        "yes_token_id": token["token_id"],
        "pages_downloaded": pages,
        "coverage_start": coverage["start"],
        "coverage_end": coverage["end"],
    }
