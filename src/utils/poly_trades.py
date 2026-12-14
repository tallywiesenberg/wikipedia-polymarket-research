"""Public Polymarket taker executions and coverage-aware market bars."""

import json
import re
import time
from email.utils import parsedate_to_datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

from .poly import DATA_API, fetch_event_by_slug, find_yes_market

COVERAGE_KEY = b"polymarket_v2_taker_coverage"
RAW_COLUMNS = [
    "timestamp",
    "condition_id",
    "token_id",
    "transaction_hash",
    "side",
    "price",
    "size",
    "proxy_wallet",
    "outcome",
    "feed_order",
    "raw_json",
]


def resolve_yes_market(slug, question_contains=None):
    """Match the legacy first binary market selection and retain its condition ID."""
    market, tokens = find_yes_market(fetch_event_by_slug(slug), question_contains)
    condition = str(market.get("conditionId", "")).lower()
    if not re.fullmatch(r"0x[0-9a-f]{64}", condition):
        raise ValueError(f"{slug} has an invalid condition ID")
    if tokens["yes"] == tokens["no"] or not all(
        isinstance(token, str) and token.isdecimal() for token in tokens.values()
    ):
        raise ValueError(f"{slug} has invalid outcome token IDs")
    return {
        "market_slug": slug,
        "market_title": market.get("question") or "",
        "condition_id": condition,
        "token_map": tokens,
    }


def get_json(path, params, *, session=requests, attempts=5):
    for attempt in range(attempts):
        try:
            response = session.get(f"{DATA_API}{path}", params=params, timeout=30)
        except (requests.ConnectionError, requests.Timeout):
            if attempt == attempts - 1:
                raise
            time.sleep(2**attempt)
            continue
        if (
            response.status_code not in {429, 500, 502, 503, 504}
            or attempt == attempts - 1
        ):
            response.raise_for_status()
            return response.json()
        delay = 2**attempt
        retry_after = response.headers.get("Retry-After")
        if retry_after:
            try:
                delay = float(retry_after)
            except ValueError:
                try:
                    delay = (
                        pd.Timestamp(parsedate_to_datetime(retry_after))
                        - pd.Timestamp.now(tz="UTC")
                    ).total_seconds()
                except (TypeError, ValueError, OverflowError):
                    pass
        time.sleep(max(0, delay))


def _normalize(rows):
    frame = normalize_trades(rows, RAW_COLUMNS)
    frame["feed_order"] = frame["feed_order"].astype("int64")
    return frame


def normalize_trades(rows, columns):
    frame = pd.DataFrame(rows, columns=columns)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], unit="s", utc=True)
    for column in frame.columns.difference(
        ["timestamp", "price", "size", "feed_order", "outcome_index"]
    ):
        frame[column] = frame[column].astype("string")
    for column in ("price", "size"):
        frame[column] = pd.to_numeric(frame[column]).astype(float)
    if (
        not frame["price"].between(0, 1).all()
        or not (np.isfinite(frame["size"]) & frame["size"].gt(0)).all()
    ):
        raise ValueError("Invalid execution price or size")
    return frame


def trade_pages(condition, start, request, *, limit=1000, max_pages=None):
    """Yield newest-first pages until the feed crosses start, including ties."""
    if not 1 <= limit <= 1000 or (max_pages is not None and max_pages < 1):
        raise ValueError("Invalid trade page limit or page budget")
    params = {"condition": condition, "limit": limit, "taker_only": "true"}
    seen = set()
    previous = None
    while True:
        if max_pages is not None and len(seen) >= max_pages:
            raise ValueError(
                f"MAX_PAGES exhausted before covering {start} for {condition}"
            )
        page = request("/v2/trades", params.copy())
        data, pagination = page.get("data"), page.get("pagination")
        if (
            not isinstance(data, list)
            or not isinstance(pagination, dict)
            or "next_cursor" not in pagination
        ):
            raise ValueError("Unexpected trade pagination response")
        cursor = pagination["next_cursor"]
        if cursor is not None and (
            not isinstance(cursor, str) or not cursor or cursor in seen or not data
        ):
            raise ValueError("Invalid or repeated trade cursor")
        if pagination.get("has_more", bool(cursor)) != bool(cursor):
            raise ValueError("Inconsistent trade pagination response")
        for trade in data:
            epoch = trade["timestamp"]
            if not isinstance(epoch, int) or (
                previous is not None and epoch > previous
            ):
                raise ValueError("Expected descending epoch-second trade timestamps")
            previous = epoch
        yield data
        if not cursor or pd.Timestamp(previous, unit="s", tz="UTC") < start:
            return
        seen.add(cursor)
        params["cursor"] = cursor


def fetch_trade_window(session, market, start, end, *, limit=1000, max_pages=None):
    """Read [start, end) by walking the condition feed backwards to start."""
    condition = market["condition_id"]
    token_outcomes = {token: outcome for outcome, token in market["token_map"].items()}
    rows, seen_ids = [], set()

    def request(path, params):
        return get_json(path, params, session=session)

    pages = trade_pages(condition, start, request, limit=limit, max_pages=max_pages)
    for page_count, data in enumerate(pages, start=1):
        for trade in data:
            stamp = pd.Timestamp(trade["timestamp"], unit="s", tz="UTC")
            if not start <= stamp < end:
                continue
            token = trade["token_id"]
            outcome = (trade.get("outcome") or "").strip().lower()
            if (
                trade["condition_id"].lower() != condition
                or token not in token_outcomes
                or (outcome and outcome != token_outcomes[token])
            ):
                raise ValueError(
                    f"Unexpected condition, token, or outcome for {condition}"
                )

            # The documented schema lacks a fill ID. A transaction can settle several
            # identical fills. Preserve multiplicity unless a real fill ID is present.
            fill_id = trade.get("trade_id")
            log_index = trade.get("log_index")
            identity = ("trade_id", str(fill_id)) if fill_id is not None else None
            if identity is None and log_index is not None:
                identity = ("log", trade["transaction_hash"], str(log_index))
            if identity is not None:
                if identity in seen_ids:
                    continue
                seen_ids.add(identity)

            rows.append(
                {
                    **trade,
                    "feed_order": -len(rows),
                    "raw_json": json.dumps(trade, sort_keys=True),
                }
            )
    return _normalize(rows), page_count


def _union(intervals):
    merged = []
    for left, right in sorted(intervals):
        if merged and left <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(right, merged[-1][1]))
        else:
            merged.append((left, right))
    return merged


def _missing(start, end, coverage):
    for left, right in coverage:
        if right <= start or left >= end:
            continue
        if start < left:
            yield start, left
        start = max(start, right)
    if start < end:
        yield start, end


def collect_trades(
    session, market, start, end, cache_dir, *, limit=1000, max_pages=None
):
    """Download only missing coverage; atomically commit executions and coverage together."""
    start, end = pd.to_datetime([start, end], utc=True)
    if start >= end:
        raise ValueError("Trade window must have a positive duration")
    now = pd.Timestamp.now(tz="UTC")
    # Keep a buffer at the retention edge and leave a recent ingestion buffer.
    available_start = max(start, (now - pd.DateOffset(years=3)).ceil("D"))
    available_end = min(end, now.floor("h") - pd.Timedelta("1h"))
    condition = market["condition_id"]
    if not re.fullmatch(r"0x[0-9a-f]{64}", condition):
        raise ValueError("Invalid Polymarket condition ID")
    partition = Path(cache_dir) / f"condition={condition}"
    partition.mkdir(parents=True, exist_ok=True)
    path = partition / "trades.parquet"

    import fcntl

    with (partition / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        trades, coverage = _normalize([]), []
        if path.exists():
            table = pq.ParquetFile(path).read()
            trades = table.to_pandas()
            coverage = [
                (pd.Timestamp(a), pd.Timestamp(b))
                for a, b in json.loads(table.schema.metadata[COVERAGE_KEY])
            ]

        gaps = (
            list(_missing(available_start, available_end, coverage))
            if available_start < available_end
            else []
        )
        pages = 0
        if gaps:
            fetched, pages = fetch_trade_window(
                session,
                market,
                gaps[0][0],
                gaps[-1][1],
                limit=limit,
                max_pages=max_pages,
            )
            # Replace complete intervals, never append a replay of the same fills.
            left, right = gaps[0][0], gaps[-1][1]
            kept = trades.loc[
                ~trades["timestamp"].between(left, right, inclusive="left")
            ]
            trades = (
                pd.concat(
                    [frame for frame in (kept, fetched) if not frame.empty],
                    ignore_index=True,
                )
                if len(kept) or len(fetched)
                else _normalize([])
            )
            coverage = _union([*coverage, (left, right)])
            table = pa.Table.from_pandas(trades, preserve_index=False)
            metadata = dict(table.schema.metadata or {})
            metadata[COVERAGE_KEY] = json.dumps(
                [(a.isoformat(), b.isoformat()) for a, b in coverage]
            ).encode()
            with NamedTemporaryFile(
                dir=partition, suffix=".parquet", delete=False
            ) as handle:
                temporary = Path(handle.name)
            try:
                pq.write_table(table.replace_schema_metadata(metadata), temporary)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)

    token = market["token_map"]["yes"]
    # Allow a cached pre-window trade to seed the first bar across continuous coverage.
    selected = trades.loc[trades["token_id"].eq(token) & trades["timestamp"].lt(end)]
    return selected, coverage, pages


def prepare_fills(trades, frequency, latency=pd.Timedelta(0)):
    """Assign each fill to the first bar ending after its availability."""
    available = trades["timestamp"] + latency
    return trades.assign(
        bucket=available.dt.floor(frequency) + frequency,
        dollars=trades["price"] * trades["size"],
        signed_size=trades["size"] * trades["side"].map({"BUY": 1, "SELL": -1}),
    )


def aggregate_fills(fills):
    """Aggregate chronologically ordered fills by their right-edge bucket."""
    grouped = fills.groupby("bucket", sort=True)
    agg = grouped.agg(
        open=("price", "first"),
        high=("price", "max"),
        low=("price", "min"),
        close=("price", "last"),
        volume=("size", "sum"),
        dollar_volume=("dollars", "sum"),
        trade_count=("size", "size"),
    )
    agg["vwap"] = agg["dollar_volume"] / agg["volume"]
    signed = grouped["signed_size"]
    agg["signed_volume"] = signed.sum().where(signed.count().eq(agg["trade_count"]))
    return agg


def build_market_bars(
    trades, coverage, start, end, frequency, *, market_slug, latency="0s"
):
    """Build epoch-aligned [t-frequency, t) bars labeled by availability at t."""
    frequency = pd.Timedelta(frequency)
    latency = pd.Timedelta(latency)
    if frequency <= pd.Timedelta(0) or latency < pd.Timedelta(0):
        raise ValueError("Use a positive fixed bar duration and nonnegative latency")
    start, end = pd.to_datetime([start, end], utc=True)
    first, last = start.floor(frequency) + frequency, end.floor(frequency)
    index = pd.date_range(first, last, freq=frequency, name="timestamp")
    bars = pd.DataFrame(index=index)
    bars["coverage_confirmed"] = False
    bars["coverage_segment"] = pd.Series(pd.NA, index=index, dtype="Int64")
    ordered = trades.sort_values(["timestamp", "feed_order"]).copy()
    ordered = prepare_fills(ordered, frequency, latency)
    value_columns = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "dollar_volume",
        "trade_count",
        "vwap",
        "realized_volatility",
        "signed_volume_imbalance",
    ]
    result = pd.DataFrame(np.nan, index=index, columns=value_columns)

    for segment, (left, right) in enumerate(_union(coverage)):
        covered = index[
            (index - frequency >= max(start, left + latency))
            & (index <= right + latency)
        ]
        if covered.empty:
            continue
        bars.loc[covered, ["coverage_confirmed", "coverage_segment"]] = (True, segment)
        fills = ordered.loc[ordered["timestamp"].between(left, right, inclusive="left")]
        agg = aggregate_fills(fills)
        # Price changes in probability points are defined even at 0 and 1.
        changes = fills["price"].diff().pow(2).groupby(fills["bucket"]).sum()
        agg["realized_volatility"] = np.sqrt(changes)
        agg["signed_volume_imbalance"] = agg.pop("signed_volume") / agg["volume"]
        aligned = agg.reindex(covered)
        history = agg.loc[agg.index < covered[0], "close"]
        carried = aligned["close"].ffill()
        if not history.empty:
            carried = carried.fillna(history.iloc[-1])
        inactive = aligned["trade_count"].isna()
        for column in ("open", "high", "low", "close"):
            aligned[column] = aligned[column].where(~inactive, carried)
        zero_columns = ["trade_count", "volume", "dollar_volume", "realized_volatility"]
        aligned[zero_columns] = aligned[zero_columns].fillna(0)
        aligned.loc[inactive, "signed_volume_imbalance"] = 0
        result.loc[covered, value_columns] = aligned

    bars = bars.join(result)
    bars["trade_count"] = bars["trade_count"].astype("Int64")
    bars["price"] = bars["close"]
    bars["market_slug"] = market_slug
    return bars.reset_index()


def compare_hourly_prices(bars, historical):
    """Pair previous left-bucket sampled prices with right-labeled execution closes."""
    previous = historical[["market_slug", "timestamp", "price"]].copy()
    previous["timestamp"] = pd.to_datetime(previous["timestamp"], utc=True)
    previous = previous.sort_values("timestamp")
    previous["timestamp"] = previous["timestamp"].dt.floor("h")
    previous = previous.groupby(["market_slug", "timestamp"], as_index=False).last()
    previous["timestamp"] += pd.Timedelta("1h")
    paired = (
        bars[["market_slug", "timestamp", "price"]]
        .dropna()
        .merge(
            previous.dropna(),
            on=["market_slug", "timestamp"],
            suffixes=("_trade", "_sampled"),
            validate="one_to_one",
        )
    )
    paired["difference"] = paired["price_trade"] - paired["price_sampled"]
    paired["absolute_difference"] = paired["difference"].abs()
    return paired.groupby("market_slug").agg(
        n=("difference", "size"),
        bias=("difference", "mean"),
        mae=("absolute_difference", "mean"),
    )
