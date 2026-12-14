import json
from datetime import datetime, timedelta, timezone
import pandas as pd
import requests

GAMMA = "https://gamma-api.polymarket.com"
DATA_API = "https://data-api.polymarket.com"

HEADERS = {"User-Agent": "research-script/0.1 (you@example.com)"}


def _maybe_json_load(value):
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def fetch_event_by_slug(slug: str, headers: dict | None = None) -> dict:
    headers = headers or HEADERS
    resp = requests.get(
        f"{GAMMA}/events",
        params={"slug": slug},
        headers=headers,
        timeout=20,
    )
    resp.raise_for_status()
    data = resp.json()

    if isinstance(data, list):
        if not data:
            raise ValueError(f"No event found for slug '{slug}'")
        return data[0]

    if not data:
        raise ValueError(f"No event found for slug '{slug}'")

    return data


def _market_tokens(event):
    for market in event.get("markets", []):
        outcomes = _maybe_json_load(market.get("outcomes"))
        clob_ids = _maybe_json_load(market.get("clobTokenIds"))

        if not isinstance(outcomes, list) or not isinstance(clob_ids, list):
            continue
        if not outcomes or len(outcomes) != len(clob_ids):
            continue

        yield market, outcomes, clob_ids


def extract_market_tokens(event: dict) -> list[dict]:
    rows = [
        {
            "market_question": market.get("question"),
            "market_slug": market.get("slug"),
            "token_map": dict(zip(outcomes, ids)),
        }
        for market, outcomes, ids in _market_tokens(event)
    ]
    if not rows:
        raise ValueError("No markets with token IDs found in event.")

    return rows


def find_yes_market(event: dict, question_contains: str | None = None):
    """Return the first binary market and its normalized outcome tokens."""
    needle = (question_contains or "").casefold()
    for market, outcomes, ids in _market_tokens(event):
        if (
            len(outcomes) != 2
            or needle not in (market.get("question") or "").casefold()
        ):
            continue
        tokens = {
            str(outcome).strip().lower(): token for outcome, token in zip(outcomes, ids)
        }
        if tokens.keys() == {"yes", "no"}:
            return market, tokens

    raise ValueError(f"No binary Yes/No market found in event: {event.get('slug')}")


def get_yes_token_from_event(
    event: dict,
    market_question_contains: str | None = None,
) -> tuple[str, str]:
    market, tokens = find_yes_market(event, market_question_contains)
    return tokens["yes"], market.get("question")


def resolve_yes_tokens(slug: str, market_question_contains: str | None = None) -> list[dict]:
    """Resolve every binary Yes/No market in an event and return its Yes token."""
    event = fetch_event_by_slug(slug)
    needle = (market_question_contains or "").casefold()
    rows = []
    for market, outcomes, ids in _market_tokens(event):
        if len(outcomes) != 2:
            continue
        question = str(market.get("question") or "")
        if needle and needle not in question.casefold():
            continue
        tokens = {
            str(outcome).strip().lower(): str(token)
            for outcome, token in zip(outcomes, ids)
        }
        if set(tokens) != {"yes", "no"} or tokens["yes"] == tokens["no"]:
            continue
        rows.append(
            {
                "market_slug": str(market.get("slug") or slug),
                "market_question": question,
                "condition_id": str(market.get("conditionId") or "").lower(),
                "yes_token_id": tokens["yes"],
                "no_token_id": tokens["no"],
            }
        )
    if not rows:
        raise ValueError(
            f"No binary Yes/No markets found for slug '{slug}'"
            + (f" matching '{market_question_contains}'" if market_question_contains else "")
            + "."
        )
    return rows


def fetch_price_history_window(
    token_id: str,
    start_ts: int,
    end_ts: int,
    fidelity: int = 60,
    headers: dict | None = None,
) -> pd.DataFrame:
    headers = headers or HEADERS
    if not 1 <= fidelity <= 1440:
        raise ValueError("fidelity must be between 1 and 1440 minutes.")
    if end_ts < start_ts:
        raise ValueError("end_ts must be greater than or equal to start_ts.")

    points = []
    max_window = 15 * 86400
    for start in range(start_ts, end_ts, max_window):
        params = {
            "token_id": token_id,
            "start": start,
            "end": min(start + max_window, end_ts),
            "bucket_seconds": fidelity * 60,
        }
        seen_cursors = set()
        while True:
            response = requests.get(
                f"{DATA_API}/v2/prices-history",
                params=params,
                headers=headers,
                timeout=20,
            )
            response.raise_for_status()
            page = response.json()
            points.extend(page["data"])
            cursor = page["pagination"].get("next_cursor")
            if not cursor:
                break
            if cursor in seen_cursors:
                raise ValueError("Polymarket repeated a price-history cursor.")
            seen_cursors.add(cursor)
            params["cursor"] = cursor

    df = pd.DataFrame(points, columns=["timestamp", "price"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s", utc=True)
    df["price"] = pd.to_numeric(df["price"]).astype(float)
    return (
        df.drop_duplicates("timestamp", keep="last")
        .sort_values("timestamp")
        .reset_index(drop=True)
    )


def fetch_price_history_paginated(
    token_id: str,
    days: int = 30,
    chunk_days: int = 7,
    fidelity: int = 60,
    headers: dict | None = None,
) -> pd.DataFrame:
    headers = headers or HEADERS

    if chunk_days <= 0:
        raise ValueError("chunk_days must be positive.")

    end_dt = datetime.now(timezone.utc)
    start_dt = end_dt - timedelta(days=days)

    all_chunks = []
    chunk_end = end_dt

    while chunk_end > start_dt:
        chunk_start = max(start_dt, chunk_end - timedelta(days=chunk_days))

        df_chunk = fetch_price_history_window(
            token_id=token_id,
            start_ts=int(chunk_start.timestamp()),
            end_ts=int(chunk_end.timestamp()),
            fidelity=fidelity,
            headers=headers,
        )

        if not df_chunk.empty:
            all_chunks.append(df_chunk)

        # move window backward
        chunk_end = chunk_start

    if not all_chunks:
        return pd.DataFrame(columns=["timestamp", "price"])

    out = (
        pd.concat(all_chunks, ignore_index=True)
        .drop_duplicates(subset="timestamp")
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    return out


def get_price_series_from_slug(
    slug: str,
    days: int = 30,
    chunk_days: int = 7,
    fidelity: int = 60,
    market_question_contains: str | None = None,
    headers: dict | None = None,
) -> tuple[pd.DataFrame, dict]:
    headers = headers or HEADERS

    event = fetch_event_by_slug(slug, headers=headers)
    token_id, market_question = get_yes_token_from_event(
        event,
        market_question_contains=market_question_contains,
    )

    df = fetch_price_history_paginated(
        token_id=token_id,
        days=days,
        chunk_days=chunk_days,
        fidelity=fidelity,
        headers=headers,
    )

    meta = {
        "event_title": event.get("title"),
        "event_slug": event.get("slug"),
        "market_question": market_question,
        "yes_token_id": token_id,
    }

    return df, meta


def get_event_slugs_paginated(keyword=None, pages=10, limit=100):
    url = f"{GAMMA}/events"
    results = []

    for page in range(pages):
        params = {
            "limit": limit,
            "offset": page * limit,
            "active": "true",
            "closed": "false",
            "order": "volume24hr",
            "ascending": "false",
        }

        resp = requests.get(url, params=params, timeout=20)
        resp.raise_for_status()
        data = resp.json()

        for event in data:
            title = event.get("title", "")
            slug = event.get("slug", "")

            if keyword is None or keyword.lower() in title.lower():
                results.append(
                    {
                        "slug": slug,
                        "title": title,
                        "volume24hr": event.get("volume24hr"),
                        "volume": event.get("volume"),
                        "liquidity": event.get("liquidity"),
                        "active": event.get("active"),
                        "closed": event.get("closed"),
                    }
                )

    return results
