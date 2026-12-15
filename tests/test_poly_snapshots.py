import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from utils import poly_snapshots


class TradeBarsFromSlugTests(unittest.TestCase):
    def test_builds_hourly_bars_and_reuses_cached_trades(self):
        start = pd.Timestamp("2026-01-01T00:00:00Z")
        end = start + pd.Timedelta(hours=1)
        now = start + pd.Timedelta(days=1)
        token_id = "1234567890123456789012345678901234567890"
        condition_id = "0x" + "a" * 64
        token = {"token_id": token_id, "condition_id": condition_id}
        event = {
            "slug": "fixture-event",
            "title": "Fixture event",
            "markets": [
                {
                    "question": "Fixture question",
                    "slug": "fixture-market",
                    "conditionId": condition_id,
                    "outcomes": ["Yes", "No"],
                    "clobTokenIds": [token_id, "55"],
                }
            ],
        }
        trade = {
            "timestamp": int((start + pd.Timedelta(minutes=10)).timestamp()),
            "token_id": token_id,
            "condition_id": condition_id,
            "price": 0.55,
            "size": 4.0,
            "side": "BUY",
            "transaction_hash": "0x" + "b" * 64,
            "outcome": "Yes",
            "outcome_index": 0,
            "slug": "fixture-market",
        }
        requests = []

        def request(path, params):
            requests.append(path)
            if path == "/v2/tokens":
                return {"data": [token]}
            if path == "/v2/trades":
                return {
                    "data": [trade],
                    "pagination": {"next_cursor": None, "has_more": False},
                }
            raise AssertionError(f"Unexpected API path: {path}")

        with TemporaryDirectory() as cache_root:
            with patch.object(
                poly_snapshots, "fetch_event_by_slug", return_value=event
            ):
                bars, meta = poly_snapshots.get_trade_bars_from_slug(
                    "fixture-event",
                    start,
                    end,
                    cache_root,
                    request=request,
                    now=now,
                )
                self.assertEqual(len(bars), 1)
                self.assertEqual(bars.iloc[0]["timestamp"], end)
                self.assertEqual(bars.iloc[0]["price"], 0.55)
                self.assertEqual(bars.iloc[0]["trade_count"], 1)
                self.assertEqual(meta["yes_token_id"], token_id)
                self.assertEqual(meta["pages_downloaded"], 1)

                cached_bars, cached_meta = poly_snapshots.get_trade_bars_from_slug(
                    "fixture-event",
                    start,
                    end,
                    cache_root,
                    request=request,
                    now=now,
                )

        self.assertEqual(requests.count("/v2/trades"), 1)
        self.assertEqual(cached_meta["pages_downloaded"], 0)
        pd.testing.assert_frame_equal(bars, cached_bars)


if __name__ == "__main__":
    unittest.main()
