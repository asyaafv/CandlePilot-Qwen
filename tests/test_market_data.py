from datetime import datetime, timedelta, timezone

import pytest

from src.market_data import (CsvCandleSource, MarketDataError,
                             MarketDataFeed, WebullSource, find_gaps,
                             is_stale)
from src.strategy import Candle


def write_csv(tmp_path, rows, header="time,open,high,low,close,volume"):
    p = tmp_path / "candles.csv"
    p.write_text(header + "\n" + "\n".join(rows) + "\n")
    return p


GOOD_ROWS = [
    "2024-01-01T00:00:00Z,100,101,99,100.5,1000",
    "2024-01-02T00:00:00Z,100.5,102,100,101,1200",
    "2024-01-03T00:00:00Z,101,103,100.5,102.5,900",
]


def test_csv_loads_valid_rows(tmp_path):
    src = CsvCandleSource(write_csv(tmp_path, GOOD_ROWS))
    candles = src.load()
    assert len(candles) == 3
    assert candles[0].close == 100.5
    assert candles[2].volume == 900.0


def test_csv_rejects_missing_columns(tmp_path):
    p = write_csv(tmp_path, GOOD_ROWS, header="time,open,close")
    with pytest.raises(MarketDataError):
        CsvCandleSource(p).load()


def test_csv_rejects_non_numeric(tmp_path):
    rows = list(GOOD_ROWS)
    rows[1] = "2024-01-02T00:00:00Z,abc,102,100,101,1200"
    with pytest.raises(MarketDataError):
        CsvCandleSource(write_csv(tmp_path, rows)).load()


def test_csv_rejects_high_below_low(tmp_path):
    rows = list(GOOD_ROWS)
    rows[0] = "2024-01-01T00:00:00Z,100,98,99,100.5,1000"
    with pytest.raises(MarketDataError):
        CsvCandleSource(write_csv(tmp_path, rows)).load()


def test_csv_rejects_unsorted_timestamps(tmp_path):
    rows = list(reversed(GOOD_ROWS))
    with pytest.raises(MarketDataError):
        CsvCandleSource(write_csv(tmp_path, rows)).load()


def test_missing_file_raises(tmp_path):
    with pytest.raises(MarketDataError):
        CsvCandleSource(tmp_path / "nope.csv").load()


def test_find_gaps_detects_missing_bars():
    cs = [
        Candle("2024-01-01T00:00:00Z", 1, 2, 0.5, 1.5, 1),
        Candle("2024-01-02T00:00:00Z", 1, 2, 0.5, 1.5, 1),
        Candle("2024-01-06T00:00:00Z", 1, 2, 0.5, 1.5, 1),  # 4-day gap
    ]
    assert find_gaps(cs) == [2]


def test_find_gaps_no_gaps():
    cs = [Candle(f"2024-01-0{i}T00:00:00Z", 1, 2, 0.5, 1.5, 1)
          for i in range(1, 5)]
    assert find_gaps(cs) == []


def test_is_stale_boundaries():
    now = datetime(2024, 1, 10, 12, 0, tzinfo=timezone.utc)
    fresh = (now - timedelta(hours=12)).isoformat()   # 0.5 daily bars
    assert not is_stale(fresh, now)
    old = (now - timedelta(days=5)).isoformat()       # > 3 daily bars
    assert is_stale(old, now)


def test_feed_rejects_stale_data(tmp_path):
    src = CsvCandleSource(write_csv(tmp_path, GOOD_ROWS))
    feed = MarketDataFeed(src)
    late = datetime(2024, 1, 20, tzinfo=timezone.utc)  # weeks after last bar
    with pytest.raises(MarketDataError, match="stale"):
        feed.get_candles(now=late)
    timely = datetime(2024, 1, 3, 12, tzinfo=timezone.utc)
    assert len(feed.get_candles(now=timely)) == 3


def test_feed_count_slice_and_empty(tmp_path):
    src = CsvCandleSource(write_csv(tmp_path, GOOD_ROWS))
    feed = MarketDataFeed(src)
    assert len(feed.get_candles(count=2)) == 2
    empty = tmp_path / "empty.csv"
    empty.write_text("time,open,high,low,close,volume\n")
    with pytest.raises(MarketDataError):
        MarketDataFeed(CsvCandleSource(empty)).get_candles()


def test_webull_stub_raises_until_wired():
    with pytest.raises(NotImplementedError):
        WebullSource("SPY").load()