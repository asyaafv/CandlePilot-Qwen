"""Market data module (Step 4).

Completed candles behind one interface, with validation, gap
detection, and staleness rejection. The engine never trades on
stale or unvalidated data.
"""

import csv
from datetime import datetime
from pathlib import Path

from .strategy import Candle, validate_candles

DAILY_MINUTES = 1440


class MarketDataError(Exception):
    """Invalid, empty, or stale market data."""


def parse_ts(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def find_gaps(candles, interval_minutes: float = DAILY_MINUTES,
              tolerance: float = 1.5) -> list[int]:
    """Indices where the gap to the previous bar exceeds interval*tolerance."""
    gaps = []
    for i in range(1, len(candles)):
        delta_min = (parse_ts(candles[i].timestamp)
                     - parse_ts(candles[i - 1].timestamp)).total_seconds() / 60
        if delta_min > interval_minutes * tolerance:
            gaps.append(i)
    return gaps


def is_stale(last_timestamp: str, now: datetime,
             interval_minutes: float = DAILY_MINUTES,
             max_stale_bars: int = 3) -> bool:
    age_min = (now - parse_ts(last_timestamp)).total_seconds() / 60
    return age_min > interval_minutes * max_stale_bars


class CsvCandleSource:
    """Reads completed candles from CSV: time,open,high,low,close,volume."""

    def __init__(self, path):
        self.path = Path(path)

    def load(self) -> list[Candle]:
        if not self.path.exists():
            raise MarketDataError(f"file not found: {self.path}")
        candles = []
        try:
            with self.path.open(newline="") as f:
                reader = csv.DictReader(f)
                required = {"time", "open", "high", "low", "close", "volume"}
                if not reader.fieldnames or \
                        not required.issubset(reader.fieldnames):
                    raise MarketDataError(
                        f"CSV needs columns {sorted(required)}")
                for row in reader:
                    candles.append(Candle(
                        timestamp=row["time"].strip(),
                        open=float(row["open"]),
                        high=float(row["high"]),
                        low=float(row["low"]),
                        close=float(row["close"]),
                        volume=float(row["volume"]),
                    ))
        except MarketDataError:
            raise
        except (ValueError, KeyError) as exc:
            raise MarketDataError(f"malformed CSV: {exc}") from exc
        try:
            validate_candles(candles)
        except ValueError as exc:
            raise MarketDataError(str(exc)) from exc
        return candles


class MarketDataFeed:
    """Validated, freshness-checked access to a candle source."""

    def __init__(self, source, interval_minutes: float = DAILY_MINUTES,
                 max_stale_bars: int = 3):
        self.source = source
        self.interval_minutes = interval_minutes
        self.max_stale_bars = max_stale_bars

    def get_candles(self, count: int | None = None,
                    now: datetime | None = None) -> list[Candle]:
        candles = self.source.load()
        if not candles:
            raise MarketDataError("source returned no candles")
        if now is not None and is_stale(candles[-1].timestamp, now,
                                        self.interval_minutes,
                                        self.max_stale_bars):
            raise MarketDataError(
                f"stale data: last bar is {candles[-1].timestamp}")
        return candles[-count:] if count else candles

    def check_fresh(self, now: datetime) -> bool:
        candles = self.source.load()
        return bool(candles) and not is_stale(
            candles[-1].timestamp, now,
            self.interval_minutes, self.max_stale_bars)


class WebullSource:
    """Placeholder for the official Webull sandbox adapter (later step).

    Will require sandbox App Key/Secret in .env — created locally by the
    user, never pasted into chat, prompts, logs, or source control.
    """

    def __init__(self, symbol: str):
        self.symbol = symbol

    def load(self):
        raise NotImplementedError(
            "Webull sandbox adapter is not wired yet; the paper "
            "simulator uses CsvCandleSource until Step 9.")