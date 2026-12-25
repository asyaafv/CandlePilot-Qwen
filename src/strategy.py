"""Trend-following strategy (Step 2).

Pure functions over COMPLETED daily candles. No look-ahead:
evaluate() uses only the candles it is given; the engine calls it
with completed bars and executes at the next bar's open.

Rules (fixed, not optimized):
  ENTER: SMA(fast) crosses above SMA(slow) [prev fast <= slow, now fast > slow]
         and no open position and enough history.
  EXIT:  position open and SMA(fast) <= SMA(slow).
  HOLD:  otherwise.

The strategy never sizes orders in dollars; it proposes a target
weight fraction of equity. The RiskEngine enforces all limits.
"""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Candle:
    timestamp: str   # ISO-8601, e.g. "2024-01-02T00:00:00Z"
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass(frozen=True)
class Signal:
    action: str          # "ENTER" | "EXIT" | "HOLD"
    symbol: str
    reason: str
    target_weight: float = 0.0   # fraction of equity, 0 for EXIT/HOLD


def validate_candles(candles: list[Candle]) -> None:
    """Structural validation. Raises ValueError on any problem."""
    if not candles:
        raise ValueError("no candles")
    for i, c in enumerate(candles):
        for name in ("open", "high", "low", "close", "volume"):
            v = getattr(c, name)
            if not isinstance(v, (int, float)) or not isfinite(v) or v < 0:
                raise ValueError(f"candle {i}: bad {name}={v!r}")
        if c.high < c.low:
            raise ValueError(f"candle {i}: high < low")
        if i and candles[i - 1].timestamp >= c.timestamp:
            raise ValueError(f"candle {i}: timestamps not strictly increasing")


def _sma(closes: list[float], n: int, end: int | None = None) -> float:
    """Simple moving average of the n closes ending at index end (inclusive)."""
    end = len(closes) - 1 if end is None else end
    window = closes[end - n + 1: end + 1]
    return sum(window) / n


class TrendFollowing:
    def __init__(self, symbol: str, fast: int = 10, slow: int = 30,
                 target_weight: float = 0.05):
        if fast >= slow:
            raise ValueError("fast must be < slow")
        if not 0 < target_weight <= 1:
            raise ValueError("target_weight out of range")
        self.symbol = symbol
        self.fast = fast
        self.slow = slow
        self.target_weight = target_weight

    @property
    def min_bars(self) -> int:
        return self.slow + 1   # need prev-bar SMAs too

    def evaluate(self, candles: list[Candle], position_open: bool) -> Signal:
        validate_candles(candles)
        s = self.symbol

        if len(candles) < self.min_bars:
            return Signal("HOLD", s,
                          f"warm-up: {len(candles)}/{self.min_bars} bars")

        closes = [c.close for c in candles]
        fast_now = _sma(closes, self.fast)
        slow_now = _sma(closes, self.slow)
        fast_prev = _sma(closes, self.fast, end=len(closes) - 2)
        slow_prev = _sma(closes, self.slow, end=len(closes) - 2)

        cross_up = fast_prev <= slow_prev and fast_now > slow_now
        cross_down = fast_prev >= slow_prev and fast_now < slow_now

        if position_open:
            if cross_down or fast_now <= slow_now:
                return Signal("EXIT", s,
                              f"SMA{self.fast} {fast_now:.4f} <= SMA{self.slow} {slow_now:.4f}")
            return Signal("HOLD", s, "trend intact")

        if cross_up:
            return Signal("ENTER", s,
                          f"SMA{self.fast} crossed above SMA{self.slow}",
                          target_weight=self.target_weight)
        return Signal("HOLD", s, "no crossover")
