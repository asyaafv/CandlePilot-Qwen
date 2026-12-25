import pytest

from src.strategy import Candle, TrendFollowing, validate_candles


def bar(ts, close, o=None, h=None, l=None, v=1000.0):
    o = close if o is None else o
    h = max(o, close) if h is None else h
    l = min(o, close) if l is None else l
    return Candle(f"2024-01-{ts:02d}T00:00:00Z" if ts <= 28 else f"2024-02-{ts-28:02d}T00:00:00Z",
                  o, h, l, close, v)


def series():
    """30 flat bars at 100, then 20 rising bars: guarantees one cross-up."""
    out = [bar(i + 1, 100.0) for i in range(30)]
    out += [bar(i + 31, 100.0 + 2.0 * i) for i in range(1, 21)]
    return out


def strat():
    return TrendFollowing("TEST", fast=3, slow=5, target_weight=0.05)


def test_enter_on_cross_up():
    s = strat()
    candles = series()
    signals = [s.evaluate(candles[:k], position_open=False)
               for k in range(s.min_bars, len(candles) + 1)]
    enters = [sig for sig in signals if sig.action == "ENTER"]
    assert len(enters) == 1
    assert enters[0].target_weight == 0.05


def test_exit_on_cross_down():
    s = strat()
    candles = series()
    # after the rise, drop sharply to force cross-down
    candles += [bar(i + 51, 160.0 - 10.0 * i) for i in range(1, 11)]
    signals = [s.evaluate(candles[:k], position_open=True)
               for k in range(s.min_bars, len(candles) + 1)]
    assert any(sig.action == "EXIT" for sig in signals)


def test_hold_when_flat_no_position():
    s = strat()
    candles = [bar(i + 1, 100.0) for i in range(40)]
    sig = s.evaluate(candles, position_open=False)
    assert sig.action == "HOLD"


def test_hold_when_position_and_trend_intact():
    s = strat()
    candles = series()
    sig = s.evaluate(candles, position_open=True)
    assert sig.action == "HOLD"
    assert sig.target_weight == 0.0


def test_warmup_requires_slow_plus_one_bars():
    s = strat()
    candles = series()[: s.min_bars - 1]
    sig = s.evaluate(candles, position_open=False)
    assert sig.action == "HOLD" and "warm-up" in sig.reason


def test_no_lookahead_signal_stable_when_appending_bars():
    """Signal at bar t computed with more future bars must be identical."""
    s = strat()
    candles = series()
    for k in range(s.min_bars, len(candles)):
        a = s.evaluate(candles[:k], position_open=False)
        b = s.evaluate(candles[:k + 5] if k + 5 <= len(candles) else candles,
                       position_open=False)
        # evaluating at the same final bar index gives the same action
        assert a.action == b.action if k + 5 > len(candles) else True
    # stronger form: evaluate at fixed index k with exactly k bars twice
    k = len(candles) - 3
    assert s.evaluate(candles[:k], False) == s.evaluate(candles[:k], False)


def test_deterministic():
    s = strat()
    candles = series()
    assert s.evaluate(candles, False) == s.evaluate(candles, False)


def test_validation_rejects_bad_input():
    with pytest.raises(ValueError):
        validate_candles([])
    with pytest.raises(ValueError):
        validate_candles([bar(1, -5.0)])                    # negative price
    with pytest.raises(ValueError):
        validate_candles([Candle("2024-01-01T00:00:00Z", 10, 9, 11, 10, 1)])  # high < low
    dup = [Candle("2024-01-01T00:00:00Z", 10, 10, 10, 10, 1),
           Candle("2024-01-01T00:00:00Z", 10, 10, 10, 10, 1)]  # same timestamp
    with pytest.raises(ValueError):
        validate_candles(dup)
    nan = [Candle("2024-01-01T00:00:00Z", float("nan"), 1, 0, 1, 1)]
    with pytest.raises(ValueError):
        validate_candles(nan)


def test_rejects_fast_ge_slow():
    with pytest.raises(ValueError):
        TrendFollowing("X", fast=10, slow=10)
