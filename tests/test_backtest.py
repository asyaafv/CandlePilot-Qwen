import pytest

from src.backtest import (benchmark_return, run_backtest, run_segment,
                          signal_fn_from_strategy)
from src.strategy import Candle, TrendFollowing


def bar(ts, close):
    return Candle(ts + "T00:00:00Z", close, close + 1, close - 1, close, 1000.0)


def synthetic():
    """30 flat bars, 20 rising (+2/bar), 20 falling (-2/bar)."""
    out = [bar(f"2024-01-{i + 1:02d}", 100.0) for i in range(30)]
    out += [bar(f"2024-02-{j:02d}", 100.0 + 2 * j) for j in range(1, 21)]
    out += [bar(f"2024-03-{k:02d}", 140.0 - 2 * k) for k in range(1, 21)]
    return out


def fn():
    return signal_fn_from_strategy(TrendFollowing("TEST", fast=3, slow=5))


def test_rise_produces_profitable_trade():
    cs = synthetic()[:50]                       # flat + rise, no fall
    res = run_segment(cs, fn(), cost_bps=0.0)
    assert res.trade_count == 1                 # entered, never signal-exited
    assert res.trades[0].pnl > 0
    assert res.net_return > 0
    assert res.trades[0].reason == "segment-end"


def test_entry_fills_at_next_bar_open_not_signal_close():
    cs = synthetic()[:32]                       # cross-up Feb 1, exec bar Feb 2
    res = run_segment(cs, fn(), cost_bps=0.0)
    assert res.trade_count == 1
    t = res.trades[0]
    assert t.entry_price == pytest.approx(104.0)   # Feb 2 OPEN, not Feb 1 close (102)
    assert "2024-02-02" in t.entry_ts


def test_costs_reduce_net_return():
    cs = synthetic()
    r_free = run_segment(cs, fn(), cost_bps=0.0)
    r_cost = run_segment(cs, fn(), cost_bps=100.0)
    assert r_cost.net_return < r_free.net_return


def test_stop_loss_exits_early():
    cs = synthetic()[:32]                       # entry at Feb 2 open (104)
    cs = cs + [bar(f"2024-02-{d:02d}", 104.0 - 10 * d) for d in range(3, 8)]
    res = run_segment(cs, fn(), cost_bps=0.0, stop_pct=0.05)
    reasons = [t.reason for t in res.trades]
    assert "stop-loss" in reasons


def test_take_profit_exits():
    cs = synthetic()[:36]                       # entry 104; target +5% hit Feb 5
    res = run_segment(cs, fn(), cost_bps=0.0, target_pct=0.05)
    reasons = [t.reason for t in res.trades]
    assert "take-profit" in reasons


def test_max_drawdown_measured():
    cs = synthetic()
    res = run_segment(cs, fn(), cost_bps=0.0)
    assert res.max_drawdown > 0
    assert len(res.equity_curve) >= len(cs) - 1


def test_split_report_shapes_and_isolation():
    cs = synthetic()
    rep = run_backtest(cs, fn(), split=0.7)
    assert rep.n_train == int(len(cs) * 0.7)
    assert rep.n_train + rep.n_test == len(cs)
    assert len(rep.test.equity_curve) == rep.n_test
    # test window (Feb 20 - Mar 20) contains no fresh cross-up:
    # segments are independent, positions never cross the split
    assert rep.test.trade_count == 0
    assert isinstance(rep.benchmark_train, float)
    assert isinstance(rep.benchmark_test, float)


def test_benchmark_direction():
    up = synthetic()[:50]
    assert benchmark_return(up, cost_bps=0.0) > 0
    flat = [bar(f"2024-01-{i + 1:02d}", 100.0) for i in range(10)]
    assert benchmark_return(flat, cost_bps=0.0) == pytest.approx(0.0, abs=1e-9)


def test_no_trade_on_insufficient_data():
    cs = synthetic()[:10]                       # shorter than SMA warm-up
    res = run_segment(cs, fn(), cost_bps=0.0)
    assert res.trade_count == 0
    assert res.net_return == 0.0