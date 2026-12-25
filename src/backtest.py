"""Chronological backtest harness (Step 8).

Rules enforced by construction:
- Signals computed on COMPLETED bars only; fills execute at the NEXT
  bar's open (no look-ahead).
- One-way aggregate cost (bps) added to buys, subtracted from sells.
- Optional stop-loss / take-profit checked on completed closes.
- 70/30 chronological split: the test segment runs with fresh cash and
  may use train bars only for indicator warm-up. Nothing is optimized
  on test data; this harness MEASURES, it does not TUNE.
"""

from dataclasses import dataclass, field


@dataclass
class Trade:
    entry_ts: str
    exit_ts: str
    qty: float
    entry_price: float
    exit_price: float
    pnl: float
    ret: float
    reason: str


@dataclass
class SegmentResult:
    net_return: float
    max_drawdown: float
    trade_count: int
    avg_win: float
    avg_loss: float
    trades: list = field(default_factory=list)
    equity_curve: list = field(default_factory=list)


@dataclass
class BacktestReport:
    train: SegmentResult
    test: SegmentResult
    benchmark_train: float
    benchmark_test: float
    n_train: int
    n_test: int


def _metrics(trades, equity_curve, start_cash):
    net_return = ((equity_curve[-1] - start_cash) / start_cash
                  if equity_curve else 0.0)
    peak, mdd = float("-inf"), 0.0
    for eq in equity_curve:
        peak = max(peak, eq)
        if peak > 0:
            mdd = max(mdd, (peak - eq) / peak)
    wins = [t.ret for t in trades if t.pnl > 0]
    losses = [t.ret for t in trades if t.pnl < 0]
    return SegmentResult(
        net_return=net_return, max_drawdown=mdd, trade_count=len(trades),
        avg_win=sum(wins) / len(wins) if wins else 0.0,
        avg_loss=sum(losses) / len(losses) if losses else 0.0,
        trades=trades, equity_curve=equity_curve)


def run_segment(candles, signal_fn, cost_bps=10.0, stop_pct=None,
                target_pct=None, start_cash=10_000.0, start_index=0):
    """Replay candles[start_index:]. signal_fn(candles_upto, position_open)
    returns 'ENTER' | 'EXIT' | 'HOLD'. Integer shares, next-open fills."""
    drift = cost_bps / 10_000.0
    cash = start_cash
    qty = 0.0
    entry_price = 0.0
    entry_ts = ""
    trades = []
    equity_curve = []
    pending = None

    def close_position(ts, px, reason):
        nonlocal cash, qty
        exit_px = px * (1 - drift)
        proceeds = qty * exit_px
        cash += proceeds
        pnl = (exit_px - entry_price) * qty
        trades.append(Trade(entry_ts, ts, qty, entry_price, exit_px,
                            pnl, pnl / (entry_price * qty), reason))
        qty = 0.0

    for i, c in enumerate(candles):
        if i < start_index:
            continue                        # warm-up only: no trading
        if pending is not None:             # 1) execute at THIS bar's open
            side, reason = pending
            pending = None
            if side == "BUY" and qty == 0:
                px = c.open * (1 + drift)
                q = int(cash // px)
                if q > 0:
                    qty = float(q)
                    entry_price = px
                    entry_ts = c.timestamp
                    cash -= q * px
            elif side == "SELL" and qty > 0:
                close_position(c.timestamp, c.open, reason)
                continue
        equity_curve.append(cash + qty * c.close)      # 2) mark-to-market
        if qty > 0:                                     # 3) protective exits
            if stop_pct is not None and c.close < entry_price * (1 - stop_pct):
                pending = ("SELL", "stop-loss")
                continue
            if target_pct is not None and c.close > entry_price * (1 + target_pct):
                pending = ("SELL", "take-profit")
                continue
        action = signal_fn(candles[: i + 1], qty > 0)  # 4) signal on completed bar
        if action == "ENTER" and qty == 0:
            pending = ("BUY", "signal")
        elif action == "EXIT" and qty > 0:
            pending = ("SELL", "signal")

    if qty > 0 and candles:                # liquidate open pos for final stats
        close_position(candles[-1].timestamp, candles[-1].close, "segment-end")
        equity_curve.append(cash)
    return _metrics(trades, equity_curve, start_cash)


def benchmark_return(candles, cost_bps=10.0):
    """Whole-position buy-and-hold over the same window, with costs."""
    if len(candles) < 2:
        return 0.0
    drift = cost_bps / 10_000.0
    return (candles[-1].close * (1 - drift)) / (candles[0].open * (1 + drift)) - 1


def signal_fn_from_strategy(strategy):
    """Adapt a TrendFollowing strategy to the harness signal contract."""
    def fn(candles, position_open):
        try:
            return strategy.evaluate(candles, position_open).action
        except Exception:
            return "HOLD"
    return fn


def run_backtest(candles, signal_fn, split=0.7, cost_bps=10.0,
                 stop_pct=None, target_pct=None, start_cash=10_000.0):
    n = len(candles)
    n_train = max(int(n * split), 1)
    train = run_segment(candles[:n_train], signal_fn, cost_bps,
                        stop_pct, target_pct, start_cash)
    test = run_segment(candles, signal_fn, cost_bps, stop_pct, target_pct,
                       start_cash, start_index=n_train)
    return BacktestReport(
        train=train, test=test,
        benchmark_train=benchmark_return(candles[:n_train], cost_bps),
        benchmark_test=benchmark_return(candles[n_train:], cost_bps),
        n_train=n_train, n_test=n - n_train)