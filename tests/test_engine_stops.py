from datetime import datetime, timezone
from types import SimpleNamespace

from src.broker.paper import PaperBroker
from src.engine import TradingEngine
from src.journal import Journal
from src.market_data import MarketDataError
from src.risk import RiskEngine, RiskLimits
from src.strategy import Candle, TrendFollowing


def bar(ts, close):
    return Candle(ts + "T00:00:00Z", close, close + 1, close - 1, close, 1000.0)


def flat_rise(n_flat=30, n_rise=1, start=100.0, step=2.0):
    out = [bar(f"2024-01-{i + 1:02d}", start) for i in range(n_flat)]
    out += [bar(f"2024-02-{j:02d}", start + step * j) for j in range(1, n_rise + 1)]
    return out


class FakeFeed:
    def __init__(self, candles=None, error=None):
        self.candles = candles or []
        self.error = error

    def get_candles(self, count=None, now=None):
        if self.error is not None:
            raise self.error
        return self.candles


def make_env(tmp_path, equity=10_000, **engine_kw):
    journal = Journal(tmp_path / "journal.sqlite3")
    broker = PaperBroker(equity, state_path=str(tmp_path / "broker.json"))
    risk = RiskEngine(RiskLimits(), equity)
    feed = FakeFeed()
    engine = TradingEngine("TEST", TrendFollowing("TEST", fast=3, slow=5),
                           risk, broker, feed, journal, **engine_kw)
    return engine, broker, risk, journal, feed


T1 = datetime(2024, 2, 1, 12, 0, tzinfo=timezone.utc)
T2 = datetime(2024, 2, 2, 12, 0, tzinfo=timezone.utc)


def kinds(journal, n=30):
    return [r[1] for r in journal.recent(n)]


def test_stop_loss_exit_takes_priority(tmp_path):
    engine, broker, risk, journal, feed = make_env(tmp_path, stop_pct=0.05)
    engine.tick(T1, candles=flat_rise(n_rise=1))
    assert "TEST" in broker.positions
    entry_px = broker.positions["TEST"].avg_cost          # ~102.10
    crash = flat_rise(n_rise=1) + [bar("2024-02-02", entry_px * 0.90)]
    engine.tick(T2, candles=crash)
    assert "TEST" not in broker.positions
    assert "stop_exit" in kinds(journal)                  # checked before signal


def test_target_exit(tmp_path):
    engine, broker, risk, journal, feed = make_env(tmp_path, target_pct=0.05)
    engine.tick(T1, candles=flat_rise(n_rise=1))
    entry_px = broker.positions["TEST"].avg_cost
    pop = flat_rise(n_rise=1) + [bar("2024-02-02", entry_px * 1.20)]
    engine.tick(T2, candles=pop)
    assert "TEST" not in broker.positions
    assert "target_exit" in kinds(journal)


def test_no_protective_exit_within_bounds(tmp_path):
    engine, broker, risk, journal, feed = make_env(
        tmp_path, stop_pct=0.05, target_pct=0.10)
    engine.tick(T1, candles=flat_rise(n_rise=1))
    dip = flat_rise(n_rise=1) + [bar("2024-02-02", 101.0)]  # within bounds
    engine.tick(T2, candles=dip)
    assert "TEST" in broker.positions
    assert not any(k in ("stop_exit", "target_exit") for k in kinds(journal))


def test_stop_exit_allowed_while_halted(tmp_path):
    engine, broker, risk, journal, feed = make_env(tmp_path, stop_pct=0.05)
    engine.tick(T1, candles=flat_rise(n_rise=1))
    entry_px = broker.positions["TEST"].avg_cost
    risk.halted = True
    risk.halt_reason = "test halt"
    crash = flat_rise(n_rise=1) + [bar("2024-02-02", entry_px * 0.90)]
    engine.tick(T2, candles=crash)
    assert "TEST" not in broker.positions     # risk-reducing exit still works
    assert "stop_exit" in kinds(journal)