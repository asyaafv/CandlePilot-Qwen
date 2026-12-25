from datetime import datetime, timezone

from src.broker.paper import PaperBroker
from src.journal import Journal
from src.market_data import MarketDataError
from src.orchestrator import Orchestrator
from src.risk import RiskEngine, RiskLimits
from src.strategy import Candle, TrendFollowing


def bar(ts, close):
    return Candle(ts + "T00:00:00Z", close, close + 1, close - 1, close, 1000.0)


def flat_rise(n_flat=30, n_rise=1):
    out = [bar(f"2024-01-{i + 1:02d}", 100.0) for i in range(n_flat)]
    out += [bar(f"2024-02-{j:02d}", 100.0 + 2.0 * j) for j in range(1, n_rise + 1)]
    return out


class FakeFeed:
    def __init__(self, error=None):
        self.error = error

    def get_candles(self, count=None, now=None):
        if self.error is not None:
            raise self.error
        return []


def make_orch(tmp_path, symbols=("AAA", "BBB")):
    journal = Journal(tmp_path / "j.sqlite3")
    broker = PaperBroker(10_000, state_path=str(tmp_path / "b.json"))
    risk = RiskEngine(RiskLimits(), 10_000)
    feeds = {s: FakeFeed() for s in symbols}
    orch = Orchestrator(
        symbols=list(symbols), risk=risk, broker=broker,
        feed_for=lambda s: feeds[s],
        strategy_for=lambda s: TrendFollowing(s, fast=3, slow=5),
        journal=journal)
    return orch, broker, risk, journal, feeds


T1 = datetime(2024, 2, 1, 12, 0, tzinfo=timezone.utc)


def test_orchestrator_ticks_all_symbols(tmp_path):
    orch, broker, risk, journal, feeds = make_orch(tmp_path)
    cs = flat_rise(n_rise=1)
    orch.tick(T1, candles_by_symbol={"AAA": cs, "BBB": cs})
    assert "AAA" in broker.positions
    assert "BBB" in broker.positions


def test_one_symbols_data_error_does_not_block_others(tmp_path):
    orch, broker, risk, journal, feeds = make_orch(tmp_path)
    feeds["BBB"].error = MarketDataError("stale data")
    cs = flat_rise(n_rise=1)
    orch.tick(T1, candles_by_symbol={"AAA": cs})   # BBB gets None -> feed raises
    assert "AAA" in broker.positions
    assert "BBB" not in broker.positions
    kinds = [r[1] for r in journal.recent(50)]
    assert "data_error" in kinds                   # failure journaled, loop alive


def test_shared_risk_limits_apply_across_symbols(tmp_path):
    orch, broker, risk, journal, feeds = make_orch(tmp_path, symbols=("A", "B", "C", "D", "E"))
    cs = flat_rise(n_rise=1)
    prices = {s: cs for s in ("A", "B", "C", "D", "E")}
    orch.tick(T1, candles_by_symbol=prices)
    # each entry reserves 5%-ish; total exposure must stay under 50% cap
    exposure = sum(p.qty * p.avg_cost for p in broker.positions.values())
    assert exposure <= 10_000 * 0.50 + 1e-6