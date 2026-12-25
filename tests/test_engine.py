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
    """30 flat bars then rising bars. With fast=3/slow=5 the cross-up
    fires on the FIRST rising bar (Feb 1, close=102)."""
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


class FakeAnalyst:
    def __init__(self, action="approve", fail=False):
        self.action = action
        self.fail = fail
        self.last_error = ""
        self.calls = 0

    def review_entry(self, symbol, candles, news_text=None, now=None,
                     max_age_minutes=None):
        self.calls += 1
        if self.fail:
            self.last_error = "simulated timeout"
            return None

        return SimpleNamespace(
            action=self.action, symbol=symbol,
            raw={"action": self.action, "observations": [],
                 "invalidation_conditions": []})


def make_env(tmp_path, equity=10_000, analyst=None, cost_bps=10.0, **engine_kw):
    journal = Journal(tmp_path / "journal.sqlite3")
    broker = PaperBroker(equity, state_path=str(tmp_path / "broker.json"),
                         cost_bps=cost_bps)
    risk = RiskEngine(RiskLimits(), equity)
    feed = FakeFeed()
    engine = TradingEngine("TEST", TrendFollowing("TEST", fast=3, slow=5),
                           risk, broker, feed, journal, analyst=analyst,
                           **engine_kw)
    return engine, broker, risk, journal, feed


T1 = datetime(2024, 2, 1, 12, 0, tzinfo=timezone.utc)   # cross-up bar


def kinds(journal):
    return [r[1] for r in journal.recent(100)]


def test_entry_executes_and_is_journalled(tmp_path):
    engine, broker, risk, journal, feed = make_env(tmp_path)
    cs = flat_rise(n_rise=1)
    engine.tick(T1, candles=cs)
    assert "TEST" in broker.positions
    assert broker.positions["TEST"].qty == 4      # 5% of 10k // 102
    assert "signal" in kinds(journal) and "fill" in kinds(journal)


def test_duplicate_submit_never_double_buys(tmp_path):
    engine, broker, risk, journal, feed = make_env(tmp_path)
    cs = flat_rise(n_rise=1)
    sig = SimpleNamespace(action="ENTER", target_weight=0.05, reason="t")
    engine._try_enter(T1, cs, sig, cs[-1].close, None)
    engine._try_enter(T1, cs, sig, cs[-1].close, None)   # same oid again
    assert broker.positions["TEST"].qty == 4             # not 8
    assert "dup_skipped" in kinds(journal)


def test_restart_does_not_duplicate_order(tmp_path):
    cs = flat_rise(n_rise=1)
    sig = SimpleNamespace(action="ENTER", target_weight=0.05, reason="t")
    engine, broker, _, journal, feed = make_env(tmp_path)
    engine._try_enter(T1, cs, sig, cs[-1].close, None)
    # brand-new engine over the SAME persisted broker + journal
    e2, b2, _, j2, f2 = make_env(tmp_path)
    e2._try_enter(T1, cs, sig, cs[-1].close, None)
    assert b2.positions["TEST"].qty == 4
    assert "dup_skipped" in kinds(j2)


def test_analyst_veto_blocks_entry(tmp_path):
    engine, broker, _, journal, feed = make_env(tmp_path, analyst=FakeAnalyst("veto"))
    engine.tick(T1, candles=flat_rise(n_rise=1))
    assert "TEST" not in broker.positions
    assert "llm_veto" in kinds(journal)


def test_analyst_failure_blocks_entry(tmp_path):
    engine, broker, _, journal, feed = make_env(tmp_path, analyst=FakeAnalyst(fail=True))
    engine.tick(T1, candles=flat_rise(n_rise=1))
    assert "TEST" not in broker.positions
    assert "llm_blocked" in kinds(journal)


def test_analyst_approve_allows_entry(tmp_path):
    analyst = FakeAnalyst("approve")
    engine, broker, _, journal, feed = make_env(tmp_path, analyst=analyst)
    engine.tick(T1, candles=flat_rise(n_rise=1))
    assert analyst.calls == 1
    assert "TEST" in broker.positions
    assert "llm_approve" in kinds(journal)


def test_halt_blocks_entry_but_not_exits(tmp_path):
    engine, broker, risk, journal, feed = make_env(tmp_path)
    risk.halted = True
    risk.halt_reason = "test halt"
    engine.tick(T1, candles=flat_rise(n_rise=1))
    assert "TEST" not in broker.positions
    assert any(r[1] == "rejected" and "halted" in r[3] for r in journal.recent(100))


def test_data_error_blocks_and_is_logged(tmp_path):
    engine, broker, _, journal, feed = make_env(tmp_path)
    feed.error = MarketDataError("stale data: last bar 2023-01-01")
    result = engine.tick(T1)                      # candles=None -> feed raises
    assert result is None
    assert not broker.positions
    assert "data_error" in kinds(journal)


def test_broker_fault_rejects_and_releases_reservation(tmp_path):
    engine, broker, risk, journal, feed = make_env(tmp_path)
    broker.fault = "reconcile mismatch"
    engine.tick(T1, candles=flat_rise(n_rise=1))
    assert "TEST" not in broker.positions
    assert "rejected" in kinds(journal)
    # reservation was released: exposure not stuck
    assert engine.risk.open_orders == {}


def test_exit_on_trend_break(tmp_path):
    engine, broker, risk, journal, feed = make_env(tmp_path)
    cs = flat_rise(n_rise=1)
    engine.tick(T1, candles=cs)
    assert "TEST" in broker.positions
    cs2 = cs + [bar("2024-02-02", 90.0), bar("2024-02-03", 80.0),
                bar("2024-02-04", 70.0)]
    T2 = datetime(2024, 2, 4, 12, 0, tzinfo=timezone.utc)
    engine.tick(T2, candles=cs2)
    assert "TEST" not in broker.positions
    assert broker.realized_pnl < 0                # exited at a loss (102 -> 70)
    assert any(r[1] == "fill" and "SELL" in r[3] for r in journal.recent(100))


def test_working_order_blocks_overlap(tmp_path):
    engine, broker, risk, journal, feed = make_env(tmp_path)
    broker.max_fill = 2                           # force partial fill
    engine.tick(T1, candles=flat_rise(n_rise=1))
    assert broker.positions["TEST"].qty == 2      # partial; order still working
    assert engine._has_working_order()
    # a NEW entry signal (different oid) must be blocked while working
    sig = SimpleNamespace(action="ENTER", target_weight=0.05, reason="t")
    cs2 = [bar("2024-02-02", 102.0)]
    engine._try_enter(datetime(2024, 2, 2, 12, tzinfo=timezone.utc),
                      cs2, sig, 102.0, None)
    assert broker.positions["TEST"].qty == 2      # unchanged, no overlap
    assert "skipped_working_order" in kinds(journal)


def test_journal_intent_persists_and_dedups(tmp_path):
    j = Journal(tmp_path / "j.sqlite3")
    j.record_intent("oid-1", "TEST", "BUY", 4, T1)
    j.record_intent("oid-1", "TEST", "BUY", 4, T1)   # OR IGNORE: no error
    assert j.known_order_ids() == {"oid-1"}
    j.set_intent_status("oid-1", "FILLED")
    assert j.intent_status("oid-1") == "FILLED"
    j.log("fill", "TEST", "BUY 4 @ 102.10", T1)
    assert j.recent(10)[0][1] == "fill"