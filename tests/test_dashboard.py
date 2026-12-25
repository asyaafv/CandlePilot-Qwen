from datetime import datetime, timezone

from src.broker.base import OrderState, Position
from src.broker.paper import PaperBroker
from src.dashboard import (emergency_stop, fmt_money, render_status, resume)
from src.journal import Journal
from src.risk import RiskEngine, RiskLimits

T = datetime(2024, 2, 1, 12, 0, tzinfo=timezone.utc)


def make_env(tmp_path, equity=10_000):
    journal = Journal(tmp_path / "journal.sqlite3")
    broker = PaperBroker(equity, state_path=str(tmp_path / "broker.json"))
    risk = RiskEngine(RiskLimits(), equity)
    return broker, risk, journal


def test_fmt_money():
    assert fmt_money(1234.5) == "$1,234.50"
    assert fmt_money(-50.0) == "$-50.00"


def test_render_status_shows_account_positions_risk(tmp_path):
    broker, risk, journal = make_env(tmp_path)
    broker.submit("o1", "TEST", "BUY", 4, 100.0, ts=str(T))
    text = render_status(broker, risk, journal, prices={"TEST": 105.0})
    assert "TEST" in text and "ACCOUNT" in text and "RISK" in text
    assert "$9,599.60" in text        # cash after 4 shares @ 100 + 10 bps
    assert "$10,019.60" in text       # equity marked at 105
    assert "Halted:" in text and "no" in text


def test_render_status_shows_halt(tmp_path):
    broker, risk, journal = make_env(tmp_path)
    risk.halted = True
    risk.halt_reason = "daily loss 3.00%"
    text = render_status(broker, risk, journal)
    assert "YES" in text and "daily loss" in text


def test_estop_halts_and_cancels_working_entries(tmp_path):
    broker, risk, journal = make_env(tmp_path)
    broker.max_fill = 2                          # force a working partial BUY
    broker.submit("b1", "TEST", "BUY", 5, 100.0, ts=str(T))
    assert broker.orders["b1"].state is OrderState.PARTIALLY_FILLED

    cancelled = emergency_stop(broker, risk, journal, when=T)
    assert cancelled == ["b1"]
    assert broker.orders["b1"].state is OrderState.CANCELLED
    assert risk.halted and "EMERGENCY" in risk.halt_reason
    kinds = [r[1] for r in journal.recent(10)]
    assert "estop" in kinds


def test_estop_never_cancels_exits(tmp_path):
    broker, risk, journal = make_env(tmp_path)
    broker.submit("b1", "TEST", "BUY", 2, 100.0, ts=str(T))   # filled
    broker.max_fill = 1                          # force a working partial SELL
    broker.submit("s1", "TEST", "SELL", 2, 105.0, ts=str(T))
    assert broker.orders["s1"].state is OrderState.PARTIALLY_FILLED

    emergency_stop(broker, risk, journal, when=T)
    assert broker.orders["s1"].state is OrderState.PARTIALLY_FILLED  # kept alive
    assert risk.halted


def test_estop_never_touches_btc(tmp_path):
    broker, risk, journal = make_env(tmp_path)
    broker.positions["BTCUSD"] = Position("BTCUSD", qty=1.0, avg_cost=50_000.0)
    broker.positions["TEST"] = Position("TEST", qty=2.0, avg_cost=100.0)
    emergency_stop(broker, risk, journal, when=T)
    assert "BTCUSD" in broker.positions          # untouched, even in emergency
    assert risk.halted


def test_resume_clears_halt_and_is_journalled(tmp_path):
    broker, risk, journal = make_env(tmp_path)
    risk.halted = True
    risk.halt_reason = "test"
    resume(risk, journal, when=T)
    assert not risk.halted and risk.halt_reason == ""
    assert risk.peak_equity == risk.equity       # re-based
    kinds = [r[1] for r in journal.recent(10)]
    assert "resume" in kinds


def test_estop_symbol_filter(tmp_path):
    broker, risk, journal = make_env(tmp_path)
    broker.max_fill = 1
    broker.submit("b1", "AAA", "BUY", 2, 100.0, ts=str(T))
    broker.submit("b2", "BBB", "BUY", 2, 100.0, ts=str(T))
    cancelled = emergency_stop(broker, risk, journal, symbol="AAA", when=T)
    assert cancelled == ["b1"]
    assert broker.orders["b2"].state is OrderState.PARTIALLY_FILLED