from datetime import date, timedelta

from src.risk import RiskEngine, RiskLimits


def make_engine(equity=10_000):
    return RiskEngine(RiskLimits(), equity)


def test_position_limit():
    e = make_engine()
    assert e.can_enter("SPY", 500).ok          # exactly 5%
    assert not e.can_enter("SPY", 600).ok      # >5% of equity


def test_exposure_limit_includes_open_orders():
    e = make_engine()
    for s in "ABCDEFGHI":
        e.reserve(f"ex-{s}", s, 500)           # 4500 reserved
    e.reserve("ex-extra", "EXTRA", 100)        # total 4600
    # position limit (5% = 500) is not the binding constraint here:
    d = e.can_enter("J", 500)                  # 4600 + 500 = 5100 > 5000
    assert not d.ok and "exposure" in d.reason
    assert e.can_enter("J", 400).ok            # 4600 + 400 = 5000, exactly at cap


def test_duplicate_rejected_before_and_after_submission():
    e = make_engine()
    assert not e.is_duplicate("abc")
    e.reserve("abc", "SPY", 100)
    assert e.is_duplicate("abc")               # in-flight
    e.release("abc")
    assert e.is_duplicate("abc")               # still seen after cancel/timeout


def test_restart_recovery_via_persisted_ids():
    persisted = {"order-1", "order-2"}
    e = RiskEngine(RiskLimits(), 10_000, known_order_ids=persisted)
    assert e.is_duplicate("order-1")
    assert not e.is_duplicate("order-3")


def test_daily_loss_halt_blocks_new_entries():
    e = make_engine()
    e.update_equity(9_700)                     # -3% on the day
    assert e.halted
    assert not e.can_enter("SPY", 100).ok


def test_drawdown_halt():
    e = make_engine()
    e.update_equity(11_000)                    # new peak
    e.update_equity(9_800)                     # -10.9% from peak
    assert e.halted and "drawdown" in e.halt_reason


def test_halt_blocks_entries_but_not_exits():
    e = make_engine()
    e.reserve("buy1", "SPY", 500)
    e.on_fill("buy1", "SPY", 500)
    e.update_equity(9_600)                     # halt
    assert e.halted
    assert not e.can_enter("QQQ", 100).ok      # new entries blocked
    e.on_fill("sell1", "SPY", -500, realized_pnl=-50)  # exits always allowed
    assert e.positions == {}


def test_release_never_blocked():
    e = make_engine()
    e.update_equity(9_000)
    assert e.halted
    e.reserve("x", "SPY", 100)
    e.release("x")                             # risk-reducing: always permitted
    assert "x" not in e.open_orders


def test_new_day_resets_daily_loss_tracking():
    e = make_engine()
    e.update_equity(9_600)
    e.roll_day(date.today() + timedelta(days=1))
    e.manual_reset_halt()
    assert e.can_enter("SPY", 100).ok


def test_partial_fill_updates_position():
    e = make_engine()
    e.reserve("p1", "SPY", 500)
    e.on_fill("p1", "SPY", 200, realized_pnl=0)
    e.on_fill("p1", "SPY", 300, realized_pnl=0)
    assert e.positions["SPY"] == 500
    assert "p1" not in e.open_orders
