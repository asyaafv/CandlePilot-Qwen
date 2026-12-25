import pytest

from src.broker.base import OrderState, Position, is_forbidden_symbol
from src.broker.paper import PaperBroker


def broker(tmp_path, cash=10_000, **kw):
    return PaperBroker(cash, state_path=str(tmp_path / "state.json"), **kw)


def test_buy_fills_with_cost(tmp_path):
    b = broker(tmp_path, cost_bps=10)
    o = b.submit("o1", "TEST", "BUY", 10, 100.0)
    assert o.state is OrderState.FILLED
    assert o.avg_fill_price == pytest.approx(100.10)
    assert b.cash == pytest.approx(10_000 - 10 * 100.10)
    assert b.positions["TEST"].qty == 10


def test_sell_fills_below_reference_and_realized_pnl(tmp_path):
    b = broker(tmp_path, cost_bps=10)
    b.submit("o1", "TEST", "BUY", 10, 100.0)
    o = b.submit("o2", "TEST", "SELL", 10, 110.0)
    assert o.avg_fill_price == pytest.approx(109.89)
    assert b.realized_pnl == pytest.approx((109.89 - 100.10) * 10)
    assert "TEST" not in b.positions


def test_duplicate_submit_never_double_fills(tmp_path):
    b = broker(tmp_path)
    first = b.submit("dup1", "TEST", "BUY", 5, 100.0)
    again = b.submit("dup1", "TEST", "BUY", 5, 100.0)
    assert again is first
    assert b.positions["TEST"].qty == 5          # not 10
    cash_after = b.cash
    b.submit("dup1", "TEST", "BUY", 5, 100.0)
    assert b.cash == cash_after


def test_restart_recovery(tmp_path):
    b1 = broker(tmp_path)
    b1.submit("r1", "TEST", "BUY", 5, 100.0)
    cash1 = b1.cash

    b2 = broker(tmp_path)                        # simulate restart
    assert b2.cash == pytest.approx(cash1)
    assert b2.positions["TEST"].qty == 5
    assert b2.orders["r1"].state is OrderState.FILLED
    # duplicate after restart still blocked
    assert b2.submit("r1", "TEST", "BUY", 5, 100.0).state is OrderState.FILLED
    assert b2.positions["TEST"].qty == 5


def test_partial_fill_then_complete(tmp_path):
    b = broker(tmp_path, max_fill=3)
    o = b.submit("p1", "TEST", "BUY", 5, 100.0)
    assert o.state is OrderState.PARTIALLY_FILLED
    assert o.filled_qty == 3
    o2 = b.fill_pending("p1", 101.0)
    assert o2.state is OrderState.FILLED
    assert o2.filled_qty == 5
    assert b.positions["TEST"].qty == 5


def test_cancel_partial_then_keep_filled(tmp_path):
    b = broker(tmp_path)
    b.max_fill = 2
    o = b.submit("c1", "TEST", "BUY", 5, 100.0)
    assert o.state is OrderState.PARTIALLY_FILLED
    b.cancel("c1")
    assert b.orders["c1"].state is OrderState.CANCELLED
    assert b.positions["TEST"].qty == 2          # partial fill kept


def test_market_closed_rejects(tmp_path):
    b = broker(tmp_path, market_open=False)
    o = b.submit("x1", "TEST", "BUY", 1, 100.0)
    assert o.state is OrderState.REJECTED
    assert "market closed" in o.reject_reason
    assert b.cash == 10_000


def test_insufficient_cash_rejected(tmp_path):
    b = broker(tmp_path, cash=100)
    o = b.submit("x2", "TEST", "BUY", 10, 100.0)
    assert o.state is OrderState.REJECTED
    assert "cash" in o.reject_reason


# --- Bitcoin exclusion (absolute) ------------------------------------

def test_forbidden_symbol_detection():
    for s in ["BTC", "BTCUSD", "BTC-USD", "WBTC", "xbtc/usdt", "BITCOIN"]:
        assert is_forbidden_symbol(s), s
    assert not is_forbidden_symbol("SPY")
    assert not is_forbidden_symbol("QQQ")
    # conservative substring rule: anything containing BTC is blocked
    assert is_forbidden_symbol("BTCX")


def test_btc_order_rejected(tmp_path):
    b = broker(tmp_path)
    o = b.submit("btc1", "BTCUSD", "BUY", 1, 50_000.0)
    assert o.state is OrderState.REJECTED
    assert "forbidden" in o.reject_reason
    assert b.cash == 10_000
    assert "BTCUSD" not in b.positions


def test_liquidate_all_never_touches_btc(tmp_path):
    b = broker(tmp_path)
    # inject a BTC position as if it existed externally
    b.positions["BTCUSD"] = Position("BTCUSD", qty=1.0, avg_cost=50_000.0)
    b.positions["TEST"] = Position("TEST", qty=5.0, avg_cost=100.0)
    b.liquidate_all({"BTCUSD": 50_000.0, "TEST": 100.0}, ts="t1")
    assert "BTCUSD" in b.positions               # untouched, even in emergency
    assert "TEST" not in b.positions             # normal asset exited


def test_reconcile_mismatch_sets_fault(tmp_path):
    b = broker(tmp_path)
    b.submit("rc1", "TEST", "BUY", 5, 100.0)
    assert b.reconcile({"TEST": 5.0}) is True
    assert b.reconcile({"TEST": 7.0}) is False
    assert b.fault != ""
    # fault blocks new entries but monitoring/reconcile continue
    o = b.submit("rc2", "TEST", "BUY", 1, 100.0)
    assert o.state is OrderState.REJECTED


def test_equity_marks_positions(tmp_path):
    b = broker(tmp_path)
    b.submit("eq1", "TEST", "BUY", 5, 100.0)
    eq = b.equity({"TEST": 110.0})
    assert eq == pytest.approx(b.cash + 5 * 110.0)
