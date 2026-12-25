"""CLI dashboard + emergency stop (Step 7).

Views: account, positions, open orders, risk status, recent journal.
Emergency stop (estop):
  - halts ALL new entries (risk.halted, latched until manual resume)
  - cancels WORKING ENTRY (BUY) orders only; never cancels exits
  - never touches BTC/BITCOIN assets (outside agent authority,
    even during emergencies)
  - documents everything in the journal

What estop does NOT do: guarantee any fill price, liquidate
positions, or clear the halt. Stop orders/limits may remain
unfilled; recovery is manual (`resume`) and deliberate.
"""

import argparse
from datetime import datetime, timezone

from .broker.base import OrderState, is_forbidden_symbol

WORKING = (OrderState.PENDING, OrderState.PARTIALLY_FILLED)


def fmt_money(x):
    return f"${x:,.2f}"


def exposure(broker):
    pos = sum(p.qty * p.avg_cost for p in broker.positions.values())
    reserved = 0.0  # broker tracks fills, not risk reservations; use positions
    return pos + reserved


def render_status(broker, risk, journal, limit=10, prices=None):
    prices = prices or {}
    equity = broker.equity(prices) if prices else risk.equity
    L = risk.limits
    lines = ["=== ACCOUNT ===",
             f"Cash:            {fmt_money(broker.cash)}",
             f"Equity:          {fmt_money(equity)}",
             f"Realized P/L:    {fmt_money(broker.realized_pnl)}",
             "", "=== POSITIONS ==="]
    if not broker.positions:
        lines.append("  (none)")
    for sym, p in broker.positions.items():
        mark = prices.get(sym)
        upl = (mark - p.avg_cost) * p.qty if mark else 0.0
        lines.append(f"  {sym}: qty={p.qty:g} avg={fmt_money(p.avg_cost)} "
                     f"uP/L={fmt_money(upl)}")
    lines += ["", "=== OPEN ORDERS ==="]
    working = [o for o in broker.orders.values() if o.state in WORKING]
    if not working:
        lines.append("  (none)")
    for o in working:
        lines.append(f"  {o.client_order_id}: {o.side} {o.symbol} "
                     f"{o.filled_qty:g}/{o.qty:g} {o.state.value}")
    pos_val = sum(p.qty * prices.get(s, p.avg_cost)
                  for s, p in broker.positions.items())
    exp_pct = pos_val / equity * 100 if equity else 0.0
    daily = risk.day_start_equity - risk.equity
    dd = (risk.peak_equity - risk.equity) / risk.peak_equity * 100 \
        if risk.peak_equity else 0.0
    lines += ["", "=== RISK ===",
              f"Exposure:        {fmt_money(pos_val)} ({exp_pct:.1f}% "
              f"of cap {L.max_exposure_pct:.0%})",
              f"Day P/L:         {fmt_money(-daily)}",
              f"Drawdown:        {dd:.2f}% (cap {L.drawdown_limit_pct:.0%})",
              f"Halted:          {'YES — ' + risk.halt_reason if risk.halted else 'no'}",
              f"Broker fault:    {broker.fault or 'none'}",
              "", f"=== RECENT DECISIONS (last {limit}) ==="]
    for ts, kind, sym, detail in journal.recent(limit):
        lines.append(f"  {ts} [{kind}] {sym}: {detail[:90]}")
    return "\n".join(lines)


def emergency_stop(broker, risk, journal, symbol=None, when=None):
    """Halt entries, cancel working BUY orders. Never touches exits or BTC."""
    when = when or datetime.now(timezone.utc)
    risk.halted = True
    risk.halt_reason = "EMERGENCY STOP (manual)"
    cancelled = []
    skipped_forbidden = []
    for oid, order in list(broker.orders.items()):
        if order.state not in WORKING or order.side != "BUY":
            continue                      # exits are risk-reducing: keep alive
        if is_forbidden_symbol(order.symbol):
            skipped_forbidden.append(oid) # BTC outside agent authority
            continue
        if symbol is not None and order.symbol != symbol:
            continue
        broker.cancel(oid)
        cancelled.append(oid)
    journal.log("estop", symbol or "*",
                f"entries halted; cancelled: {cancelled or 'none'}"
                + (f"; forbidden skipped: {skipped_forbidden}"
                   if skipped_forbidden else ""), when)
    return cancelled


def resume(risk, journal, when=None):
    """Manual, deliberate halt release. The model can never call this."""
    when = when or datetime.now(timezone.utc)
    risk.manual_reset_halt()
    journal.log("resume", "*", "halt cleared manually by operator", when)


def main(argv=None):
    parser = argparse.ArgumentParser(description="CandlePilot-Qwen dashboard")
    parser.add_argument("command", choices=["status", "estop", "resume", "log"])
    parser.add_argument("--symbol")
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--data", default="data")
    args = parser.parse_args(argv)

    import json
    import sqlite3
    from pathlib import Path
    from .broker.paper import PaperBroker
    from .journal import Journal
    from .risk import RiskEngine, RiskLimits

    data = Path(args.data)
    journal = Journal(data / "journal.sqlite3")
    broker_file = data / "broker.json"
    broker = PaperBroker(0.0, state_path=str(broker_file)) \
        if broker_file.exists() else PaperBroker(0.0)
    risk_file = data / "risk_state.json"
    risk = RiskEngine(RiskLimits.from_file("config/risk.yaml"), 0.0)
    if risk_file.exists():
        st = json.loads(risk_file.read_text())
        risk.equity = st.get("equity", 0.0)
        risk.peak_equity = st.get("peak_equity", risk.equity)
        risk.day_start_equity = st.get("day_start_equity", risk.equity)
        risk.halted = st.get("halted", False)
        risk.halt_reason = st.get("halt_reason", "")

    if args.command == "status":
        print(render_status(broker, risk, journal, limit=args.n))
    elif args.command == "estop":
        cancelled = emergency_stop(broker, risk, journal, symbol=args.symbol)
        print(f"Emergency stop engaged. Cancelled entries: {cancelled or 'none'}")
        print("Positions were NOT liquidated; exits remain active. "
              "Fills are never guaranteed.")
    elif args.command == "resume":
        resume(risk, journal)
        print("Halt cleared (manual reset). Peak/day-start equity re-based.")
    elif args.command == "log":
        for row in journal.recent(args.n):
            print(row)
    journal.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())