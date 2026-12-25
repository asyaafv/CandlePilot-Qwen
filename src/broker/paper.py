"""Local paper-trading broker simulator.

Deterministic, cost-aware, restart-safe. Fills at the reference price
(next candle open in the engine) plus an aggregate cost in bps
(spread + slippage + fees). State persists to JSON so restarts recover
orders, positions, cash, and the seen-order-id set.

HARD RULE: never touches BTC/BITCOIN assets, even in liquidate_all().
"""

import json
from dataclasses import asdict
from pathlib import Path

from .base import Order, OrderState, Position, is_forbidden_symbol


class PaperBroker:
    def __init__(self, cash: float, state_path: str | None = None,
                 cost_bps: float = 10.0, market_open: bool = True,
                 max_fill: float | None = None):
        self.cost_bps = cost_bps
        self.market_open = market_open
        self.max_fill = max_fill          # None = fill entire order
        self.orders: dict[str, Order] = {}
        self.positions: dict[str, Position] = {}
        self.cash = cash
        self.realized_pnl = 0.0
        self.fault = ""                   # non-empty blocks new entries
        self.state_path = Path(state_path) if state_path else None
        if self.state_path and self.state_path.exists():
            self._load()

    # --- persistence ------------------------------------------------
    def _persist(self):
        if not self.state_path:
            return
        data = {
            "cash": self.cash,
            "realized_pnl": self.realized_pnl,
            "fault": self.fault,
            "orders": [asdict(o) | {"state": o.state.value}
                       for o in self.orders.values()],
            "positions": [asdict(p) for p in self.positions.values()],
        }
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2))
        tmp.replace(self.state_path)     # atomic on same filesystem

    def _load(self):
        data = json.loads(self.state_path.read_text())
        self.cash = data["cash"]
        self.realized_pnl = data.get("realized_pnl", 0.0)
        self.fault = data.get("fault", "")
        self.orders = {
            o["client_order_id"]:
                Order(**{k: v for k, v in o.items() if k != "state"},
                      state=OrderState(o["state"]))
            for o in data["orders"]
        }
        self.positions = {p["symbol"]: Position(**p)
                          for p in data.get("positions", [])}

    # --- order lifecycle ---------------------------------------------
    def _reject(self, client_order_id: str, symbol: str, side: str,
                qty: float, reason: str, ts: str) -> Order:
        order = Order(client_order_id, symbol, side, qty,
                      OrderState.REJECTED, reject_reason=reason,
                      created_ts=ts)
        self.orders[client_order_id] = order   # recorded: never resubmit blind
        self._persist()
        return order

    def submit(self, client_order_id: str, symbol: str, side: str,
               qty: float, reference_price: float,
               ts: str = "") -> Order:
        # Duplicate guard: same id -> return the existing order, never refill.
        if client_order_id in self.orders:
            return self.orders[client_order_id]

        if is_forbidden_symbol(symbol):
            return self._reject(client_order_id, symbol, side, qty,
                                "forbidden asset (BTC exclusion)", ts)
        if side not in ("BUY", "SELL"):
            return self._reject(client_order_id, symbol, side, qty,
                                "bad side", ts)
        if qty <= 0 or reference_price <= 0:
            return self._reject(client_order_id, symbol, side, qty,
                                "qty/price must be positive", ts)
        if not self.market_open:
            return self._reject(client_order_id, symbol, side, qty,
                                "market closed", ts)
        if self.fault:
            return self._reject(client_order_id, symbol, side, qty,
                                f"broker fault: {self.fault}", ts)
        if side == "BUY" and qty * reference_price > self.cash:
            return self._reject(client_order_id, symbol, side, qty,
                                "insufficient cash", ts)

        # Register the order with its FULL qty before any fill is applied,
        # so partial fills record qty correctly and can be completed later.
        order = Order(client_order_id, symbol, side, qty,
                      OrderState.PENDING, created_ts=ts)
        self.orders[client_order_id] = order
        fill_qty = qty if self.max_fill is None else min(qty, self.max_fill)
        price = self._fill_price(reference_price, side)
        self._apply_fill(client_order_id, symbol, side, fill_qty, price)
        order.state = (OrderState.FILLED if fill_qty >= qty
                       else OrderState.PARTIALLY_FILLED)
        self._persist()
        return order

    def _fill_price(self, reference_price: float, side: str) -> float:
        drift = self.cost_bps / 10_000.0
        return reference_price * (1 + drift) if side == "BUY" \
            else reference_price * (1 - drift)

    def _apply_fill(self, client_order_id, symbol, side, fill_qty, price):
        pos = self.positions.get(symbol)
        if side == "BUY":
            self.cash -= fill_qty * price
            if pos is None:
                pos = Position(symbol, 0.0, 0.0)
                self.positions[symbol] = pos
            new_qty = pos.qty + fill_qty
            pos.avg_cost = ((pos.avg_cost * pos.qty) + fill_qty * price) / new_qty
            pos.qty = new_qty
        else:
            if pos is None or pos.qty < fill_qty - 1e-12:
                raise ValueError(f"cannot sell {fill_qty} of {symbol}")
            self.cash += fill_qty * price
            self.realized_pnl += (price - pos.avg_cost) * fill_qty
            pos.qty -= fill_qty
            if pos.qty <= 1e-12:
                del self.positions[symbol]

        order = self.orders.get(client_order_id)
        if order is None:
            order = Order(client_order_id, symbol, side, fill_qty,
                          OrderState.PENDING, created_ts="")
            self.orders[client_order_id] = order
        order.filled_qty += fill_qty
        total = order.filled_qty
        order.avg_fill_price = ((order.avg_fill_price *
                                 (total - fill_qty)) + fill_qty * price) / total

    def fill_pending(self, client_order_id: str, reference_price: float,
                     ts: str = "") -> Order:
        order = self.orders.get(client_order_id)
        if order is None:
            raise KeyError(client_order_id)
        if order.state is not OrderState.PARTIALLY_FILLED:
            return order
        remaining = order.qty - order.filled_qty
        if remaining <= 1e-12:
            order.state = OrderState.FILLED
            self._persist()
            return order
        price = self._fill_price(reference_price, order.side)
        self._apply_fill(client_order_id, order.symbol, order.side,
                         remaining, price)
        order.state = OrderState.FILLED
        self._persist()
        return order

    def cancel(self, client_order_id: str) -> Order:
        order = self.orders.get(client_order_id)
        if order is None:
            raise KeyError(client_order_id)
        if order.state in (OrderState.PENDING, OrderState.PARTIALLY_FILLED):
            order.state = OrderState.CANCELLED
            self._persist()
        return order

    # --- account ------------------------------------------------------
    def equity(self, prices: dict) -> float:
        eq = self.cash
        for sym, pos in self.positions.items():
            if sym in prices:
                eq += pos.qty * prices[sym]
        return eq

    def liquidate_all(self, prices: dict, ts: str = "") -> list[Order]:
        """Emergency exit. NEVER touches forbidden (BTC) assets."""
        orders = []
        for sym in list(self.positions):
            if is_forbidden_symbol(sym):
                continue        # absolute: not even in emergencies
            pos = self.positions[sym]
            oid = f"liq-{sym}-{ts or 'now'}"
            if oid in self.orders:
                continue
            orders.append(self.submit(oid, sym, "SELL", pos.qty,
                                      prices.get(sym, pos.avg_cost), ts))
        return orders

    def reconcile(self, reported_positions: dict) -> bool:
        """Compare against broker-reported positions. Mismatch => fault."""
        internal = {s: p.qty for s, p in self.positions.items()
                    if not is_forbidden_symbol(s)}
        reported = {s: q for s, q in reported_positions.items()
                    if not is_forbidden_symbol(s)}
        if internal != reported:
            self.fault = f"position mismatch: internal={internal} reported={reported}"
            self._persist()
            return False
        return True
