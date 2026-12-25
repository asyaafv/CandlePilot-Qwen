"""Deterministic risk engine.

All trading limits are enforced here, in code, outside any model.
The LLM layer can propose trades but can never modify these limits,
the halt state, or credentials.
"""

import yaml
from dataclasses import dataclass
from datetime import date
from pathlib import Path


@dataclass
class RiskLimits:
    max_position_pct: float = 0.05
    max_exposure_pct: float = 0.50
    daily_loss_limit_pct: float = 0.02
    drawdown_limit_pct: float = 0.10
    min_order_usd: float = 2.0
    allow_short: bool = False

    @classmethod
    def from_file(cls, path="config/risk.yaml"):
        cfg = yaml.safe_load(Path(path).read_text())["limits"]
        return cls(**cfg)


@dataclass
class Decision:
    ok: bool
    reason: str = ""


class RiskEngine:
    """Gatekeeper for every proposed entry. Exits are never blocked."""

    def __init__(self, limits: RiskLimits, starting_equity: float,
                 known_order_ids=()):
        self.limits = limits
        self.equity = starting_equity
        self.peak_equity = starting_equity
        self.day_start_equity = starting_equity
        self.day = date.today()
        self.positions: dict[str, float] = {}    # symbol -> net notional
        self.open_orders: dict[str, tuple] = {}  # client_order_id -> (symbol, notional)
        self.seen_order_ids: set = set(known_order_ids)  # persisted across restarts
        self.halted = False
        self.halt_reason = ""

    # --- lifecycle -------------------------------------------------
    def roll_day(self, new_day: date):
        """Call once per session with the current trading day."""
        if new_day != self.day:
            self.day = new_day
            self.day_start_equity = self.equity

    def update_equity(self, equity: float):
        """Mark-to-market. Latching halts: only manual_reset_halt clears them."""
        self.equity = equity
        self.peak_equity = max(self.peak_equity, equity)
        daily_loss = (self.day_start_equity - equity) / self.day_start_equity
        drawdown = (self.peak_equity - equity) / self.peak_equity
        if daily_loss >= self.limits.daily_loss_limit_pct:
            self.halted, self.halt_reason = True, f"daily loss {daily_loss:.2%}"
        if drawdown >= self.limits.drawdown_limit_pct:
            self.halted, self.halt_reason = True, f"drawdown {drawdown:.2%}"

    def manual_reset_halt(self):
        """Emergency-stop release. Requires a human; the model never calls this."""
        self.halted, self.halt_reason = False, ""
        self.peak_equity = self.equity
        self.day_start_equity = self.equity

    # --- order gate ------------------------------------------------
    def is_duplicate(self, client_order_id: str) -> bool:
        """True if this order id was ever seen (in-flight, filled, or persisted)."""
        return client_order_id in self.seen_order_ids or \
            client_order_id in self.open_orders

    def can_enter(self, symbol: str, notional: float) -> Decision:
        L = self.limits
        if self.halted:
            return Decision(False, f"halted: {self.halt_reason}")
        if notional < L.min_order_usd:
            return Decision(False, "below min order")
        exposure = sum(self.positions.values()) + \
            sum(n for _, n in self.open_orders.values())
        pos = self.positions.get(symbol, 0.0)
        if (exposure + notional) > self.equity * L.max_exposure_pct:
            return Decision(False, "total exposure limit")
        if (pos + notional) > self.equity * L.max_position_pct:
            return Decision(False, "position size limit")
        if notional > self.equity * 0.98:
            return Decision(False, "insufficient equity headroom")
        return Decision(True)

    def reserve(self, client_order_id: str, symbol: str, notional: float):
        """Commit exposure BEFORE submitting, so a timeout cannot double-buy."""
        self.seen_order_ids.add(client_order_id)
        self.open_orders[client_order_id] = (symbol, notional)

    def release(self, client_order_id: str):
        """Cancel/reject: free reserved exposure. Never blocks risk-reducing flow."""
        self.open_orders.pop(client_order_id, None)

    def on_fill(self, client_order_id: str, symbol: str, notional: float,
                realized_pnl: float = 0.0):
        """Apply a fill (or partial fill) and re-check loss limits."""
        self.open_orders.pop(client_order_id, None)
        self.positions[symbol] = self.positions.get(symbol, 0.0) + notional
        if abs(self.positions[symbol]) < 1e-9:
            self.positions.pop(symbol, None)
        self.update_equity(self.equity + realized_pnl)
