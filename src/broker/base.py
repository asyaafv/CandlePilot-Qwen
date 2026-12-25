"""Broker interface and shared order types.

HARD RULE: Bitcoin and BTC-related assets are permanently outside the
agent's authority. Never buy, sell, convert, transfer, or liquidate them
— including during emergency shutdowns. Enforced in is_forbidden_symbol().
"""

from dataclasses import dataclass
from enum import Enum
from typing import Protocol

# Absolute exclusion list. Substring check is deliberately conservative:
# any symbol containing BTC or BITCOIN is rejected.
FORBIDDEN_EXACT = {"BTC", "BTCUSD", "BTC-USD", "BTC/USD", "WBTC", "CBTC", "XBTC"}
FORBIDDEN_SUBSTRINGS = ("BTC", "BITCOIN")


def is_forbidden_symbol(symbol: str) -> bool:
    s = symbol.upper().replace("-", "").replace("/", "").replace("_", "")
    if s in FORBIDDEN_EXACT:
        return True
    return any(sub in s for sub in FORBIDDEN_SUBSTRINGS)


class OrderState(Enum):
    PENDING = "PENDING"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"


@dataclass
class Order:
    client_order_id: str
    symbol: str
    side: str            # "BUY" | "SELL"
    qty: float
    state: OrderState
    filled_qty: float = 0.0
    avg_fill_price: float = 0.0
    reject_reason: str = ""
    created_ts: str = ""


@dataclass
class Position:
    symbol: str
    qty: float = 0.0
    avg_cost: float = 0.0


class Broker(Protocol):
    """Interface both the paper simulator and the Webull adapter implement."""

    def submit(self, client_order_id: str, symbol: str, side: str,
               qty: float, reference_price: float,
               ts: str = "") -> Order: ...

    def cancel(self, client_order_id: str) -> Order: ...

    def fill_pending(self, client_order_id: str, reference_price: float,
                     ts: str = "") -> Order: ...

    def equity(self, prices: dict) -> float: ...

    def reconcile(self, reported_positions: dict) -> bool: ...
