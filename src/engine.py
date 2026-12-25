"""Autonomous trading engine (Step 6).

One engine instance per symbol. tick() is the whole decision loop:

  1. fetch/validate fresh completed candles (failure => no trade)
  2. mark-to-market and roll the risk day
  3. strategy signal on completed candles only
  4. optional LLM review (fail-closed: None or veto => no trade)
  5. deterministic risk gate (halt/limits; exits bypass halts)
  6. broker submission with deterministic client_order_id
  7. journal EVERY decision, including skips and rejections

The model can only approve or veto. It never sizes, never limits,
never executes. Order intents are journaled before submission so
restarts and timeouts cannot create duplicate orders.
"""

import json

from .broker.base import OrderState

WORKING_STATES = (OrderState.PENDING, OrderState.PARTIALLY_FILLED)


class TradingEngine:
    def __init__(self, symbol, strategy, risk, broker, feed, journal,
                 analyst=None, max_candle_age_minutes=None):
        self.symbol = symbol
        self.strategy = strategy
        self.risk = risk
        self.broker = broker
        self.feed = feed
        self.journal = journal
        self.analyst = analyst
        self.max_candle_age_minutes = max_candle_age_minutes

    # --- main loop ----------------------------------------------------
    def tick(self, now, candles=None, news_text=None):
        try:
            if candles is None:
                candles = self.feed.get_candles(now=now)
            if not candles:
                raise ValueError("no candles")
        except Exception as exc:
            self.journal.log("data_error", self.symbol, str(exc), now)
            return None                      # stale/bad data => no trade
        price = candles[-1].close

        self.risk.roll_day(now.date())
        equity = self.broker.equity({self.symbol: price})
        self.risk.update_equity(equity)

        position_open = self.symbol in self.broker.positions
        signal = self.strategy.evaluate(candles, position_open)
        self.journal.log("signal", self.symbol,
                         f"{signal.action}: {signal.reason}", now)

        if signal.action == "ENTER":
            return self._try_enter(now, candles, signal, price, news_text)
        if signal.action == "EXIT" and position_open:
            return self._try_exit(now, price)
        return None

    # --- entry path -----------------------------------------------------
    def _try_enter(self, now, candles, signal, price, news_text):
        sym = self.symbol
        oid = f"{sym}-ENTER-{candles[-1].timestamp}"

        if oid in self.broker.orders or oid in self.journal.known_order_ids():
            self.journal.log("dup_skipped", sym, oid, now)
            return None
        if self._has_working_order():
            self.journal.log("skipped_working_order", sym,
                             "an order for this symbol is still working", now)
            return None

        if self.analyst is not None:
            verdict = self.analyst.review_entry(
                sym, candles, news_text=news_text, now=now,
                max_age_minutes=self.max_candle_age_minutes)
            if verdict is None:
                self.journal.log("llm_blocked", sym,
                                 getattr(self.analyst, "last_error", "unknown"),
                                 now)
                return None
            if getattr(verdict, "action", None) != "approve":
                self.journal.log("llm_veto", sym,
                                 self._verdict_detail(verdict), now)
                return None
            self.journal.log("llm_approve", sym, self._verdict_detail(verdict), now)

        qty = int((signal.target_weight * self.risk.equity) // price)
        if qty <= 0:
            self.journal.log("rejected", sym, "qty zero after sizing", now)
            return None
        notional = qty * price

        decision = self.risk.can_enter(sym, notional)
        if not decision.ok:
            self.journal.log("rejected", sym,
                             f"{decision.reason} (qty={qty})", now)
            return None

        self.risk.reserve(oid, sym, notional)
        self.journal.record_intent(oid, sym, "BUY", qty, now)
        try:
            order = self.broker.submit(oid, sym, "BUY", qty, price, ts=str(now))
        except Exception as exc:
            self.journal.set_intent_status(oid, "UNCERTAIN")
            self.journal.log("submit_error", sym,
                             f"{exc}; order {oid} left uncertain, "
                             f"reservation kept to prevent duplicates", now)
            return None
        return self._settle(oid, order, sym, price, now, side="BUY")

    # --- exit path (never blocked by halts; risk-reducing) --------------
    def _try_exit(self, now, price):
        sym = self.symbol
        qty = self.broker.positions[sym].qty
        oid = f"{sym}-EXIT-{now.strftime('%Y%m%d%H%M%S')}-{qty}"
        if oid in self.broker.orders:
            self.journal.log("dup_skipped", sym, oid, now)
            return None
        self.journal.record_intent(oid, sym, "SELL", qty, now)
        try:
            order = self.broker.submit(oid, sym, "SELL", qty, price, ts=str(now))
        except Exception as exc:
            self.journal.set_intent_status(oid, "UNCERTAIN")
            self.journal.log("submit_error", sym, str(exc), now)
            return None
        return self._settle(oid, order, sym, price, now, side="SELL")

    # --- shared post-submission handling --------------------------------
    def _settle(self, oid, order, sym, price, now, side):
        self.journal.set_intent_status(oid, order.state.value)
        if order.state is OrderState.REJECTED:
            self.risk.release(oid)           # free reservation
            self.journal.log("rejected", sym, order.reject_reason, now)
        elif order.state is OrderState.FILLED:
            value = order.filled_qty * order.avg_fill_price
            self.risk.on_fill(oid, sym, value if side == "BUY" else -value)
            self.risk.update_equity(self.broker.equity({sym: price}))
            self.journal.log(
                "fill", sym,
                f"{side} {order.filled_qty} @ {order.avg_fill_price:.4f}", now)
        else:
            self.journal.log("working", sym,
                             f"{order.state.value} {order.filled_qty}/{order.qty}",
                             now)
        return order

    def _has_working_order(self):
        return any(o.symbol == self.symbol and o.state in WORKING_STATES
                   for o in self.broker.orders.values())

    @staticmethod
    def _verdict_detail(verdict):
        try:
            return json.dumps(verdict.raw)[:500]
        except Exception:
            return str(verdict)[:500]