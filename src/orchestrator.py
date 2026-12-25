"""Multi-symbol orchestrator (Step 8).

One TradingEngine per symbol, sharing the same risk engine, broker,
and journal. A data or broker failure on one symbol never blocks the
others; each engine fails closed independently.
"""

from .engine import TradingEngine


class Orchestrator:
    def __init__(self, symbols, risk, broker, feed_for, journal,
                 strategy_for, analyst=None, stop_pct=None,
                 target_pct=None, max_candle_age_minutes=None):
        self.symbols = list(symbols)
        self.engines = {
            sym: TradingEngine(
                sym, strategy_for(sym), risk, broker, feed_for(sym), journal,
                analyst=analyst, stop_pct=stop_pct, target_pct=target_pct,
                max_candle_age_minutes=max_candle_age_minutes)
            for sym in symbols
        }

    def tick(self, now, candles_by_symbol=None, news_by_symbol=None):
        results = {}
        prices = {}
        for sym, cs in (candles_by_symbol or {}).items():
            if cs:
                prices[sym] = cs[-1].close
        for sym in self.symbols:
            engine = self.engines[sym]
            candles = (candles_by_symbol or {}).get(sym)
            news = (news_by_symbol or {}).get(sym)
            results[sym] = engine.tick(now, candles=candles, news_text=news,
                                       prices=prices)
        return results