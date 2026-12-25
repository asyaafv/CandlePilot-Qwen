"""SQLite decision journal (Step 6).

Every decision — including rejections and skips — and every fill is
recorded. Order intents are committed BEFORE broker submission so a
crash or timeout can never cause a blind duplicate after restart.
"""

import sqlite3
from datetime import datetime, timezone


class Journal:
    def __init__(self, path):
        self.conn = sqlite3.connect(str(path))
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS events ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "ts TEXT, kind TEXT, symbol TEXT, detail TEXT)")
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS order_intents ("
            "client_order_id TEXT PRIMARY KEY, symbol TEXT, side TEXT, "
            "qty REAL, status TEXT, ts TEXT)")
        self.conn.commit()

    @staticmethod
    def _ts(now):
        if isinstance(now, datetime):
            return now.isoformat()
        return str(now) if now else datetime.now(timezone.utc).isoformat()

    def log(self, kind, symbol, detail, now=None):
        self.conn.execute(
            "INSERT INTO events (ts, kind, symbol, detail) VALUES (?,?,?,?)",
            (self._ts(now), kind, symbol, str(detail)[:2000]))
        self.conn.commit()

    def record_intent(self, client_order_id, symbol, side, qty, now=None):
        """INSERT OR IGNORE: re-recording the same id is a no-op."""
        self.conn.execute(
            "INSERT OR IGNORE INTO order_intents "
            "(client_order_id, symbol, side, qty, status, ts) "
            "VALUES (?,?,?,?,?,?)",
            (client_order_id, symbol, side, qty, "RECORDED", self._ts(now)))
        self.conn.commit()

    def set_intent_status(self, client_order_id, status):
        self.conn.execute(
            "UPDATE order_intents SET status=? WHERE client_order_id=?",
            (status, client_order_id))
        self.conn.commit()

    def intent_status(self, client_order_id):
        row = self.conn.execute(
            "SELECT status FROM order_intents WHERE client_order_id=?",
            (client_order_id,)).fetchone()
        return row[0] if row else None

    def known_order_ids(self):
        return {r[0] for r in self.conn.execute(
            "SELECT client_order_id FROM order_intents")}

    def recent(self, limit=50):
        return self.conn.execute(
            "SELECT ts, kind, symbol, detail FROM events "
            "ORDER BY id DESC LIMIT ?", (limit,)).fetchall()

    def close(self):
        self.conn.close()