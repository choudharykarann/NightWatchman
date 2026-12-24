"""Event store: one SQLite file, with full-text search over what the model saw.

Rejected alarms are stored next to confirmed ones on purpose. The rejected log
is the audit trail that lets an owner check the verifier is not hiding real
events, and it is the evidence for the false-alarm numbers in the README.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    at          TEXT NOT NULL,          -- ISO-8601 local time of the trigger
    source      TEXT NOT NULL,
    rule_id     TEXT NOT NULL,
    order_text  TEXT NOT NULL,
    kind        TEXT NOT NULL,
    status      TEXT NOT NULL,          -- confirmed | rejected | unverified
    trigger     TEXT NOT NULL,          -- what the detector reported
    description TEXT NOT NULL,          -- what the vision model saw
    reason      TEXT NOT NULL,
    confidence  REAL NOT NULL,
    verify_ms   INTEGER NOT NULL,
    model       TEXT NOT NULL,
    second_look TEXT NOT NULL,          -- none | agreed | overturned
    boxes       TEXT NOT NULL,          -- JSON list of [x1, y1, x2, y2]
    thumb       TEXT,
    feedback    TEXT,                   -- right | wrong, set by the owner
    clip        TEXT
);
CREATE INDEX IF NOT EXISTS events_status_id ON events (status, id);
CREATE VIRTUAL TABLE IF NOT EXISTS events_fts USING fts5(
    description, order_text, trigger, content='events', content_rowid='id',
    tokenize='porter unicode61'
);
CREATE TRIGGER IF NOT EXISTS events_ai AFTER INSERT ON events BEGIN
    INSERT INTO events_fts (rowid, description, order_text, trigger)
    VALUES (new.id, new.description, new.order_text, new.trigger);
END;
"""


@dataclass
class Event:
    at: str
    source: str
    rule_id: str
    order_text: str
    kind: str
    status: str
    trigger: str
    description: str = ""
    reason: str = ""
    confidence: float = 0.0
    verify_ms: int = 0
    model: str = ""
    second_look: str = "none"
    boxes: list[list[float]] = field(default_factory=list)
    thumb: str | None = None
    clip: str | None = None
    feedback: str | None = None  # the owner's judgement of the verdict: right | wrong
    id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _fts_query(text: str) -> str:
    """Turn free text into a safe FTS5 query: every word must match, as a prefix."""
    words = ["".join(ch for ch in w if ch.isalnum()) for w in text.split()]
    return " ".join(f'"{w}"*' for w in words if w)


class Store:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # One connection guarded by a lock: the watch loop writes, the web server reads.
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._db.executescript("PRAGMA journal_mode=WAL;" + SCHEMA)
            # Databases written by older versions lack the newer columns.
            columns = {row["name"] for row in self._db.execute("PRAGMA table_info(events)")}
            for name, ddl in (
                ("second_look", "TEXT NOT NULL DEFAULT 'none'"),
                ("feedback", "TEXT"),
            ):
                if name not in columns:
                    self._db.execute(f"ALTER TABLE events ADD COLUMN {name} {ddl}")
            self._db.commit()

    def add(self, event: Event) -> Event:
        row = event.to_dict()
        row.pop("id")
        row["boxes"] = json.dumps(row["boxes"])
        columns = ", ".join(row)
        marks = ", ".join(f":{k}" for k in row)
        with self._lock, self._db:
            cur = self._db.execute(f"INSERT INTO events ({columns}) VALUES ({marks})", row)
            event.id = cur.lastrowid
        return event

    def set_clip(self, event_id: int, clip: str) -> None:
        with self._lock, self._db:
            self._db.execute("UPDATE events SET clip = ? WHERE id = ?", (clip, event_id))

    def set_feedback(self, event_id: int, verdict: str | None) -> bool:
        """Record whether the owner agrees with a verdict. False if no such event."""
        with self._lock, self._db:
            cur = self._db.execute(
                "UPDATE events SET feedback = ? WHERE id = ?", (verdict, event_id)
            )
            return cur.rowcount > 0

    def reviewed(self) -> list[Event]:
        """Every event the owner has judged, oldest first."""
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM events WHERE feedback IS NOT NULL ORDER BY id"
            ).fetchall()
        return [self._event(r) for r in rows]

    def search_any(self, words: list[str], limit: int = 30) -> list[Event]:
        """Events matching any of the words, best match first (for questions, not filters)."""
        terms = ["".join(ch for ch in w if ch.isalnum()) for w in words]
        match = " OR ".join(f'"{w}"*' for w in terms if w)
        if not match:
            return []
        sql = (
            "SELECT e.* FROM events e JOIN events_fts f ON f.rowid = e.id "
            "WHERE events_fts MATCH ? ORDER BY bm25(events_fts) LIMIT ?"
        )
        with self._lock:
            rows = self._db.execute(sql, (match, limit)).fetchall()
        return [self._event(r) for r in rows]

    def get(self, event_id: int) -> Event | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM events WHERE id = ?", (event_id,)).fetchone()
        return self._event(row) if row else None

    def list(
        self,
        *,
        status: str | None = None,
        query: str | None = None,
        after_id: int = 0,
        limit: int = 100,
        since: str | None = None,
    ) -> list[Event]:
        """Newest first. ``query`` is free text matched against descriptions and orders."""
        where: list[str] = ["e.id > ?"]
        params: list[int | str] = [after_id]
        join = ""
        if since:
            where.append("e.at >= ?")
            params.append(since)
        if status == "alert":  # everything the owner was told about
            where.append("e.status != 'rejected'")
        elif status:
            where.append("e.status = ?")
            params.append(status)
        fts = _fts_query(query) if query else ""
        if fts:
            join = "JOIN events_fts f ON f.rowid = e.id"
            where.append("events_fts MATCH ?")
            params.append(fts)
        sql = (
            f"SELECT e.* FROM events e {join} WHERE {' AND '.join(where)} "
            "ORDER BY e.id DESC LIMIT ?"
        )
        with self._lock:
            rows = self._db.execute(sql, (*params, limit)).fetchall()
        return [self._event(r) for r in rows]

    def counts(self) -> dict[str, int]:
        with self._lock:
            rows = self._db.execute("SELECT status, COUNT(*) FROM events GROUP BY status")
            found = dict(rows.fetchall())
        return {s: int(found.get(s, 0)) for s in ("confirmed", "rejected", "unverified")}

    def close(self) -> None:
        with self._lock:
            self._db.close()

    @staticmethod
    def _event(row: sqlite3.Row) -> Event:
        data = dict(row)
        data["boxes"] = json.loads(data["boxes"])
        return Event(**data)
