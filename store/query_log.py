"""Saves every chat question and answer, with the user's 👍/👎 rating.

This is step 1 of learning from users' queries: nothing can be reviewed,
reused or measured until it has been saved. Personal details (emails and
phone numbers) are removed before anything is written.
"""
import json
import re
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "data" / "queries.db"

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE_CANDIDATE = re.compile(r"(?<![\w.])\+?\d[\d\s()-]{7,}\d(?![\w.])")
MIN_PHONE_DIGITS = 10

SCHEMA = """
CREATE TABLE IF NOT EXISTS queries (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at    TEXT    NOT NULL,
    session_id    TEXT    NOT NULL,
    question      TEXT    NOT NULL,
    answer        TEXT    NOT NULL,
    tool_calls    TEXT    NOT NULL,
    provider      TEXT,
    latency_ms    INTEGER,
    status        TEXT    NOT NULL CHECK (status IN ('answered', 'error')),
    rating        INTEGER CHECK (rating IN (-1, 1)),
    comment       TEXT,
    review_status TEXT    NOT NULL DEFAULT 'pending',
    source        TEXT    NOT NULL DEFAULT 'chat' CHECK (source IN ('chat', 'configurator')),
    details       TEXT
);
"""

ADDED_COLUMNS = {
    "source": "TEXT NOT NULL DEFAULT 'chat' CHECK (source IN ('chat', 'configurator'))",
    "details": "TEXT",
}


def mask_personal(text: str) -> str:
    """Replace emails and phone numbers. Wall sizes, resolutions and dates are kept,
    because they have fewer than 10 digits in a row."""
    text = EMAIL.sub("[email removed]", text)

    def phone(match: re.Match) -> str:
        digits = sum(ch.isdigit() for ch in match.group())
        return "[phone removed]" if digits >= MIN_PHONE_DIGITS else match.group()

    return PHONE_CANDIDATE.sub(phone, text)


def extract_tool_calls(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The tool calls in a turn's messages, as [{"name": ..., "arguments": {...}}]."""
    calls = []
    for message in messages:
        for call in message.get("tool_calls") or []:
            raw = call["function"].get("arguments") or "{}"
            try:
                arguments = json.loads(raw)
            except json.JSONDecodeError:
                arguments = {"_unparsed": raw}
            calls.append({"name": call["function"]["name"], "arguments": arguments})
    return calls


class QueryLog:
    def __init__(self, path: str | Path = DEFAULT_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn, conn:
            conn.executescript(SCHEMA)
            existing = {row["name"] for row in conn.execute("PRAGMA table_info(queries)")}
            for column, definition in ADDED_COLUMNS.items():
                if column not in existing:
                    conn.execute(f"ALTER TABLE queries ADD COLUMN {column} {definition}")


    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    def log(self, *, session_id: str, question: str, answer: str,
            tool_calls: list[dict[str, Any]], provider: str | None = None,
            latency_ms: int | None = None, status: str = "answered",
            source: str = "chat", details: dict[str, Any] | None = None) -> int:
        """Save one question (or configuration) and its answer. Returns the new row's id."""
        with closing(self._connect()) as conn, conn:
            cursor = conn.execute(
                "INSERT INTO queries (created_at, session_id, question, answer, tool_calls,"
                " provider, latency_ms, status, source, details)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (datetime.now(timezone.utc).isoformat(timespec="seconds"), session_id,
                 mask_personal(question), mask_personal(answer), json.dumps(tool_calls),
                 provider, latency_ms, status, source,
                 json.dumps(details) if details is not None else None),
            )
            return cursor.lastrowid

    def rate(self, query_id: int, rating: int, comment: str | None = None) -> None:
        """Store 👍 (1) or 👎 (-1), and an optional comment."""
        if rating not in (1, -1):
            raise ValueError("Rating must be 1 (👍) or -1 (👎).")
        clean = mask_personal(comment.strip()) if comment and comment.strip() else None
        with closing(self._connect()) as conn, conn:
            cursor = conn.execute(
                "UPDATE queries SET rating = ?, comment = COALESCE(?, comment) WHERE id = ?",
                (rating, clean, query_id),
            )
            if cursor.rowcount == 0:
                raise ValueError(f"No saved question with id {query_id}.")

    def rate_if_unrated(self, query_id: int, rating: int) -> None:
        """Set a rating only if the user hasn't given one (used for implicit signals,
        e.g. downloading the PDF counts as 👍 unless the user clicked 👎)."""
        if rating not in (1, -1):
            raise ValueError("Rating must be 1 (👍) or -1 (👎).")
        with closing(self._connect()) as conn, conn:
            conn.execute("UPDATE queries SET rating = ? WHERE id = ? AND rating IS NULL",
                         (rating, query_id))

    def get(self, query_id: int) -> dict[str, Any] | None:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM queries WHERE id = ?", (query_id,)).fetchone()
        return self._to_dict(row) if row else None

    def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        """Newest first."""
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM queries ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [self._to_dict(row) for row in rows]

    @staticmethod
    def _to_dict(row: sqlite3.Row) -> dict[str, Any]:
        record = dict(row)
        record["tool_calls"] = json.loads(record["tool_calls"])
        record["details"] = json.loads(record["details"]) if record.get("details") else None
        return record