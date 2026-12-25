"""SQLite-backed multi-turn session memory for HoloDeck."""

from __future__ import annotations

from contextlib import contextmanager
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Iterator, Optional


class SessionMemory:
    """Thread-safe SQLite session & message history store."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    title TEXT NOT NULL DEFAULT ''
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL DEFAULT '',
                    tool_calls_json TEXT,
                    tool_call_id TEXT,
                    name TEXT,
                    created_at REAL NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
                );
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_messages_session_id
                ON messages(session_id, id);
                """
            )
            conn.commit()

    def ensure_session(self, session_id: str, title: str = "") -> dict[str, Any]:
        """Ensure a session row exists and return its metadata dictionary."""
        sid = str(session_id).strip()
        if not sid:
            raise ValueError("session_id must be a non-empty string.")
        now = time.time()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT id, created_at, updated_at, title FROM sessions WHERE id = ?",
                (sid,),
            ).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO sessions (id, created_at, updated_at, title) VALUES (?, ?, ?, ?)",
                    (sid, now, now, title.strip()),
                )
                conn.commit()
                return {
                    "id": sid,
                    "created_at": now,
                    "updated_at": now,
                    "title": title.strip(),
                }
            return {
                "id": row["id"],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
                "title": row["title"],
            }

    def append_message(
        self,
        session_id: str,
        role: str,
        content: str = "",
        tool_calls: Optional[list[dict[str, Any]]] = None,
        tool_call_id: Optional[str] = None,
        name: Optional[str] = None,
    ) -> int:
        """Append a message to a session and return its inserted row ID."""
        sid = str(session_id).strip()
        if not sid:
            raise ValueError("session_id must be a non-empty string.")
        now = time.time()
        content_str = "" if content is None else str(content)
        tool_calls_json = json.dumps(tool_calls, ensure_ascii=False) if tool_calls is not None else None

        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT title FROM sessions WHERE id = ?",
                (sid,),
            ).fetchone()
            if row is None:
                auto_title = content_str.strip()[:60] if role == "user" else ""
                conn.execute(
                    "INSERT INTO sessions (id, created_at, updated_at, title) VALUES (?, ?, ?, ?)",
                    (sid, now, now, auto_title),
                )
            else:
                new_title = row["title"]
                if not new_title and role == "user" and content_str.strip():
                    new_title = content_str.strip()[:60]
                conn.execute(
                    "UPDATE sessions SET updated_at = ?, title = ? WHERE id = ?",
                    (now, new_title, sid),
                )

            cursor = conn.execute(
                """
                INSERT INTO messages (
                    session_id, role, content, tool_calls_json, tool_call_id, name, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (sid, role, content_str, tool_calls_json, tool_call_id, name, now),
            )
            conn.commit()
            return int(cursor.lastrowid or 0)

    def get_messages(self, session_id: str, limit: int = 40) -> list[dict[str, Any]]:
        """Retrieve up to `limit` most recent messages in chronological order."""
        sid = str(session_id).strip()
        if not sid:
            return []
        safe_limit = max(1, min(500, int(limit)))
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, session_id, role, content, tool_calls_json, tool_call_id, name, created_at
                FROM (
                    SELECT id, session_id, role, content, tool_calls_json, tool_call_id, name, created_at
                    FROM messages
                    WHERE session_id = ?
                    ORDER BY id DESC
                    LIMIT ?
                ) sub
                ORDER BY id ASC
                """,
                (sid, safe_limit),
            ).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            tool_calls = None
            if row["tool_calls_json"]:
                try:
                    tool_calls = json.loads(row["tool_calls_json"])
                except json.JSONDecodeError:
                    tool_calls = None
            results.append(
                {
                    "id": row["id"],
                    "session_id": row["session_id"],
                    "role": row["role"],
                    "content": row["content"],
                    "tool_calls": tool_calls,
                    "tool_call_id": row["tool_call_id"],
                    "name": row["name"],
                    "created_at": row["created_at"],
                }
            )
        return results

    def list_sessions(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return most recently active sessions with message counts."""
        safe_limit = max(1, min(200, int(limit)))
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT s.id, s.created_at, s.updated_at, s.title, COUNT(m.id) AS message_count
                FROM sessions s
                LEFT JOIN messages m ON m.session_id = s.id
                GROUP BY s.id
                ORDER BY s.updated_at DESC
                LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()
        return [
            {
                "id": row["id"],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
                "title": row["title"],
                "message_count": row["message_count"],
            }
            for row in rows
        ]

    def clear_session(self, session_id: str) -> None:
        """Delete a session and all of its stored messages."""
        sid = str(session_id).strip()
        if not sid:
            return
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM messages WHERE session_id = ?", (sid,))
            conn.execute("DELETE FROM sessions WHERE id = ?", (sid,))
            conn.commit()
