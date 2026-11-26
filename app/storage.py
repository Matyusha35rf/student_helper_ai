"""SQLite persistence for user modes, conversation history, and daily quotas."""

from dataclasses import dataclass
from datetime import date
from pathlib import Path
import sqlite3
import threading

from app.prompts import DEFAULT_MODE, MODES


@dataclass(frozen=True, slots=True)
class ChatMessage:
    """Single message stored in conversation history."""

    role: str
    content: str


class Storage:
    """Thread-safe SQLite storage for bot state."""

    def __init__(self, db_path: str) -> None:
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id INTEGER PRIMARY KEY,
                    mode TEXT NOT NULL,
                    daily_date TEXT NOT NULL,
                    daily_count INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_messages_user_id ON messages (user_id, id)"
            )

    def _ensure_user_locked(self, user_id: int, today_str: str) -> sqlite3.Row:
        row = self._conn.execute(
            "SELECT user_id, mode, daily_date, daily_count FROM users WHERE user_id = ?",
            (user_id,),
        ).fetchone()
        if row is None:
            self._conn.execute(
                "INSERT INTO users (user_id, mode, daily_date, daily_count) VALUES (?, ?, ?, 0)",
                (user_id, DEFAULT_MODE, today_str),
            )
            return self._conn.execute(
                "SELECT user_id, mode, daily_date, daily_count FROM users WHERE user_id = ?",
                (user_id,),
            ).fetchone()

        if row["daily_date"] != today_str:
            self._conn.execute(
                "UPDATE users SET daily_date = ?, daily_count = 0 WHERE user_id = ?",
                (today_str, user_id),
            )
            return self._conn.execute(
                "SELECT user_id, mode, daily_date, daily_count FROM users WHERE user_id = ?",
                (user_id,),
            ).fetchone()

        return row

    def get_user_state(
        self, user_id: int, daily_limit: int, today: date | None = None
    ) -> tuple[str, int]:
        """Return `(mode_key, remaining_messages_today)` for the user."""
        today_str = (today or date.today()).isoformat()
        with self._lock, self._conn:
            row = self._ensure_user_locked(user_id, today_str)
            mode = row["mode"] if row["mode"] in MODES else DEFAULT_MODE
            remaining = max(0, daily_limit - int(row["daily_count"]))
            return mode, remaining

    def set_mode(self, user_id: int, mode_key: str, today: date | None = None) -> str:
        """Update and return the user's selected mode."""
        if mode_key not in MODES:
            raise ValueError(f"Unknown mode: {mode_key}")
        today_str = (today or date.today()).isoformat()
        with self._lock, self._conn:
            self._ensure_user_locked(user_id, today_str)
            self._conn.execute(
                "UPDATE users SET mode = ? WHERE user_id = ?",
                (mode_key, user_id),
            )
        return mode_key

    def get_history(self, user_id: int, limit: int) -> list[ChatMessage]:
        """Return up to `limit` most recent messages in chronological order."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT role, content FROM (
                    SELECT id, role, content
                    FROM messages
                    WHERE user_id = ?
                    ORDER BY id DESC
                    LIMIT ?
                )
                ORDER BY id ASC
                """,
                (user_id, limit),
            ).fetchall()
        return [ChatMessage(role=row["role"], content=row["content"]) for row in rows]

    def record_exchange(
        self,
        user_id: int,
        user_text: str,
        assistant_text: str,
        max_history: int,
        today: date | None = None,
    ) -> None:
        """Save user+assistant turns, prune old history, and increment daily count."""
        today_str = (today or date.today()).isoformat()
        with self._lock, self._conn:
            self._ensure_user_locked(user_id, today_str)
            self._conn.execute(
                "INSERT INTO messages (user_id, role, content) VALUES (?, 'user', ?)",
                (user_id, user_text),
            )
            self._conn.execute(
                "INSERT INTO messages (user_id, role, content) VALUES (?, 'assistant', ?)",
                (user_id, assistant_text),
            )
            self._conn.execute(
                "UPDATE users SET daily_count = daily_count + 1 WHERE user_id = ?",
                (user_id,),
            )
            # Keep only the latest `max_history` messages per user to control token usage.
            self._conn.execute(
                """
                DELETE FROM messages
                WHERE user_id = ?
                  AND id NOT IN (
                      SELECT id FROM messages
                      WHERE user_id = ?
                      ORDER BY id DESC
                      LIMIT ?
                  )
                """,
                (user_id, user_id, max_history),
            )

    def clear_history(self, user_id: int) -> None:
        """Delete all saved conversation history for a user."""
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM messages WHERE user_id = ?", (user_id,))

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._conn.close()
