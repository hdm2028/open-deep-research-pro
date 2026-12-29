"""SQLite-backed idempotent tool execution cache for crash-safe checkpoint recovery."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional


def build_idempotency_key(thread_id: str, tool_name: str, args: Dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 idempotency key from thread_id, tool_name, and args."""
    canonical = json.dumps(args or {}, sort_keys=True, ensure_ascii=False, default=str)
    raw = f"{thread_id}::{tool_name}::{canonical}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class IdempotentToolCache:
    """Persists external read-only tool results by idempotency key in SQLite.

    When a LangGraph superstep crashes after calling an external search API but
    before persisting its checkpoint, replaying the node hits this cache with 100%
    fidelity and zero duplicate external API billing.
    """

    def __init__(self, db_path: str | Path = "./data/runtime.sqlite") -> None:
        self.db_path = str(db_path)
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        self._init_db()

    def _init_db(self) -> None:
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tool_idempotency_cache (
                    idem_key TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    args_json TEXT NOT NULL,
                    result_text TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def get(self, thread_id: str, tool_name: str, args: Dict[str, Any]) -> Optional[str]:
        """Look up a previously persisted tool output."""
        key = build_idempotency_key(thread_id, tool_name, args)
        with self._lock:
            with sqlite3.connect(self.db_path) as conn:
                row = conn.execute(
                    "SELECT result_text FROM tool_idempotency_cache WHERE idem_key = ?",
                    (key,),
                ).fetchone()
            if row is not None:
                self.hits += 1
                return str(row[0])
            self.misses += 1
            return None

    def put(self, thread_id: str, tool_name: str, args: Dict[str, Any], result_text: str) -> None:
        """Persist a tool output under its deterministic idempotency key."""
        key = build_idempotency_key(thread_id, tool_name, args)
        args_json = json.dumps(args or {}, sort_keys=True, ensure_ascii=False, default=str)
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO tool_idempotency_cache
                        (idem_key, thread_id, tool_name, args_json, result_text, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (key, thread_id, tool_name, args_json, result_text, now),
                )
                conn.commit()

    def stats(self) -> Dict[str, Any]:
        """Return cache hit/miss telemetry."""
        with self._lock:
            total = self.hits + self.misses
            return {
                "cache_hits": self.hits,
                "cache_misses": self.misses,
                "cache_hit_rate": round(self.hits / total, 4) if total else 0.0,
            }
