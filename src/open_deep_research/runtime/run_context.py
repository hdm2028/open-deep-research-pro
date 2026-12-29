"""Per-run Runtime Context registry, persistent SSE event store, and fine-grained locks."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from open_deep_research.context.budget_controller import BudgetController
from open_deep_research.context.query_dedup import QueryDedupRegistry
from open_deep_research.retrieval.evidence_store import EvidenceStore
from open_deep_research.retrieval.local_hybrid import LocalHybridRetriever
from open_deep_research.runtime.idempotent_cache import IdempotentToolCache


class EventStreamStore:
    """SQLite-persisted monotonic SSE event log supporting Last-Event-ID seamless resume."""

    def __init__(self, db_path: str | Path = "./data/runtime.sqlite") -> None:
        self.db_path = str(db_path)
        self._lock = threading.Lock()
        self._subscribers: Dict[str, List[asyncio.Queue]] = {}
        self._init_db()

    def _init_db(self) -> None:
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS run_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS run_records (
                    thread_id TEXT PRIMARY KEY,
                    query TEXT NOT NULL,
                    status TEXT NOT NULL,
                    final_report TEXT,
                    citation_audit_json TEXT,
                    telemetry_json TEXT,
                    error TEXT,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def publish(self, thread_id: str, event_type: str, data: Dict[str, Any]) -> Dict[str, Any]:
        """Persist an SSE event and fan it out to any live subscribers."""
        now = datetime.now(timezone.utc).isoformat()
        payload_json = json.dumps(data, ensure_ascii=False, default=str)
        with self._lock:
            with sqlite3.connect(self.db_path) as conn:
                cur = conn.execute(
                    """
                    INSERT INTO run_events (thread_id, event_type, payload_json, created_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (thread_id, event_type, payload_json, now),
                )
                event_id = int(cur.lastrowid)
                conn.commit()
            event_obj = {
                "id": event_id,
                "event": event_type,
                "data": data,
                "timestamp": now,
            }
            queues = list(self._subscribers.get(thread_id, []))
        for q in queues:
            try:
                q.put_nowait(event_obj)
            except Exception:
                pass
        return event_obj

    def replay(self, thread_id: str, last_event_id: int = 0) -> List[Dict[str, Any]]:
        """Read all persisted events for a thread strictly after last_event_id."""
        with self._lock:
            with sqlite3.connect(self.db_path) as conn:
                rows = conn.execute(
                    """
                    SELECT event_id, event_type, payload_json, created_at
                    FROM run_events
                    WHERE thread_id = ? AND event_id > ?
                    ORDER BY event_id ASC
                    """,
                    (thread_id, int(last_event_id)),
                ).fetchall()
        return [
            {
                "id": int(r[0]),
                "event": str(r[1]),
                "data": json.loads(r[2]),
                "timestamp": str(r[3]),
            }
            for r in rows
        ]

    def subscribe(self, thread_id: str) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue()
        with self._lock:
            self._subscribers.setdefault(thread_id, []).append(q)
        return q

    def unsubscribe(self, thread_id: str, q: asyncio.Queue) -> None:
        with self._lock:
            subs = self._subscribers.get(thread_id, [])
            if q in subs:
                subs.remove(q)

    def upsert_run(
        self,
        thread_id: str,
        *,
        query: str,
        status: str,
        final_report: Optional[str] = None,
        citation_audit: Optional[Dict[str, Any]] = None,
        telemetry: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    """
                    INSERT INTO run_records (
                        thread_id, query, status, final_report,
                        citation_audit_json, telemetry_json, error, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(thread_id) DO UPDATE SET
                        status=excluded.status,
                        final_report=COALESCE(excluded.final_report, run_records.final_report),
                        citation_audit_json=COALESCE(excluded.citation_audit_json, run_records.citation_audit_json),
                        telemetry_json=COALESCE(excluded.telemetry_json, run_records.telemetry_json),
                        error=excluded.error,
                        updated_at=excluded.updated_at
                    """,
                    (
                        thread_id,
                        query,
                        status,
                        final_report,
                        json.dumps(citation_audit, ensure_ascii=False) if citation_audit is not None else None,
                        json.dumps(telemetry, ensure_ascii=False) if telemetry is not None else None,
                        error,
                        now,
                    ),
                )
                conn.commit()

    def get_run(self, thread_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            with sqlite3.connect(self.db_path) as conn:
                row = conn.execute(
                    """
                    SELECT thread_id, query, status, final_report,
                           citation_audit_json, telemetry_json, error, updated_at
                    FROM run_records WHERE thread_id = ?
                    """,
                    (thread_id,),
                ).fetchone()
        if not row:
            return None
        return {
            "thread_id": row[0],
            "query": row[1],
            "status": row[2],
            "final_report": row[3],
            "citation_audit": json.loads(row[4]) if row[4] else None,
            "telemetry": json.loads(row[5]) if row[5] else None,
            "error": row[6],
            "updated_at": row[7],
        }


@dataclass
class FineGrainedLocks:
    """Three-tier lock separation preventing coarse global locking during long I/O."""

    session_order_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    intervention_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    checkpoint_lock: asyncio.Lock = field(default_factory=asyncio.Lock)


@dataclass
class RunContext:
    """Aggregated per-run state shared cleanly across supervisor and parallel researchers."""

    thread_id: str
    evidence_store: EvidenceStore
    query_dedup: QueryDedupRegistry
    budget: BudgetController
    tool_cache: IdempotentToolCache
    events: EventStreamStore
    locks: FineGrainedLocks = field(default_factory=FineGrainedLocks)
    tool_hallucinations_caught: int = 0
    subagent_failures_isolated: int = 0
    citation_repairs_triggered: int = 0
    prompt_injections_blocked: int = 0
    last_citation_audit: Optional[Dict[str, Any]] = None

    def emit(self, event_type: str, data: Dict[str, Any]) -> None:
        self.events.publish(self.thread_id, event_type, data)

    def telemetry(self) -> Dict[str, Any]:
        return {
            "thread_id": self.thread_id,
            "evidence": self.evidence_store.stats(),
            "query_dedup": self.query_dedup.stats(),
            "budget": self.budget.summary(),
            "tool_cache": self.tool_cache.stats(),
            "tool_hallucinations_caught": self.tool_hallucinations_caught,
            "subagent_failures_isolated": self.subagent_failures_isolated,
            "citation_repairs_triggered": self.citation_repairs_triggered,
            "prompt_injections_blocked": self.prompt_injections_blocked,
            "citation_audit": self.last_citation_audit,
        }


class RunContextManager:
    """Process-wide manager for RunContext instances and shared LocalHybridRetriever."""

    def __init__(self, db_path: str | Path = "./data/runtime.sqlite") -> None:
        self.db_path = str(db_path)
        self._lock = threading.Lock()
        self._contexts: Dict[str, RunContext] = {}
        self._retrievers: Dict[str, LocalHybridRetriever] = {}
        self.tool_cache = IdempotentToolCache(self.db_path)
        self.events = EventStreamStore(self.db_path)

    def get_or_create(
        self,
        thread_id: str,
        *,
        max_token_budget: int = 80000,
        max_tool_calls: int = 24,
        db_path: Optional[str] = None,
        reset: bool = False,
    ) -> RunContext:
        target_db = db_path or self.db_path
        with self._lock:
            if not reset and thread_id in self._contexts:
                return self._contexts[thread_id]
            tool_cache = (
                self.tool_cache
                if target_db == self.db_path
                else IdempotentToolCache(target_db)
            )
            events = (
                self.events
                if target_db == self.db_path
                else EventStreamStore(target_db)
            )
            ctx = RunContext(
                thread_id=thread_id,
                evidence_store=EvidenceStore(run_id=thread_id, db_path=target_db),
                query_dedup=QueryDedupRegistry(),
                budget=BudgetController(
                    max_token_budget=max_token_budget,
                    max_tool_calls=max_tool_calls,
                ),
                tool_cache=tool_cache,
                events=events,
            )
            self._contexts[thread_id] = ctx
            return ctx

    def get_retriever(self, kb_dir: str | Path) -> LocalHybridRetriever:
        key = str(Path(kb_dir).resolve())
        with self._lock:
            if key not in self._retrievers:
                self._retrievers[key] = LocalHybridRetriever(key)
            return self._retrievers[key]

    def drop(self, thread_id: str) -> None:
        with self._lock:
            self._contexts.pop(thread_id, None)


_GLOBAL_MANAGER: Optional[RunContextManager] = None
_GLOBAL_LOCK = threading.Lock()


def get_run_context_manager(db_path: str | Path = "./data/runtime.sqlite") -> RunContextManager:
    """Return the singleton RunContextManager."""
    global _GLOBAL_MANAGER
    with _GLOBAL_LOCK:
        if _GLOBAL_MANAGER is None:
            _GLOBAL_MANAGER = RunContextManager(db_path=db_path)
        return _GLOBAL_MANAGER
