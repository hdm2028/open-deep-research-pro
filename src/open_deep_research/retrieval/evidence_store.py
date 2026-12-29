"""Global Evidence Store for deduplicated, immutable citation grounding."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

TRACKING_QUERY_PARAMS = {
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "spm",
    "ref",
    "fbclid",
    "gclid",
    "mc_cid",
    "mc_eid",
}


def normalize_url(uri: str) -> str:
    """Normalize web URLs or local KB URIs by removing tracking params and trailing slashes."""
    uri = (uri or "").strip()
    if not uri:
        return ""
    if uri.startswith("local://"):
        return uri.rstrip("/")
    parsed = urlparse(uri)
    if not parsed.scheme:
        return uri
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    path = re.sub(r"/+$", "", parsed.path or "") or "/"
    filtered_query = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if k.lower() not in TRACKING_QUERY_PARAMS
    ]
    filtered_query.sort()
    clean_query = urlencode(filtered_query)
    return urlunparse((scheme, netloc, path, "", clean_query, ""))


def compute_content_fingerprint(text: str) -> str:
    """Compute a normalized SHA-256 fingerprint for content deduplication."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip().lower())
    cleaned = re.sub(r"[^\w\u4e00-\u9fff ]+", "", cleaned)
    return hashlib.sha256(cleaned[:4000].encode("utf-8")).hexdigest()[:24]


@dataclass
class EvidenceItem:
    """Single canonical evidence entry stored in the global Evidence Store."""

    evidence_id: str
    source_type: str  # "local_kb" | "web" | "arxiv" | "mcp"
    title: str
    uri: str
    normalized_uri: str
    snippet: str
    content_hash: str
    retrieved_by_query: str
    section: str = ""
    score: float = 0.0
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> Dict[str, object]:
        """Serialize evidence item to a plain dictionary."""
        return asdict(self)


class EvidenceStore:
    """Thread-safe, per-run Single Source of Truth for all retrieved evidence.

    Deduplicates across parallel researchers using both normalized URI and content
    fingerprint, assigns immutable global IDs (E1, E2, ...), and optionally mirrors
    entries to SQLite for crash-safe checkpoint recovery.
    """

    def __init__(self, run_id: str, db_path: Optional[str] = None) -> None:
        """Initialize an EvidenceStore scoped to a single research run."""
        self.run_id = run_id
        self.db_path = db_path
        self._lock = threading.Lock()
        self._items: Dict[str, EvidenceItem] = {}
        self._uri_index: Dict[str, str] = {}
        self._hash_index: Dict[str, str] = {}
        self._counter = 0
        self.total_submitted = 0
        self.dedup_skipped = 0

        if self.db_path:
            self._init_db()
            self._load_from_db()

    def _init_db(self) -> None:
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS evidence_store (
                    run_id TEXT NOT NULL,
                    evidence_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    payload TEXT NOT NULL,
                    PRIMARY KEY (run_id, evidence_id)
                )
                """
            )
            conn.commit()

    def _load_from_db(self) -> None:
        if not self.db_path:
            return
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT seq, payload FROM evidence_store WHERE run_id = ? ORDER BY seq ASC",
                (self.run_id,),
            ).fetchall()
        for seq, payload in rows:
            data = json.loads(payload)
            item = EvidenceItem(**data)
            self._items[item.evidence_id] = item
            if item.normalized_uri:
                self._uri_index[item.normalized_uri] = item.evidence_id
            if item.content_hash:
                self._hash_index[item.content_hash] = item.evidence_id
            self._counter = max(self._counter, int(seq))

    def _persist_item(self, seq: int, item: EvidenceItem) -> None:
        if not self.db_path:
            return
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO evidence_store (run_id, evidence_id, seq, payload)
                VALUES (?, ?, ?, ?)
                """,
                (self.run_id, item.evidence_id, seq, json.dumps(item.to_dict(), ensure_ascii=False)),
            )
            conn.commit()

    def add_evidence(
        self,
        *,
        source_type: str,
        title: str,
        uri: str,
        snippet: str,
        retrieved_by_query: str,
        section: str = "",
        score: float = 0.0,
    ) -> Tuple[EvidenceItem, bool]:
        """Register evidence into the global store.

        Returns:
            Tuple of (EvidenceItem, is_new). If duplicate by normalized URI or
            content fingerprint, returns the existing immutable EvidenceItem with is_new=False.
        """
        norm_uri = normalize_url(uri)
        content_hash = compute_content_fingerprint(snippet)

        with self._lock:
            self.total_submitted += 1
            existing_id = self._uri_index.get(norm_uri) if norm_uri else None
            if not existing_id and len(snippet.strip()) >= 80:
                existing_id = self._hash_index.get(content_hash)

            if existing_id and existing_id in self._items:
                self.dedup_skipped += 1
                existing = self._items[existing_id]
                # Keep richer snippet if incoming snippet is significantly longer
                if len(snippet) > len(existing.snippet) + 120:
                    existing.snippet = snippet
                    self._persist_item(int(existing_id[1:]), existing)
                return existing, False

            self._counter += 1
            evidence_id = f"E{self._counter}"
            item = EvidenceItem(
                evidence_id=evidence_id,
                source_type=source_type,
                title=(title or "Untitled Source").strip(),
                uri=(uri or "").strip(),
                normalized_uri=norm_uri,
                snippet=(snippet or "").strip(),
                content_hash=content_hash,
                retrieved_by_query=retrieved_by_query,
                section=section,
                score=float(score),
            )
            self._items[evidence_id] = item
            if norm_uri:
                self._uri_index[norm_uri] = evidence_id
            if len(snippet.strip()) >= 80:
                self._hash_index[content_hash] = evidence_id
            self._persist_item(self._counter, item)
            return item, True

    def get(self, evidence_id: str) -> Optional[EvidenceItem]:
        """Look up an evidence item by its global ID (e.g. 'E1')."""
        with self._lock:
            return self._items.get(evidence_id.upper())

    def all_items(self) -> List[EvidenceItem]:
        """Return all stored evidence items in ascending ID order."""
        with self._lock:
            return list(self._items.values())

    def valid_ids(self) -> set[str]:
        """Return the set of all registered evidence IDs."""
        with self._lock:
            return set(self._items.keys())

    def valid_uris(self) -> set[str]:
        """Return the set of normalized URIs registered in the store."""
        with self._lock:
            return {item.normalized_uri for item in self._items.values() if item.normalized_uri}

    def render_registry_for_prompt(
        self,
        max_items: int = 60,
        max_snippet_chars: int = 240,
        compact: bool = True,
    ) -> str:
        """Render a deterministic evidence catalog for final report grounding.

        In compact mode (default), omits long excerpts to prevent double-feeding tokens
        when findings already contain distilled facts.
        """
        items = self.all_items()[:max_items]
        if not items:
            return "(No evidence collected in global Evidence Store.)"
        lines = ["<GlobalEvidenceCatalog>"]
        for item in items:
            section_part = f" | Section: {item.section}" if item.section else ""
            if compact:
                lines.append(
                    f"[{item.evidence_id}] ({item.source_type}) {item.title}{section_part} | URI: {item.uri}"
                )
            else:
                excerpt = re.sub(r"\s+", " ", item.snippet)[:max_snippet_chars]
                lines.append(
                    f"[{item.evidence_id}] ({item.source_type}) {item.title}{section_part} | URI: {item.uri}\n"
                    f"    Excerpt: {excerpt}"
                )
        lines.append("</GlobalEvidenceCatalog>")
        return "\n".join(lines)

    def render_sources_markdown(self, cited_ids: Optional[List[str]] = None) -> str:
        """Render a canonical markdown ### Sources section from the Evidence Store."""
        items = self.all_items()
        if cited_ids is not None:
            wanted = {eid.upper() for eid in cited_ids}
            items = [it for it in items if it.evidence_id in wanted]
        lines = ["### Sources"]
        for it in items:
            lines.append(f"- [{it.evidence_id}] {it.title}: {it.uri}")
        return "\n".join(lines)

    def stats(self) -> Dict[str, object]:
        """Return deduplication and coverage statistics for telemetry."""
        with self._lock:
            by_type: Dict[str, int] = {}
            for it in self._items.values():
                by_type[it.source_type] = by_type.get(it.source_type, 0) + 1
            return {
                "unique_evidence_count": len(self._items),
                "total_submitted": self.total_submitted,
                "dedup_skipped": self.dedup_skipped,
                "dedup_ratio": round(
                    self.dedup_skipped / self.total_submitted, 4
                )
                if self.total_submitted
                else 0.0,
                "by_source_type": by_type,
            }
