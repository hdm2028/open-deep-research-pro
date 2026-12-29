"""Cross-subagent semantic & lexical query deduplication registry."""

from __future__ import annotations

import math
import re
import threading
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

from open_deep_research.retrieval.local_hybrid import tokenize_bilingual


def canonicalize_query(query: str) -> str:
    """Normalize query text for exact canonical match."""
    cleaned = re.sub(r"[^\w\u4e00-\u9fff\s]+", " ", (query or "").lower())
    tokens = sorted(set(cleaned.split()))
    return " ".join(tokens)


def _char_ngram_cosine(q1: str, q2: str) -> float:
    def _vec(s: str) -> Counter:
        compact = re.sub(r"[^\w\u4e00-\u9fff]+", "", (s or "").lower())
        c: Counter = Counter()
        for n in (2, 3):
            for i in range(max(0, len(compact) - n + 1)):
                c[compact[i : i + n]] += 1
        return c

    v1, v2 = _vec(q1), _vec(q2)
    if not v1 or not v2:
        return 0.0
    dot = sum(v1[k] * v2[k] for k in v1.keys() & v2.keys())
    n1 = math.sqrt(sum(v * v for v in v1.values()))
    n2 = math.sqrt(sum(v * v for v in v2.values()))
    return dot / (n1 * n2) if (n1 and n2) else 0.0


def _token_jaccard(t1: Set[str], t2: Set[str]) -> float:
    if not t1 or not t2:
        return 0.0
    return len(t1 & t2) / len(t1 | t2)


@dataclass
class _RecordedQuery:
    query: str
    canonical: str
    tokens: Set[str]
    evidence_ids: List[str]
    summary_text: str


@dataclass
class DedupLookupResult:
    """Result of checking a candidate search query against previously run queries."""

    is_duplicate: bool
    matched_query: Optional[str] = None
    similarity: float = 0.0
    evidence_ids: List[str] = field(default_factory=list)
    cached_summary: str = ""


class QueryDedupRegistry:
    """Thread-safe cross-subagent query deduplication cache.

    Prevents parallel researchers from issuing redundant or near-duplicate queries
    against external search APIs or the local knowledge base.
    """

    def __init__(
        self,
        *,
        jaccard_threshold: float = 0.52,
        cosine_threshold: float = 0.70,
    ) -> None:
        self.jaccard_threshold = jaccard_threshold
        self.cosine_threshold = cosine_threshold
        self._lock = threading.Lock()
        self._records: List[_RecordedQuery] = []
        self._exact_map: Dict[str, _RecordedQuery] = {}
        self.total_queries = 0
        self.dedup_hits = 0

    def check(self, query: str) -> DedupLookupResult:
        """Check whether a query is an exact or near-duplicate of an already-executed query."""
        q = (query or "").strip()
        if not q:
            return DedupLookupResult(is_duplicate=False)
        canon = canonicalize_query(q)
        q_tokens = set(tokenize_bilingual(q))

        with self._lock:
            self.total_queries += 1
            if canon in self._exact_map:
                rec = self._exact_map[canon]
                self.dedup_hits += 1
                return DedupLookupResult(
                    is_duplicate=True,
                    matched_query=rec.query,
                    similarity=1.0,
                    evidence_ids=list(rec.evidence_ids),
                    cached_summary=rec.summary_text,
                )

            best_rec: Optional[_RecordedQuery] = None
            best_sim = 0.0
            for rec in self._records:
                jac = _token_jaccard(q_tokens, rec.tokens)
                cos = _char_ngram_cosine(q, rec.query)
                if jac >= self.jaccard_threshold or cos >= self.cosine_threshold:
                    sim = max(jac, cos)
                    if sim > best_sim:
                        best_sim = sim
                        best_rec = rec

            if best_rec is not None:
                self.dedup_hits += 1
                return DedupLookupResult(
                    is_duplicate=True,
                    matched_query=best_rec.query,
                    similarity=round(best_sim, 4),
                    evidence_ids=list(best_rec.evidence_ids),
                    cached_summary=best_rec.summary_text,
                )

        return DedupLookupResult(is_duplicate=False)

    def register(
        self,
        query: str,
        *,
        evidence_ids: List[str],
        summary_text: str,
    ) -> None:
        """Record an executed query and its retrieved evidence IDs for future dedup hits."""
        q = (query or "").strip()
        if not q:
            return
        canon = canonicalize_query(q)
        rec = _RecordedQuery(
            query=q,
            canonical=canon,
            tokens=set(tokenize_bilingual(q)),
            evidence_ids=list(evidence_ids),
            summary_text=summary_text,
        )
        with self._lock:
            self._exact_map[canon] = rec
            self._records.append(rec)

    def stats(self) -> Dict[str, object]:
        """Return query deduplication telemetry."""
        with self._lock:
            rate = (self.dedup_hits / self.total_queries) if self.total_queries else 0.0
            return {
                "total_queries": self.total_queries,
                "dedup_hits": self.dedup_hits,
                "unique_executed_queries": len(self._records),
                "duplicate_query_rate": round(rate, 4),
            }
