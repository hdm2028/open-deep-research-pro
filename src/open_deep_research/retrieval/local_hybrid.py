"""Local Knowledge Base Hybrid Retriever (Neural Dense + BM25 + RRF + Real Cross-Encoder Rerank).

Implements:
1. Header-aware Markdown chunking with contextual title/section prefixes.
2. Bilingual tokenization (Chinese unigram+bigram + English identifiers) for Okapi BM25.
3. Real Neural Dense retrieval backed by OpenAI-compatible Embeddings API (`BAAI/bge-m3` via
   SiliconFlow or `text-embedding-v4` via DashScope) with persistent SQLite vector caching
   (zero repeated embedding calls after initial indexing). Automatically falls back to a
   deterministic zero-dependency char-ngram TF-IDF dense proxy in offline / CI environments.
4. Reciprocal Rank Fusion (RRF: k=60, w_dense=0.6, w_bm25=0.4).
5. Real Cross-Encoder Reranking (`BAAI/bge-reranker-v2-m3` via SiliconFlow `/v1/rerank`,
   also cached in SQLite) plus per-document diversity capping (`max_per_doc`) for fair
   same-pool ablation experiments.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import sqlite3
import struct
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import httpx

logger = logging.getLogger(__name__)


def tokenize_bilingual(text: str) -> List[str]:
    """Tokenize mixed Chinese/English technical text for BM25 and lexical scoring."""
    text_lower = (text or "").lower()
    tokens: List[str] = []
    for m in re.finditer(r"[a-z0-9][a-z0-9_\-\.]*[a-z0-9]|[a-z0-9]", text_lower):
        tok = m.group(0)
        tokens.append(tok)
        if "_" in tok or "-" in tok:
            for part in re.split(r"[_\-\.]+", tok):
                if len(part) >= 2:
                    tokens.append(part)
    for span in re.findall(r"[\u4e00-\u9fff]+", text_lower):
        n = len(span)
        for i in range(n):
            tokens.append(span[i])
            if i + 1 < n:
                tokens.append(span[i : i + 2])
    return tokens


@dataclass
class KBChunk:
    """Single indexed chunk from the local markdown knowledge base."""

    chunk_id: str
    doc_name: str
    doc_title: str
    section: str
    uri: str
    text: str
    contextual_text: str


@dataclass
class RetrievalHit:
    """Ranked retrieval result from LocalHybridRetriever."""

    chunk: KBChunk
    score: float
    dense_rank: Optional[int] = None
    bm25_rank: Optional[int] = None
    rerank_score: Optional[float] = None
    mode: str = "hybrid"


def split_markdown_header_aware(
    doc_name: str,
    raw_text: str,
    target_chars: int = 520,
    overlap_chars: int = 70,
) -> List[KBChunk]:
    """Split a Markdown document by heading hierarchy while attaching contextual headers."""
    lines = raw_text.splitlines()
    doc_title = doc_name
    for line in lines:
        if line.startswith("# "):
            doc_title = line[2:].strip()
            break

    sections: List[Tuple[str, str]] = []
    current_heading = "Overview"
    buf: List[str] = []

    for line in lines:
        if re.match(r"^#{2,3}\s+", line):
            if buf:
                body = "\n".join(buf).strip()
                if body:
                    sections.append((current_heading, body))
                buf = []
            current_heading = re.sub(r"^#{2,3}\s+", "", line).strip()
        elif not line.startswith("# "):
            buf.append(line)
    if buf:
        body = "\n".join(buf).strip()
        if body:
            sections.append((current_heading, body))

    chunks: List[KBChunk] = []
    seq = 0
    for sec_title, sec_body in sections:
        if len(sec_body) <= target_chars:
            parts = [sec_body]
        else:
            parts = []
            start = 0
            while start < len(sec_body):
                end = min(len(sec_body), start + target_chars)
                if end < len(sec_body):
                    nl = sec_body.rfind("\n", start + int(target_chars * 0.5), end)
                    if nl != -1:
                        end = nl
                piece = sec_body[start:end].strip()
                if piece:
                    parts.append(piece)
                if end >= len(sec_body):
                    break
                start = max(end - overlap_chars, start + 1)

        for part in parts:
            seq += 1
            chunk_id = f"{doc_name}::c{seq}"
            uri = f"local://knowledge_base/{doc_name}#c{seq}"
            contextual = f"[{doc_title} | {sec_title}]\n{part}"
            chunks.append(
                KBChunk(
                    chunk_id=chunk_id,
                    doc_name=doc_name,
                    doc_title=doc_title,
                    section=sec_title,
                    uri=uri,
                    text=part,
                    contextual_text=contextual,
                )
            )
    return chunks


class _BM25Index:
    """Pure-Python Okapi BM25 index."""

    def __init__(self, tokenized_docs: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.corpus_size = len(tokenized_docs)
        self.doc_lens = [len(d) for d in tokenized_docs]
        self.avgdl = (sum(self.doc_lens) / self.corpus_size) if self.corpus_size else 1.0
        self.doc_freqs: List[Counter] = []
        df: Counter = Counter()
        for doc in tokenized_docs:
            tf = Counter(doc)
            self.doc_freqs.append(tf)
            for term in tf:
                df[term] += 1
        self.idf: Dict[str, float] = {
            term: math.log(1.0 + (self.corpus_size - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score(self, query_tokens: Sequence[str]) -> List[float]:
        scores = [0.0] * self.corpus_size
        q_counts = Counter(query_tokens)
        for idx in range(self.corpus_size):
            dl = self.doc_lens[idx]
            tf_map = self.doc_freqs[idx]
            s = 0.0
            for term, qf in q_counts.items():
                if term not in tf_map:
                    continue
                tf = tf_map[term]
                idf = self.idf.get(term, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                s += idf * (tf * (self.k1 + 1.0) / denom) * (1.0 + 0.1 * (qf - 1))
            scores[idx] = s
        return scores


class _CharNgramDenseIndex:
    """Offline fallback dense proxy using sublinear char 2-3gram + word TF-IDF cosine."""

    def __init__(self, texts: Sequence[str]) -> None:
        self.n_docs = len(texts)
        self.vectors: List[Dict[str, float]] = []
        self.norms: List[float] = []
        doc_features: List[Counter] = []
        df: Counter = Counter()

        for text in texts:
            feats = self._extract_features(text)
            doc_features.append(feats)
            for f in feats:
                df[f] += 1

        self.idf: Dict[str, float] = {
            f: math.log((self.n_docs + 1.0) / (freq + 1.0)) + 1.0
            for f, freq in df.items()
        }
        for feats in doc_features:
            vec: Dict[str, float] = {}
            norm_sq = 0.0
            for f, cnt in feats.items():
                w = (1.0 + math.log(cnt)) * self.idf.get(f, 1.0)
                vec[f] = w
                norm_sq += w * w
            self.vectors.append(vec)
            self.norms.append(math.sqrt(norm_sq) or 1.0)

    @staticmethod
    def _extract_features(text: str) -> Counter:
        cleaned = re.sub(r"\s+", " ", (text or "").lower().strip())
        feats: Counter = Counter()
        compact = re.sub(r"[^\w\u4e00-\u9fff]+", "", cleaned)
        for n in (2, 3):
            for i in range(max(0, len(compact) - n + 1)):
                feats[f"c{n}:{compact[i:i+n]}"] += 1
        for word in re.findall(r"[a-z0-9]{2,}", cleaned):
            feats[f"w:{word}"] += 2
        return feats

    def score(self, query: str) -> List[float]:
        q_feats = self._extract_features(query)
        q_vec: Dict[str, float] = {}
        q_norm_sq = 0.0
        for f, cnt in q_feats.items():
            if f not in self.idf:
                continue
            w = (1.0 + math.log(cnt)) * self.idf[f]
            q_vec[f] = w
            q_norm_sq += w * w
        q_norm = math.sqrt(q_norm_sq) or 1.0

        scores: List[float] = []
        for vec, d_norm in zip(self.vectors, self.norms):
            dot = 0.0
            for f, qw in q_vec.items():
                dw = vec.get(f)
                if dw:
                    dot += qw * dw
            scores.append(dot / (q_norm * d_norm))
        return scores


class _SQLiteVectorCache:
    """Compact float32 SQLite cache for neural embeddings and reranker scores."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(str(db_path)) as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS embedding_cache (
                    cache_key TEXT PRIMARY KEY,
                    model TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    vec_blob BLOB NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS rerank_cache (
                    cache_key TEXT PRIMARY KEY,
                    scores_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    @staticmethod
    def _key(model: str, text: str) -> str:
        return hashlib.sha256(f"{model}::{text}".encode("utf-8")).hexdigest()

    def get_vectors(self, model: str, texts: Sequence[str]) -> Dict[int, List[float]]:
        keys = [self._key(model, t) for t in texts]
        key_to_indices: Dict[str, List[int]] = {}
        for i, k in enumerate(keys):
            key_to_indices.setdefault(k, []).append(i)
        found: Dict[int, List[float]] = {}
        if not keys:
            return found
        with sqlite3.connect(str(self.db_path)) as conn:
            placeholders = ",".join("?" for _ in key_to_indices)
            rows = conn.execute(
                f"SELECT cache_key, dim, vec_blob FROM embedding_cache WHERE cache_key IN ({placeholders})",
                list(key_to_indices.keys()),
            ).fetchall()
        for k, dim, blob in rows:
            vec = list(struct.unpack(f"<{dim}f", blob))
            for idx in key_to_indices.get(k, []):
                found[idx] = vec
        return found

    def put_vectors(self, model: str, pairs: Sequence[Tuple[str, Sequence[float]]]) -> None:
        if not pairs:
            return
        with sqlite3.connect(str(self.db_path)) as conn:
            for text, vec in pairs:
                dim = len(vec)
                blob = struct.pack(f"<{dim}f", *[float(x) for x in vec])
                conn.execute(
                    "INSERT OR REPLACE INTO embedding_cache (cache_key, model, dim, vec_blob) VALUES (?, ?, ?, ?)",
                    (self._key(model, text), model, dim, blob),
                )
            conn.commit()

    def get_rerank(self, model: str, query: str, doc_ids: Sequence[str]) -> Optional[List[float]]:
        raw = f"{model}::{query}::{'|'.join(doc_ids)}"
        k = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        with sqlite3.connect(str(self.db_path)) as conn:
            row = conn.execute(
                "SELECT scores_json FROM rerank_cache WHERE cache_key = ?", (k,)
            ).fetchone()
        return json.loads(row[0]) if row else None

    def put_rerank(self, model: str, query: str, doc_ids: Sequence[str], scores: Sequence[float]) -> None:
        raw = f"{model}::{query}::{'|'.join(doc_ids)}"
        k = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO rerank_cache (cache_key, scores_json) VALUES (?, ?)",
                (k, json.dumps(list(scores))),
            )
            conn.commit()


class _NeuralEmbeddingBackend:
    """Real neural dense embedding & cross-encoder rerank client (SiliconFlow BGE-M3 + BGE-Reranker)."""

    def __init__(
        self,
        cache: _SQLiteVectorCache,
        *,
        embed_model: str = "BAAI/bge-m3",
        rerank_model: str = "BAAI/bge-reranker-v2-m3",
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> None:
        self.cache = cache
        self.embed_model = embed_model
        self.rerank_model = rerank_model
        self.base_url = (base_url or os.getenv("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1")).rstrip("/")
        self.api_key = (api_key or os.getenv("SILICONFLOW_API_KEY", "")).strip()

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def embed_texts(self, texts: Sequence[str], batch_size: int = 24) -> Optional[List[List[float]]]:
        if not texts:
            return []
        cached = self.cache.get_vectors(self.embed_model, texts)
        missing_indices = [i for i in range(len(texts)) if i not in cached]

        if missing_indices:
            if not self.api_key:
                return None
            new_pairs: List[Tuple[str, List[float]]] = []
            try:
                for start in range(0, len(missing_indices), batch_size):
                    batch_idx = missing_indices[start : start + batch_size]
                    batch_texts = [texts[i][:4000] for i in batch_idx]
                    resp = httpx.post(
                        f"{self.base_url}/embeddings",
                        headers={"Authorization": f"Bearer {self.api_key}"},
                        json={"model": self.embed_model, "input": batch_texts},
                        timeout=30.0,
                    )
                    resp.raise_for_status()
                    data = resp.json()["data"]
                    data.sort(key=lambda x: x.get("index", 0))
                    for idx_in_texts, row in zip(batch_idx, data):
                        vec = [float(v) for v in row["embedding"]]
                        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
                        norm_vec = [v / norm for v in vec]
                        cached[idx_in_texts] = norm_vec
                        new_pairs.append((texts[idx_in_texts], norm_vec))
                self.cache.put_vectors(self.embed_model, new_pairs)
            except Exception as exc:
                logger.warning("Neural embedding call failed (%s), falling back to offline dense proxy.", exc)
                return None

        return [cached[i] for i in range(len(texts))]

    def rerank(self, query: str, chunks: Sequence[KBChunk]) -> Optional[List[float]]:
        if not chunks:
            return []
        doc_ids = [c.chunk_id for c in chunks]
        cached = self.cache.get_rerank(self.rerank_model, query, doc_ids)
        if cached is not None and len(cached) == len(chunks):
            return cached
        if not self.api_key:
            return None
        try:
            resp = httpx.post(
                f"{self.base_url}/rerank",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self.rerank_model,
                    "query": query,
                    "documents": [c.contextual_text[:2000] for c in chunks],
                    "top_n": len(chunks),
                },
                timeout=30.0,
            )
            resp.raise_for_status()
            scores = [0.0] * len(chunks)
            for row in resp.json().get("results", []):
                scores[int(row["index"])] = float(row["relevance_score"])
            self.cache.put_rerank(self.rerank_model, query, doc_ids, scores)
            return scores
        except Exception as exc:
            logger.warning("Neural rerank call failed (%s), falling back to pairwise lexical rerank.", exc)
            return None


class LocalHybridRetriever:
    """Multi-mode local knowledge base retriever supporting fair same-pool ablation.

    Modes:
      - 'dense': Neural BGE-M3 dense cosine similarity (cached in SQLite; offline fallback if no key)
      - 'bm25': Okapi BM25 lexical retrieval
      - 'hybrid': RRF fusion of Dense + BM25 (k=60, w_dense=0.6, w_bm25=0.4)
      - 'hybrid_rerank': Fixed Top-20 hybrid candidate pool reranked by BGE-Reranker-v2-m3
      - 'hybrid_diverse': RRF + per-document cap (max_per_doc) protecting multi-evidence recall
      - 'hybrid_rerank_diverse': BGE-Reranker-v2-m3 + per-document cap (max_per_doc)
    """

    def __init__(
        self,
        kb_dir: str | Path,
        *,
        rrf_k: int = 60,
        w_dense: float = 0.6,
        w_bm25: float = 0.4,
        chunk_chars: int = 520,
        overlap_chars: int = 70,
        enable_neural_api: bool = True,
        embed_model: str = "BAAI/bge-m3",
        rerank_model: str = "BAAI/bge-reranker-v2-m3",
        cache_db_path: Optional[str | Path] = None,
    ) -> None:
        self.kb_dir = Path(kb_dir)
        self.rrf_k = rrf_k
        self.w_dense = w_dense
        self.w_bm25 = w_bm25
        self.chunks: List[KBChunk] = []
        self.dense_backend_name = "offline_tfidf_proxy"
        self.rerank_backend_name = "offline_pairwise_proxy"
        self._neural_embeddings: Optional[List[List[float]]] = None

        cache_path = Path(cache_db_path) if cache_db_path else (self.kb_dir / ".kb_vectors_cache.sqlite")
        self._cache = _SQLiteVectorCache(cache_path)
        self._neural = (
            _NeuralEmbeddingBackend(
                self._cache,
                embed_model=embed_model,
                rerank_model=rerank_model,
            )
            if enable_neural_api
            else None
        )

        self._load_and_index(chunk_chars=chunk_chars, overlap_chars=overlap_chars)

    def _load_and_index(self, *, chunk_chars: int, overlap_chars: int) -> None:
        if self.kb_dir.exists():
            for md_file in sorted(self.kb_dir.glob("*.md")):
                raw = md_file.read_text(encoding="utf-8")
                self.chunks.extend(
                    split_markdown_header_aware(
                        md_file.name,
                        raw,
                        target_chars=chunk_chars,
                        overlap_chars=overlap_chars,
                    )
                )

        tokenized = [tokenize_bilingual(c.contextual_text) for c in self.chunks]
        self._bm25 = _BM25Index(tokenized)
        self._dense_proxy = _CharNgramDenseIndex([c.contextual_text for c in self.chunks])

        if self._neural is not None and self.chunks:
            vecs = self._neural.embed_texts([c.contextual_text for c in self.chunks])
            if vecs is not None and len(vecs) == len(self.chunks):
                self._neural_embeddings = vecs
                self.dense_backend_name = f"neural:{self._neural.embed_model}"
                if self._neural.available:
                    self.rerank_backend_name = f"neural:{self._neural.rerank_model}"

    def _dense_scores(self, query: str) -> List[float]:
        if self._neural is not None and self._neural_embeddings is not None:
            q_vecs = self._neural.embed_texts([query])
            if q_vecs and len(q_vecs) == 1:
                qv = q_vecs[0]
                return [sum(a * b for a, b in zip(qv, dv)) for dv in self._neural_embeddings]
        return self._dense_proxy.score(query)

    @staticmethod
    def _pair_rerank_score(query: str, chunk: KBChunk) -> float:
        q_tokens = set(tokenize_bilingual(query))
        if not q_tokens:
            return 0.0
        body_tokens = set(tokenize_bilingual(chunk.text))
        header_tokens = set(tokenize_bilingual(f"{chunk.doc_title} {chunk.section}"))
        body_overlap = len(q_tokens & body_tokens) / len(q_tokens)
        header_overlap = len(q_tokens & header_tokens) / len(q_tokens)
        raw_tokens = tokenize_bilingual(chunk.text)
        density = sum(1 for t in raw_tokens if t in q_tokens) / max(1, len(raw_tokens))
        return 0.55 * body_overlap + 0.25 * header_overlap + 0.20 * min(1.0, density * 6.0)

    def _rerank_pool(
        self, query: str, pool_items: List[Tuple[int, float]]
    ) -> List[Tuple[int, float, float]]:
        pool_chunks = [self.chunks[idx] for idx, _ in pool_items]
        neural_scores = self._neural.rerank(query, pool_chunks) if self._neural is not None else None
        if neural_scores is not None and len(neural_scores) == len(pool_items):
            self.rerank_backend_name = f"neural:{self._neural.rerank_model}"
            return [
                (idx, rrf, sc)
                for (idx, rrf), sc in zip(pool_items, neural_scores)
            ]
        return [
            (idx, rrf, self._pair_rerank_score(query, self.chunks[idx]))
            for idx, rrf in pool_items
        ]

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        mode: str = "hybrid_diverse",
        candidate_pool: int = 20,
        max_per_doc: int = 2,
    ) -> List[RetrievalHit]:
        """Run retrieval in the specified mode and return ranked RetrievalHit objects."""
        if not self.chunks or not query.strip():
            return []

        dense_scores = self._dense_scores(query)
        bm25_scores = self._bm25.score(tokenize_bilingual(query))

        dense_order = sorted(range(len(self.chunks)), key=lambda i: dense_scores[i], reverse=True)
        bm25_order = sorted(range(len(self.chunks)), key=lambda i: bm25_scores[i], reverse=True)

        dense_rank_map = {idx: r + 1 for r, idx in enumerate(dense_order)}
        bm25_rank_map = {idx: r + 1 for r, idx in enumerate(bm25_order)}

        if mode == "dense":
            return [
                RetrievalHit(
                    chunk=self.chunks[i],
                    score=dense_scores[i],
                    dense_rank=dense_rank_map[i],
                    bm25_rank=bm25_rank_map[i],
                    mode="dense",
                )
                for i in dense_order[:top_k]
            ]

        if mode == "bm25":
            return [
                RetrievalHit(
                    chunk=self.chunks[i],
                    score=bm25_scores[i],
                    dense_rank=dense_rank_map[i],
                    bm25_rank=bm25_rank_map[i],
                    mode="bm25",
                )
                for i in bm25_order[:top_k]
            ]

        # Unified RRF candidate pool
        pool_indices = list(dict.fromkeys(dense_order[:candidate_pool] + bm25_order[:candidate_pool]))
        rrf_scored: List[Tuple[int, float]] = [
            (
                idx,
                self.w_dense / (self.rrf_k + dense_rank_map[idx])
                + self.w_bm25 / (self.rrf_k + bm25_rank_map[idx]),
            )
            for idx in pool_indices
        ]
        rrf_scored.sort(key=lambda x: x[1], reverse=True)

        if mode in ("hybrid_rerank", "hybrid_rerank_diverse"):
            reranked = self._rerank_pool(query, rrf_scored[:candidate_pool])
            reranked.sort(key=lambda x: x[2], reverse=True)
            if mode == "hybrid_rerank":
                return [
                    RetrievalHit(
                        chunk=self.chunks[idx],
                        score=rrf,
                        dense_rank=dense_rank_map[idx],
                        bm25_rank=bm25_rank_map[idx],
                        rerank_score=r_score,
                        mode=mode,
                    )
                    for idx, rrf, r_score in reranked[:top_k]
                ]
            # hybrid_rerank_diverse
            selected: List[RetrievalHit] = []
            doc_counts: Dict[str, int] = {}
            for idx, rrf, r_score in reranked:
                doc = self.chunks[idx].doc_name
                if doc_counts.get(doc, 0) >= max_per_doc:
                    continue
                doc_counts[doc] = doc_counts.get(doc, 0) + 1
                selected.append(
                    RetrievalHit(
                        chunk=self.chunks[idx],
                        score=rrf,
                        dense_rank=dense_rank_map[idx],
                        bm25_rank=bm25_rank_map[idx],
                        rerank_score=r_score,
                        mode=mode,
                    )
                )
                if len(selected) >= top_k:
                    break
            return selected

        if mode == "hybrid_diverse":
            selected = []
            doc_counts = {}
            for idx, rrf in rrf_scored:
                doc = self.chunks[idx].doc_name
                if doc_counts.get(doc, 0) >= max_per_doc:
                    continue
                doc_counts[doc] = doc_counts.get(doc, 0) + 1
                selected.append(
                    RetrievalHit(
                        chunk=self.chunks[idx],
                        score=rrf,
                        dense_rank=dense_rank_map[idx],
                        bm25_rank=bm25_rank_map[idx],
                        mode="hybrid_diverse",
                    )
                )
                if len(selected) >= top_k:
                    break
            return selected

        return [
            RetrievalHit(
                chunk=self.chunks[idx],
                score=rrf,
                dense_rank=dense_rank_map[idx],
                bm25_rank=bm25_rank_map[idx],
                mode="hybrid",
            )
            for idx, rrf in rrf_scored[:top_k]
        ]
