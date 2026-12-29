"""Same-pool retrieval ablation benchmark: Dense vs BM25 vs Hybrid(RRF) vs Hybrid+Rerank vs Hybrid+Diverse.

Evaluates on the 20 queries with ground-truth local KB documents in `eval/eval_dataset.json`,
measuring Single-Hit Recall@5, All-Evidence Recall@5 (multi-document satisfaction), MRR@5,
and average retrieval latency.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

from dotenv import load_dotenv

from open_deep_research.retrieval.local_hybrid import LocalHybridRetriever

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
DATASET_PATH = ROOT / "eval" / "eval_dataset.json"
KB_DIR = ROOT / "knowledge_base"
OUT_DIR = ROOT / "eval" / "results"


def run_ablation(top_k: int = 5, candidate_pool: int = 20) -> Dict[str, Any]:
    data = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    items = [it for it in data["items"] if it.get("must_cite_local_docs")]
    retriever = LocalHybridRetriever(KB_DIR)

    modes = ["dense", "bm25", "hybrid", "hybrid_rerank", "hybrid_diverse", "hybrid_rerank_diverse"]
    summary: Dict[str, Any] = {
        "num_queries": len(items),
        "num_chunks": len(retriever.chunks),
        "dense_backend": retriever.dense_backend_name,
        "rerank_backend": retriever.rerank_backend_name,
        "top_k": top_k,
        "candidate_pool": candidate_pool,
        "modes": {},
    }

    for mode in modes:
        any_hits = 0
        all_evidence_hits = 0
        doc_recalls: List[float] = []
        mrr_list: List[float] = []
        latencies_ms: List[float] = []

        for item in items:
            expected_docs = set(item["must_cite_local_docs"])
            t0 = time.perf_counter()
            hits = retriever.search(
                item["query"],
                top_k=top_k,
                mode=mode,
                candidate_pool=candidate_pool,
                max_per_doc=2,
            )
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            returned_docs = [h.chunk.doc_name for h in hits]
            returned_set = set(returned_docs)

            matched = expected_docs & returned_set
            if matched:
                any_hits += 1
            if expected_docs.issubset(returned_set):
                all_evidence_hits += 1
            doc_recalls.append(len(matched) / len(expected_docs))

            rr = 0.0
            for rank, doc_name in enumerate(returned_docs, start=1):
                if doc_name in expected_docs:
                    rr = 1.0 / rank
                    break
            mrr_list.append(rr)

        n = max(1, len(items))
        summary["modes"][mode] = {
            "hit_at_k": round(any_hits / n, 4),
            "all_evidence_recall": round(all_evidence_hits / n, 4),
            "avg_doc_recall": round(sum(doc_recalls) / n, 4),
            "mrr_at_k": round(sum(mrr_list) / n, 4),
            "avg_latency_ms": round(sum(latencies_ms) / n, 2),
            "all_evidence_count": f"{all_evidence_hits}/{len(items)}",
        }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "retrieval_ablation.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# Local KB Same-Pool Retrieval Ablation Report",
        "",
        f"- Queries with ground-truth local docs: **{len(items)}** (Chunks indexed: **{len(retriever.chunks)}**)",
        f"- Dense Backend: `{retriever.dense_backend_name}` | Rerank Backend: `{retriever.rerank_backend_name}`",
        f"- Protocol: Fixed candidate pool **Top-{candidate_pool}** -> unified **Top-{top_k}** evaluation",
        "",
        "| Mode | Hit@5 | All-Evidence Recall@5 | Avg Doc Recall@5 | MRR@5 | Avg Latency (ms) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for mode, m in summary["modes"].items():
        lines.append(
            f"| `{mode}` | {m['hit_at_k']:.1%} | **{m['all_evidence_recall']:.1%}** ({m['all_evidence_count']}) "
            f"| {m['avg_doc_recall']:.1%} | {m['mrr_at_k']:.4f} | {m['avg_latency_ms']:.2f} |"
        )
    md_text = "\n".join(lines) + "\n"
    (OUT_DIR / "retrieval_ablation.md").write_text(md_text, encoding="utf-8")
    print(md_text)
    return summary


if __name__ == "__main__":
    run_ablation()
