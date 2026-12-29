# Local KB Same-Pool Retrieval Ablation Report

- Queries with ground-truth local docs: **20** (Chunks indexed: **49**)
- Dense Backend: `neural:BAAI/bge-m3` | Rerank Backend: `neural:BAAI/bge-reranker-v2-m3`
- Protocol: Fixed candidate pool **Top-20** -> unified **Top-5** evaluation

| Mode | Hit@5 | All-Evidence Recall@5 | Avg Doc Recall@5 | MRR@5 | Avg Latency (ms) |
|---|---:|---:|---:|---:|---:|
| `dense` | 95.0% | **50.0%** (10/20) | 74.2% | 0.8917 | 350.96 |
| `bm25` | 100.0% | **65.0%** (13/20) | 82.5% | 0.9250 | 2.81 |
| `hybrid` | 100.0% | **60.0%** (12/20) | 81.7% | 0.9500 | 1.57 |
| `hybrid_rerank` | 100.0% | **65.0%** (13/20) | 83.3% | 0.9667 | 526.63 |
| `hybrid_diverse` | 100.0% | **75.0%** (15/20) | 88.3% | 0.9500 | 3.06 |
| `hybrid_rerank_diverse` | 100.0% | **80.0%** (16/20) | 90.8% | 0.9667 | 1.65 |
