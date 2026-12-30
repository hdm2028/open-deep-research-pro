# Open Deep Research Pro

[![Live Demo](https://img.shields.io/badge/Live%20Demo-open--deep--research--pro.onrender.com-22c55e)](https://open-deep-research-pro.onrender.com)
[![CI](https://img.shields.io/badge/CI-Ruff%20%2B%2017%20Pytest-22c55e)](https://github.com/hdm2028/open-deep-research-pro/actions)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.x%20HITL%20%2B%20SQLite-4f8cff)]()
[![Retrieval](https://img.shields.io/badge/Retrieval-BGE--M3%20%2B%20BM25%20%2B%20Rerank-a855f7)]()

> **Online Interactive Console (Render)**: [https://open-deep-research-pro.onrender.com](https://open-deep-research-pro.onrender.com) — Open directly without a token: browse zero-cost showcase reports (`KB-01` / `KB-02` / `HYB-01`) with interactive `[E#]` citation inspection, or launch live multi-agent runs (protected by daily & per-IP rate limits).

> Production-hardened **Multi-Agent Long-Horizon Deep Research Engine** built on `langchain-ai/open_deep_research` — featuring **Neural Hybrid Retrieval (`BGE-M3` + BM25 + `BGE-Reranker-v2-m3`)**, **Global Evidence Store + Zero-Token Citation Audit**, **Context Governance & Early Stopping**, **Heterogeneous 3-Tier Multi-Provider API Pool**, **Prompt Injection Sanitization**, **LangGraph HITL Approval**, and a **Zero-Build Live SSE Web Console**.

---

## Architecture Overview

```mermaid
flowchart TD
    UI["Live SSE Web Console (GET /) / API Client"] -->|"POST /v1/research/runs · SSE Last-Event-ID · HITL /approve"| API["FastAPI + SSE Server (3-Tier Fine-Grained Locks)"]
    API -->|"AsyncSqliteSaver Checkpointer"| Graph["LangGraph Main Workflow"]
    Graph --> Brief["write_research_brief (Complexity Classifier)"]
    Brief --> HITL["approve_research_plan (Optional LangGraph HITL interrupt)"]
    HITL --> Sup["Supervisor Subgraph (Fault-Isolated Parallel Dispatch)"]

    Sup -->|"ConductResearch (Semaphore + Timeout)"| Sub1["Researcher Subagent 1"]
    Sup -->|"ConductResearch (Semaphore + Timeout)"| Sub2["Researcher Subagent N"]

    Sub1 & Sub2 --> Cache["SQLite Idempotent Tool Cache"]
    Cache --> Dedup["Cross-Subagent QueryDedupRegistry"]
    Dedup --> LocalKB["Local Hybrid KB (BGE-M3 + BM25 + RRF + Diversity Cap)"]
    Dedup --> Web["Web / ArXiv Search + Prompt Injection Sanitizer"]

    LocalKB & Web --> Store["Global Evidence Store (URL/Hash Dedup -> E1..En)"]
    Store --> Ctx["Observation Masking + BudgetController (Early Stop)"]
    Ctx -->|"Atomic Fact Sheet"| Sup

    Sup --> Writer["final_report_generation (Grounded in GlobalEvidenceCatalog)"]
    Writer --> Audit["Zero-Token Citation Audit + Single-Pass Auto-Repair"]
    Audit --> Out["Verified Markdown Report + Interactive [E#] Traceability"]

    Pool["ModelPoolRouter (fast / balanced / strong + enable_thinking + 402/429 Failover)"] -.-> Brief & Sup & Sub1 & Sub2 & Writer
```

---

## Core Engineering Enhancements Over Upstream (`v0.0.16`)

| # | Upstream Limitation | Pro Engineering Enhancement |
|---|---|---|
| 1 | Paid web search only; no private hybrid KB or neural reranking | Local **Neural `BAAI/bge-m3` + Bilingual BM25 + RRF + `BAAI/bge-reranker-v2-m3`** with persistent SQLite vector cache (auto-fallback offline for CI) + free **DuckDuckGo & ArXiv** |
| 2 | `supervisor_tools` had `if is_token_limit_exceeded(...) or True:` — one subagent error aborted all sibling findings | Replaced with `asyncio.gather(..., return_exceptions=True)` + per-subagent timeout isolation |
| 3 | `researcher_tools` indexed `tools_by_name[name]` directly — hallucinated tool names crashed with `KeyError` | Graceful `TOOL_UNAVAILABLE` structured fallback + **Mandatory Grounding Guardrail** (prevents fast models skipping retrieval) |
| 4 | Per-call URL dedup only; no global evidence registry, citation audit, or web prompt-injection defense | SQLite-persisted **Global Evidence Store** (`E1..En`), zero-token **Citation Audit + Auto-Repair**, and **Prompt Injection Sanitizer** (`<untrusted_web_data>` isolation) |
| 5 | Verbatim compression & fixed iteration cap cause $O(N^2)$ context bloat and redundant queries | **Observation Masking**, atomic fact-sheet compression, cross-subagent **QueryDedupRegistry**, compact duplicate pointers, and **BudgetController** (Information Gain Early Stopping) |
| 6 | No persistent checkpointer, HITL approval, tool replay cache, or resumable SSE server | **FastAPI + SSE** with `Last-Event-ID` replay, `AsyncSqliteSaver`, **LangGraph HITL `interrupt()`**, three-tier fine-grained locks, SQLite **IdempotentToolCache**, and **Live Web Console (`GET /`)** |
| 7 | Hardcoded single provider/key; 402/429 crashes entire run and simple tasks burn flagship tokens | **Heterogeneous 3-Tier Model Pool (`ModelPoolRouter`)**: routes `fast` / `balanced` / `strong` by stage & complexity, controls `enable_thinking`, auto-circuit-breaks on 402/429/`overdue-payment`, and exposes `GET /v1/models/pool` |

---

## Verified Experimental Benchmarks

### 1. Real Neural Same-Pool Retrieval Ablation (`BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3`, 20 Multi-Hop Queries, Top-20 Pool -> Top-5)
Reproduce: `.venv/bin/python eval/retrieval_ablation.py`

| Mode | Hit@5 | All-Evidence Recall@5 | Avg Doc Recall@5 | MRR@5 | Avg Latency (ms) |
|---|---:|---:|---:|---:|---:|
| `dense` (`BAAI/bge-m3`) | 95.0% | 50.0% (10/20) | 74.2% | 0.8917 | 350.96 (cold) |
| `bm25` (bilingual) | 100.0% | 65.0% (13/20) | 82.5% | 0.9250 | 2.81 |
| `hybrid` (RRF `k=60`) | 100.0% | 60.0% (12/20) | 81.7% | 0.9500 | 1.57 |
| `hybrid_rerank` (`BGE-Reranker-v2-m3`) | 100.0% | 65.0% (13/20) | 83.3% | **0.9667** | 526.63 (cold) |
| `hybrid_diverse` (RRF + `max_per_doc=2`) | 100.0% | **75.0%** (15/20) | 88.3% | 0.9500 | **3.06** |
| **`hybrid_rerank_diverse` (`BGE-Reranker` + `max_per_doc=2`)** | **100.0%** | **80.0%** (16/20) | **90.8%** | **0.9667** | 1.65 (cached) |

> **Key Engineering Finding**: Single-passage Cross-Encoder reranking maximizes top-1 precision (`MRR@5 = 0.9667`) but multiple chunks from the top document crowd out complementary sources (`All-Evidence Recall = 65%`, trailing `hybrid_diverse` at `75%` by `-10pp`). Combining neural reranking with per-document diversity capping (`hybrid_rerank_diverse`) reaches **`80.0%` All-Evidence Recall (+30pp over pure Dense)** and **`0.9667` MRR@5**.

---

### 2. End-to-End Apple-to-Apple Benchmarks (`Baseline` vs `Pro`)

#### (A) Bailian Next-Gen Flagship Comparison (6 Multi-Hop + Hybrid Queries: Single `qwen4-max` Baseline vs 3-Tier Heterogeneous Pool Pro)

| Metric | Baseline (`qwen4-max` Only) | Pro (3-Tier Pool + Full Governance) | Delta |
|---|---:|---:|---|
| **Overall Pass Rate** | 4/6 (66.7%) | **6/6 (100.0%)** | **+33.3pp** (`+2` Fail->Pass, `0` reg.) |
| **Hybrid (`local + web`) Pass Rate** | 1/3 (33.3%) | **3/3 (100.0%)** | **+66.7pp** |
| **Local Multi-Hop Avg Tokens / Latency** | 97,645 / 139.25s | **70,540 / 90.75s** | **-27.8% tokens / -34.8% latency** |
| **Overall Avg Latency** | 168.50s | **134.91s** | **-19.9%** |
| **Flagship Token Offload (`fast` + `balanced`)** | 0.0% (100% flagship) | **76.5% offloaded** (`28.1%` fast + `48.4%` balanced) | Paid-rate cost **-53.6%** (verified on `qwen-flash/plus/max`) |
| **Programmatic Citation Audit (396 `[E#]`, 142 unique)** | Ungrounded | **100.0% Valid / 0 Hallucinations** | Evidence dedup `43.2%`, 5 early stops |

> **Showcase Pro Reports Generated**:
> - [KB-01: LangGraph Checkpointer Crash Boundary & Idempotent Recovery](examples/pro_showcase_kb-01.md) (`4,619` chars, `46` inline `[E#]`, `100%` valid)
> - [KB-02: Multi-Evidence Hybrid Retrieval & Cross-Encoder Degradation](examples/pro_showcase_kb-02.md) (`5,267` chars, `58` inline `[E#]`, `100%` valid)
> - [HYB-01: LangGraph vs CrewAI vs AutoGen Persistence & Fault Tolerance](examples/pro_showcase_hyb-01.md) (`7,705` chars, `96` inline `[E#]`, `28` verified sources, `100%` valid)

#### (B) 15-Question Free-Tier Multi-Category Evaluation (`glm-4-flash-250414` Pool, 10 Local + 5 Hybrid)
* **Pass Rate**: `80.0% (12/15)` → **`93.3% (14/15)` (+13.3pp)**; **Hybrid Key-Point Coverage**: `56.7%` → **`90.0%` (+33.3pp)**
* **Evidence-Grounded Rate**: `60.0% (9/15)` → **`100.0% (15/15)` (+40.0pp)** via Mandatory Grounding Guardrail
* **Programmatic Citations**: `431` inline `[E#]` / `127` unique sources → **`100.0%` Valid / `0` Hallucinations** across **18 live 402/429 pool failovers**
* **Heavy Long-Form Stress Test (`DeepSeek-V3`)**: Avg tokens `388,612` → **`184,060` (-52.6%)**, latency `-12.4%`, evidence dedup `78.5%`

---

### 3. Production Reliability Verification
* **Crash-Recovery Drill** (`eval/crash_recovery_drill.py`): After simulated process kill & restart, **14/14** SQLite evidence entries restored cleanly; replayed search calls achieved **100% idempotent cache hit rate** (`1.93ms` vs `809.3ms` cold, **0 duplicate API calls**).
* **Live FastAPI + SSE Verification**: Disconnected intentionally at `Last-Event-ID=3` and reconnected receiving `#4 → #12` with **0 lost / 0 duplicate events**.

---

## Quick Start

### 1. Configure Multi-Provider API Pool
```bash
cp .env.example .env
# Fill any 1..N keys (DASHSCOPE_API_KEY / SILICONFLOW_API_KEY / ZHIPU_API_KEY / DEEPSEEK_API_KEY)
# Customize tier priorities, prices & enable_thinking flags in config/model_pool.yaml
```

### 2. Run Unit Tests (17/17), Retrieval Ablation & Crash-Recovery Drill
```bash
.venv/bin/pytest tests/test_pro_modules.py -v
.venv/bin/python eval/retrieval_ablation.py
.venv/bin/python eval/crash_recovery_drill.py
```

### 3. Launch Live SSE Web Console & Production API (Local / Docker / Cloud)
```bash
.venv/bin/uvicorn open_deep_research.server.app:app --host 0.0.0.0 --port 8000
# Open interactive console in browser: http://127.0.0.1:8000/
# Or run via Docker:
docker compose up --build
```

### 4. One-Click Public Cloud Deployment (Hugging Face Spaces / Render / Tunnel)
The `Dockerfile` automatically honors `$PORT` (`7860` on HF Spaces, `10000` on Render, `8000` locally) and includes public anti-abuse guards (`DEMO_ACCESS_TOKEN`, `MAX_DAILY_RUNS`, `MAX_RUNS_PER_IP_PER_HOUR`) plus zero-cost showcase browsing (`GET /v1/showcase`):
- **Render (Free Blueprint)**: Push to GitHub -> New Blueprint Instance -> auto-detects `render.yaml`, add your API keys (and optional `DEMO_ACCESS_TOKEN` if you want password protection) in Secret Env Vars.
- **Hugging Face Spaces (Free Docker Space)**: Create a Docker Space, push this repo, set `PORT=7860`, `DEMO_ACCESS_TOKEN`, and API keys in Space Secrets.
- **Instant Temporary Interview Link**: Run locally and expose via `cloudflared tunnel --url http://127.0.0.1:8000`.
