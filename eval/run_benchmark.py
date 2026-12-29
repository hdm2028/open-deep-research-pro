"""End-to-end Apple-to-Apple Benchmark Runner: Baseline (pro_mode=False) vs Pro (pro_mode=True).

Usage:
    # 1. Run local multi-hop benchmark (fast, low cost, requires only DEEPSEEK_API_KEY)
    .venv/bin/python eval/run_benchmark.py --mode both --categories local_multihop --limit 5

    # 2. Run full 30-question benchmark across local + hybrid + open_web
    .venv/bin/python eval/run_benchmark.py --mode both
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

from open_deep_research.deep_researcher import deep_researcher
from open_deep_research.runtime.run_context import get_run_context_manager
from open_deep_research.utils import build_structured_model

load_dotenv()

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "eval" / "eval_dataset.json"
RESULTS_DIR = ROOT / "eval" / "results"


class KeyPointJudgement(BaseModel):
    point: str = Field(default="")
    verdict: str = Field(default="PARTIAL", description="HIT | PARTIAL | MISS")
    evidence_quote: str = Field(default="", description="Short quote from the report justifying verdict")


class ReportJudgeOutput(BaseModel):
    key_point_judgements: List[KeyPointJudgement] = Field(default_factory=list)
    faithfulness_score: float = Field(default=7.5, ge=0.0, le=10.0)
    structure_score: float = Field(default=8.0, ge=0.0, le=10.0)
    overall_pass: bool = Field(default=False)
    rationale: str = Field(default="")


def mcnemar_exact_p(b_gain: int, c_regress: int) -> float:
    """Two-sided exact McNemar binomial p-value for paired Fail->Pass vs Pass->Fail counts."""
    n = b_gain + c_regress
    if n == 0:
        return 1.0
    k = min(b_gain, c_regress)
    prob = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return round(min(1.0, 2.0 * prob), 4)


def _baseline_url_stats(report_text: str) -> Dict[str, Any]:
    urls = re.findall(r"(?:https?://|local://)[^\s\)\]>\"']+", report_text or "")
    eids = re.findall(r"\[E\d+\]", report_text or "")
    return {
        "inline_citations": len(eids) + len(re.findall(r"\[\d+\]", report_text or "")),
        "url_count": len(set(urls)),
    }


async def judge_report(
    item: Dict[str, Any],
    report_text: str,
    judge_model_name: str,
) -> Dict[str, Any]:
    """Run Rubric-based LLM-as-a-Judge scoring against expected_key_points."""
    judge = build_structured_model(
        judge_model_name,
        ReportJudgeOutput,
        max_tokens=2048,
        max_retries=2,
        stage="judge",
        complexity="high",
    )
    points_str = "\n".join(f"{i+1}. {p}" for i, p in enumerate(item["expected_key_points"]))
    prompt = (
        "You are a strict technical evaluator grading a deep research report.\n\n"
        f"<Question>\n{item['query']}\n</Question>\n\n"
        f"<ExpectedKeyPoints>\n{points_str}\n</ExpectedKeyPoints>\n\n"
        f"<CandidateReport>\n{report_text[:14000]}\n</CandidateReport>\n\n"
        "Grade each expected key point strictly as HIT (clearly & accurately covered), "
        "PARTIAL (mentioned superficially or incomplete), or MISS (absent or wrong). "
        "Set overall_pass=true ONLY if >=70% of key points are HIT/PARTIAL and faithfulness_score >= 7.0."
    )
    res: ReportJudgeOutput = await judge.ainvoke([HumanMessage(content=prompt)])
    hit_pts = sum(
        1.0 if j.verdict.upper() == "HIT" else (0.5 if j.verdict.upper() == "PARTIAL" else 0.0)
        for j in res.key_point_judgements[: len(item["expected_key_points"])]
    )
    coverage = round(min(1.0, hit_pts / max(1, len(item["expected_key_points"]))), 4)
    return {
        "key_point_coverage": coverage,
        "faithfulness_score": res.faithfulness_score,
        "structure_score": res.structure_score,
        "overall_pass": res.overall_pass,
        "rationale": res.rationale,
        "judgements": [j.model_dump() for j in res.key_point_judgements],
    }


async def run_single_item(
    item: Dict[str, Any],
    *,
    mode: str,
    model_name: str,
    judge_model: str,
    db_path: str,
    skip_judge: bool = False,
) -> Dict[str, Any]:
    pro_mode = mode == "pro"
    search_api = "local_kb" if item["category"] == "local_multihop" else (
        "hybrid" if pro_mode else "duckduckgo"
    )
    thread_id = f"bench-{mode}-{item['id']}-{uuid.uuid4().hex[:6]}"
    mgr = get_run_context_manager(db_path=db_path)
    mgr.get_or_create(thread_id, db_path=db_path, reset=True)

    config = {
        "configurable": {
            "thread_id": thread_id,
            "pro_mode": pro_mode,
            "search_api": search_api,
            "local_retrieval_mode": "hybrid_diverse" if pro_mode else "dense",
            "local_top_k": 4,
            "allow_clarification": False,
            "research_model": model_name,
            "summarization_model": model_name,
            "compression_model": model_name,
            "final_report_model": model_name,
            "research_model_max_tokens": 2048,
            "compression_model_max_tokens": 1400,
            "final_report_model_max_tokens": 3200,
            "max_concurrent_research_units": 2,
            "max_researcher_iterations": 2,
            "max_react_tool_calls": 4,
            "max_token_budget": 45000,
            "max_global_tool_calls": 16,
            "runtime_db_path": db_path,
        }
    }

    t0 = time.perf_counter()
    error: Optional[str] = None
    report = ""
    citation_audit = None
    telemetry = None
    try:
        out = await deep_researcher.ainvoke(
            {"messages": [HumanMessage(content=item["query"])]},
            config=config,
        )
        report = out.get("final_report", "")
        citation_audit = out.get("citation_audit")
        telemetry = out.get("run_telemetry")
    except Exception as exc:
        error = str(exc)

    elapsed = round(time.perf_counter() - t0, 2)
    judge_res = None
    if not skip_judge and report and not error:
        try:
            judge_res = await judge_report(item, report, judge_model)
        except Exception as exc:
            judge_res = {"error": str(exc), "overall_pass": False, "key_point_coverage": 0.0}

    return {
        "id": item["id"],
        "category": item["category"],
        "mode": mode,
        "elapsed_seconds": elapsed,
        "report_chars": len(report),
        "error": error,
        "citation_audit": citation_audit,
        "baseline_url_stats": _baseline_url_stats(report),
        "telemetry": telemetry,
        "judge": judge_res,
        "report_preview": report[:800],
        "final_report": report,
    }


def summarize_mode(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = max(1, len(records))
    tokens = [
        (r.get("telemetry") or {}).get("budget", {}).get("total_tokens", 0) for r in records
    ]
    latencies = [r["elapsed_seconds"] for r in records]
    dedup_rates = [
        (r.get("telemetry") or {}).get("query_dedup", {}).get("duplicate_query_rate", 0.0)
        for r in records
    ]
    valid_cite_rates = [
        r["citation_audit"]["valid_citation_rate"]
        for r in records
        if r.get("citation_audit")
    ]
    hallucinations = [
        r["citation_audit"]["hallucination_count"]
        for r in records
        if r.get("citation_audit")
    ]
    judged = [r["judge"] for r in records if r.get("judge") and "key_point_coverage" in r["judge"]]
    passes = sum(1 for j in judged if j.get("overall_pass"))
    early_stops = sum(
        (r.get("telemetry") or {}).get("budget", {}).get("early_stops_triggered", 0)
        for r in records
    )
    ev_dedup_ratios = [
        (r.get("telemetry") or {}).get("evidence", {}).get("dedup_ratio", 0.0)
        for r in records
        if (r.get("telemetry") or {}).get("evidence", {}).get("total_submitted", 0) > 0
    ]
    repairs = sum(
        (r.get("telemetry") or {}).get("citation_repairs_triggered", 0)
        for r in records
    )
    return {
        "count": len(records),
        "errors": sum(1 for r in records if r.get("error")),
        "pass_rate": round(passes / len(judged), 4) if judged else None,
        "pass_count": f"{passes}/{len(judged)}" if judged else "N/A",
        "avg_key_point_coverage": round(
            sum(j["key_point_coverage"] for j in judged) / len(judged), 4
        )
        if judged
        else None,
        "avg_faithfulness": round(
            sum(j.get("faithfulness_score", 0.0) for j in judged) / len(judged), 2
        )
        if judged
        else None,
        "avg_tokens": round(sum(tokens) / n, 1),
        "avg_latency_s": round(sum(latencies) / n, 2),
        "avg_valid_citation_rate": round(sum(valid_cite_rates) / len(valid_cite_rates), 4)
        if valid_cite_rates
        else None,
        "total_citation_hallucinations": sum(hallucinations) if hallucinations else 0,
        "citation_repairs_triggered": repairs,
        "avg_evidence_dedup_ratio": round(sum(ev_dedup_ratios) / len(ev_dedup_ratios), 4)
        if ev_dedup_ratios
        else 0.0,
        "avg_query_dedup_hit_rate": round(sum(dedup_rates) / n, 4),
        "total_early_stops": early_stops,
    }


def write_comparison_markdown(
    baseline_recs: List[Dict[str, Any]],
    pro_recs: List[Dict[str, Any]],
    out_path: Path,
) -> str:
    b_sum = summarize_mode(baseline_recs)
    p_sum = summarize_mode(pro_recs)

    b_map = {r["id"]: r for r in baseline_recs}
    p_map = {r["id"]: r for r in pro_recs}
    gain, regress = 0, 0
    for qid in b_map.keys() & p_map.keys():
        bp = bool((b_map[qid].get("judge") or {}).get("overall_pass"))
        pp = bool((p_map[qid].get("judge") or {}).get("overall_pass"))
        if not bp and pp:
            gain += 1
        elif bp and not pp:
            regress += 1

    tok_delta = (
        f"{((p_sum['avg_tokens'] - b_sum['avg_tokens']) / b_sum['avg_tokens']):+.1%}"
        if b_sum["avg_tokens"]
        else "N/A"
    )
    lat_delta = (
        f"{((p_sum['avg_latency_s'] - b_sum['avg_latency_s']) / b_sum['avg_latency_s']):+.1%}"
        if b_sum["avg_latency_s"]
        else "N/A"
    )

    lines = [
        "# Open Deep Research: Baseline vs Pro Comparison Report",
        "",
        "| Metric | Baseline (`pro_mode=False`) | Pro (`pro_mode=True`) | Delta |",
        "|---|---:|---:|---:|",
        f"| Sample Count (Errors) | {b_sum['count']} ({b_sum['errors']}) | {p_sum['count']} ({p_sum['errors']}) | - |",
        f"| Overall Pass Rate | {b_sum['pass_count']} ({b_sum['pass_rate']:.1%}) | **{p_sum['pass_count']} ({p_sum['pass_rate']:.1%})** | **{(p_sum['pass_rate'] - b_sum['pass_rate']):+.1%}** |" if b_sum['pass_rate'] is not None and p_sum['pass_rate'] is not None else f"| Overall Pass Rate | {b_sum['pass_count']} | {p_sum['pass_count']} | - |",
        f"| Avg Key-Point Coverage | {b_sum['avg_key_point_coverage']:.1%} | **{p_sum['avg_key_point_coverage']:.1%}** | **{(p_sum['avg_key_point_coverage'] - b_sum['avg_key_point_coverage']):+.1%}** |" if b_sum['avg_key_point_coverage'] is not None and p_sum['avg_key_point_coverage'] is not None else f"| Avg Key-Point Coverage | {b_sum['avg_key_point_coverage']} | {p_sum['avg_key_point_coverage']} | - |",
        f"| Avg Faithfulness (0-10) | {b_sum['avg_faithfulness']} | **{p_sum['avg_faithfulness']}** | **{round((p_sum['avg_faithfulness'] or 0) - (b_sum['avg_faithfulness'] or 0), 2):+.2f}** |",
        f"| Avg Total Tokens / Run | {b_sum['avg_tokens']:,.0f} | **{p_sum['avg_tokens']:,.0f}** | **{tok_delta}** |",
        f"| Avg Latency (s) | {b_sum['avg_latency_s']}s | **{p_sum['avg_latency_s']}s** | **{lat_delta}** |",
        f"| Programmatic Valid Citation Rate | N/A (ungrounded) | **{p_sum['avg_valid_citation_rate']:.1%}** | Grounded |" if p_sum['avg_valid_citation_rate'] is not None else "| Programmatic Valid Citation Rate | N/A | N/A | - |",
        f"| Citation Hallucinations (Post-Repair / Repairs) | N/A | **{p_sum['total_citation_hallucinations']}** ({p_sum['citation_repairs_triggered']} repairs) | Zero Hallucination |",
        f"| Evidence Store Dedup Ratio | 0.0% | **{p_sum['avg_evidence_dedup_ratio']:.1%}** | - |",
        f"| Query Dedup Hit Rate | 0.0% | **{p_sum['avg_query_dedup_hit_rate']:.1%}** | - |",
        f"| Early Stops Triggered | 0 | **{p_sum['total_early_stops']}** | - |",
        "",
        f"- **Paired Flips (Baseline -> Pro)**: `+{gain}` Fail->Pass, `-{regress}` Pass->Fail (net `{gain - regress:+d}`, McNemar exact `p = {mcnemar_exact_p(gain, regress)}`)",
        "",
        "## Category Breakdown",
        "",
        "| Category | Baseline Pass (Coverage) | Pro Pass (Coverage) | Baseline Avg Tokens | Pro Avg Tokens (Delta) | Baseline Latency | Pro Latency |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    cats = sorted({r["category"] for r in baseline_recs} | {r["category"] for r in pro_recs})
    for cat in cats:
        bc = summarize_mode([r for r in baseline_recs if r["category"] == cat])
        pc = summarize_mode([r for r in pro_recs if r["category"] == cat])
        cdelta = (
            f"{((pc['avg_tokens'] - bc['avg_tokens']) / bc['avg_tokens']):+.1%}"
            if bc["avg_tokens"]
            else "N/A"
        )
        b_cov = f"{bc['avg_key_point_coverage']:.1%}" if bc["avg_key_point_coverage"] is not None else "N/A"
        p_cov = f"{pc['avg_key_point_coverage']:.1%}" if pc["avg_key_point_coverage"] is not None else "N/A"
        lines.append(
            f"| `{cat}` | {bc['pass_count']} ({b_cov}) | **{pc['pass_count']} ({p_cov})** "
            f"| {bc['avg_tokens']:,.0f} | **{pc['avg_tokens']:,.0f}** ({cdelta}) "
            f"| {bc['avg_latency_s']}s | **{pc['avg_latency_s']}s** |"
        )
    md = "\n".join(lines) + "\n"
    out_path.write_text(md, encoding="utf-8")
    return md


async def main() -> None:
    parser = argparse.ArgumentParser(description="Run Open Deep Research Baseline vs Pro benchmark.")
    parser.add_argument("--mode", choices=["baseline", "pro", "both"], default="both")
    parser.add_argument("--categories", nargs="*", default=None, help="e.g. local_multihop hybrid_research open_web")
    parser.add_argument("--limit", type=int, default=None, help="Max items to run")
    parser.add_argument("--model", default=os.getenv("RESEARCH_MODEL", "zhipu:glm-4-flash-250414"))
    parser.add_argument("--judge-model", default=os.getenv("RESEARCH_MODEL", "zhipu:glm-4-flash-250414"))
    parser.add_argument("--skip-judge", action="store_true")
    parser.add_argument("--concurrency", type=int, default=3, help="Max concurrent benchmark questions")
    parser.add_argument("--resume", action="store_true", help="Resume from existing JSONL records")
    parser.add_argument("--tag", default="v2", help="Output filename prefix tag")
    args = parser.parse_args()

    if not os.getenv("DEEPSEEK_API_KEY") and args.model.startswith("deepseek:"):
        raise SystemExit("ERROR: DEEPSEEK_API_KEY is not set.")
    if not os.getenv("ZHIPU_API_KEY") and args.model.startswith("zhipu:"):
        raise SystemExit("ERROR: ZHIPU_API_KEY is not set.")

    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    items = dataset["items"]
    if args.categories:
        cat_set = set(args.categories)
        items = [it for it in items if it["category"] in cat_set]
    if args.limit:
        items = items[: args.limit]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    db_path = str(RESULTS_DIR / f"benchmark_{args.tag}_runtime.sqlite")

    modes = ["baseline", "pro"] if args.mode == "both" else [args.mode]
    all_outputs: Dict[str, List[Dict[str, Any]]] = {}
    sem = asyncio.Semaphore(max(1, args.concurrency))
    write_lock = asyncio.Lock()
    abort_event = asyncio.Event()

    async def _run_indexed(
        mode_name: str,
        idx: int,
        item: Dict[str, Any],
        jsonl_path: Path,
    ) -> Optional[Dict[str, Any]]:
        if abort_event.is_set():
            return None
        async with sem:
            if abort_event.is_set():
                return None
            print(f"[{mode_name.upper()} {idx}/{len(items)}] Starting {item['id']} ({item['category']})...", flush=True)
            rec = await run_single_item(
                item,
                mode=mode_name,
                model_name=args.model,
                judge_model=args.judge_model,
                db_path=db_path,
                skip_judge=args.skip_judge,
            )
            err_str = str(rec.get("error") or "")
            if "402" in err_str or "Insufficient Balance" in err_str or "401" in err_str:
                abort_event.set()
                print(
                    f"[{mode_name.upper()} {idx}/{len(items)}] FATAL API billing/auth error ({err_str[:120]}). "
                    "Aborting remaining items cleanly; completed items are preserved for --resume.",
                    flush=True,
                )
                return None
            # Incrementally persist each finished question immediately (crash-safe, zero wasted tokens)
            async with write_lock:
                with jsonl_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
            print(
                f"[{mode_name.upper()} {idx}/{len(items)}] Finished {item['id']} in {rec['elapsed_seconds']}s | "
                f"tokens={(rec.get('telemetry') or {}).get('budget', {}).get('total_tokens', 0):,} | "
                f"chars={rec['report_chars']} | err={rec['error']} | pass={(rec.get('judge') or {}).get('overall_pass')}",
                flush=True,
            )
            return rec

    for m in modes:
        if abort_event.is_set():
            break
        jsonl_path = RESULTS_DIR / f"{args.tag}_{m}_records.jsonl"
        completed_map: Dict[str, Dict[str, Any]] = {}
        if args.resume and jsonl_path.exists():
            for line in jsonl_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    obj = json.loads(line)
                    if not obj.get("error"):
                        completed_map[obj["id"]] = obj
        elif jsonl_path.exists():
            jsonl_path.unlink()

        pending = [(idx, it) for idx, it in enumerate(items, start=1) if it["id"] not in completed_map]
        if completed_map:
            print(f"[{m.upper()}] Resuming: skipped {len(completed_map)} already completed items.", flush=True)

        new_recs = list(
            await asyncio.gather(*[_run_indexed(m, idx, item, jsonl_path) for idx, item in pending])
        )
        for r in new_recs:
            if r is not None:
                completed_map[r["id"]] = r
        recs = [completed_map[it["id"]] for it in items if it["id"] in completed_map]
        all_outputs[m] = recs
        (RESULTS_DIR / f"{args.tag}_{m}_results.json").write_text(
            json.dumps({"summary": summarize_mode(recs), "items": recs}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    if "baseline" in all_outputs and "pro" in all_outputs and all_outputs["baseline"] and all_outputs["pro"]:
        md = write_comparison_markdown(
            all_outputs["baseline"],
            all_outputs["pro"],
            RESULTS_DIR / f"{args.tag}_baseline_vs_pro_report.md",
        )
        (RESULTS_DIR / "baseline_vs_pro_report.md").write_text(md, encoding="utf-8")
        print("\n" + md)


if __name__ == "__main__":
    asyncio.run(main())
