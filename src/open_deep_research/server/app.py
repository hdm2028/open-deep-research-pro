"""Production FastAPI + SSE server with SQLite Checkpointing, Last-Event-ID resume, and fine-grained locking."""

from __future__ import annotations

import asyncio
import json
import os
import re
import threading
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Optional

import aiosqlite
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command
from pydantic import BaseModel, Field

from open_deep_research.deep_researcher import build_deep_researcher_graph
from open_deep_research.runtime.model_pool import get_model_pool_router
from open_deep_research.runtime.run_context import get_run_context_manager

load_dotenv()

CHECKPOINT_DB = os.getenv("CHECKPOINT_DB_PATH", "./data/checkpoints.sqlite")
RUNTIME_DB = os.getenv("RUNTIME_DB_PATH", "./data/runtime.sqlite")
_PKG_EXAMPLES = Path(__file__).resolve().parents[3] / "examples"
EXAMPLES_DIR = _PKG_EXAMPLES if _PKG_EXAMPLES.exists() else (Path.cwd() / "examples")

_SHOWCASE_CATALOG = [
    {
        "slug": "kb-01",
        "file": "pro_showcase_kb-01.md",
        "title": "KB-01 · LangGraph Checkpointer 崩溃边界与幂等恢复",
        "badge": "46 引用 · 100% 合法",
    },
    {
        "slug": "kb-02",
        "file": "pro_showcase_kb-02.md",
        "title": "KB-02 · 多证据混合检索与 Cross-Encoder 退化分析",
        "badge": "58 引用 · 100% 合法",
    },
    {
        "slug": "hyb-01",
        "file": "pro_showcase_hyb-01.md",
        "title": "HYB-01 · LangGraph vs CrewAI vs AutoGen 持久化对比",
        "badge": "96 引用 · 28 来源",
    },
]


class _PublicGuard:
    """Optional access token & sliding-window IP / daily quota guard for public demos."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._day_key = ""
        self._daily_count = 0
        self._ip_hits: Dict[str, List[float]] = {}

    def reset(self) -> None:
        with self._lock:
            self._day_key = ""
            self._daily_count = 0
            self._ip_hits.clear()

    def check_token(self, provided: Optional[str]) -> None:
        expected = os.getenv("DEMO_ACCESS_TOKEN", "").strip()
        if expected and (provided or "").strip() != expected:
            raise HTTPException(
                status_code=401,
                detail="Invalid or missing demo access token (X-Demo-Token).",
            )

    def consume_quota(self, client_ip: str) -> None:
        max_daily = int(os.getenv("MAX_DAILY_RUNS", "50"))
        max_ip_hour = int(os.getenv("MAX_RUNS_PER_IP_PER_HOUR", "10"))
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        now = time.time()

        with self._lock:
            if self._day_key != today:
                self._day_key = today
                self._daily_count = 0
            if self._daily_count >= max_daily:
                raise HTTPException(
                    status_code=429,
                    detail=f"Daily demo quota reached ({max_daily} runs/day). Browse zero-cost showcase reports instead.",
                )

            hits = [ts for ts in self._ip_hits.get(client_ip, []) if now - ts < 3600.0]
            if len(hits) >= max_ip_hour:
                raise HTTPException(
                    status_code=429,
                    detail=f"Rate limit exceeded ({max_ip_hour} runs/hour per IP). Please retry later.",
                )
            hits.append(now)
            self._ip_hits[client_ip] = hits
            self._daily_count += 1

    def status(self) -> Dict[str, Any]:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self._lock:
            used = self._daily_count if self._day_key == today else 0
        return {
            "auth_required": bool(os.getenv("DEMO_ACCESS_TOKEN", "").strip()),
            "daily_used": used,
            "daily_limit": int(os.getenv("MAX_DAILY_RUNS", "50")),
            "per_ip_hourly_limit": int(os.getenv("MAX_RUNS_PER_IP_PER_HOUR", "10")),
        }


_PUBLIC_GUARD = _PublicGuard()

_APP_STATE: Dict[str, Any] = {
    "graph": None,
    "conn": None,
    "tasks": {},
}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    Path(CHECKPOINT_DB).parent.mkdir(parents=True, exist_ok=True)
    conn = await aiosqlite.connect(CHECKPOINT_DB)
    await conn.execute("PRAGMA journal_mode=WAL;")
    await conn.execute("PRAGMA busy_timeout=5000;")
    checkpointer = AsyncSqliteSaver(conn)
    await checkpointer.setup()
    _APP_STATE["conn"] = conn
    _APP_STATE["graph"] = build_deep_researcher_graph(checkpointer=checkpointer)
    try:
        yield
    finally:
        for task in list(_APP_STATE["tasks"].values()):
            if not task.done():
                task.cancel()
        await conn.close()


app = FastAPI(
    title="Open Deep Research Pro API",
    version="0.2.0",
    description="Multi-Agent Deep Research Engine with Hybrid KB, Evidence Store, Early Stopping, and SSE Resume.",
    lifespan=lifespan,
)


class ResearchRunRequest(BaseModel):
    query: str = Field(..., min_length=2, description="Research question or topic")
    thread_id: Optional[str] = Field(
        default=None,
        description="Idempotent thread identifier; pass an existing thread_id to resume after crash/disconnect.",
    )
    pro_mode: bool = Field(default=True, description="True for Pro engine, False for clean Baseline.")
    search_api: str = Field(default="hybrid", description="hybrid | local_kb | duckduckgo | tavily")
    max_token_budget: int = Field(default=45000, ge=2000, le=500000)
    require_plan_approval: bool = Field(
        default=False,
        description="Enable LangGraph HITL interrupt after research brief planning for human review.",
    )


class PlanApprovalRequest(BaseModel):
    approved: bool = Field(default=True)
    updated_brief: Optional[str] = Field(default=None)


class ResearchRunResponse(BaseModel):
    thread_id: str
    status: str
    stream_url: str
    report_url: str


async def _execute_research_task(req: ResearchRunRequest, thread_id: str) -> None:
    mgr = get_run_context_manager(db_path=RUNTIME_DB)
    ctx = mgr.get_or_create(
        thread_id,
        max_token_budget=req.max_token_budget,
        db_path=RUNTIME_DB,
    )

    # Acquire session order lock ONLY for sequencing messages on the same thread_id
    async with ctx.locks.session_order_lock:
        ctx.events.upsert_run(thread_id, query=req.query, status="running")
        ctx.emit("run_started", {"thread_id": thread_id, "pro_mode": req.pro_mode, "query": req.query})

        config = {
            "configurable": {
                "thread_id": thread_id,
                "pro_mode": req.pro_mode,
                "search_api": req.search_api,
                "max_token_budget": req.max_token_budget,
                "require_plan_approval": req.require_plan_approval,
                "runtime_db_path": RUNTIME_DB,
                "allow_clarification": False,
            }
        }
        graph = _APP_STATE["graph"]
        try:
            result = await graph.ainvoke(
                {"messages": [HumanMessage(content=req.query)]},
                config=config,
            )
            # Check if paused at LangGraph HITL interrupt
            snapshot = await graph.aget_state(config)
            if snapshot and getattr(snapshot, "next", None):
                ctx.events.upsert_run(
                    thread_id,
                    query=req.query,
                    status="awaiting_approval",
                    telemetry=ctx.telemetry(),
                )
                return

            ctx.events.upsert_run(
                thread_id,
                query=req.query,
                status="completed",
                final_report=result.get("final_report", ""),
                citation_audit=result.get("citation_audit"),
                telemetry=result.get("run_telemetry") or ctx.telemetry(),
            )
            ctx.emit("done", {"status": "completed", "thread_id": thread_id})
        except asyncio.CancelledError:
            ctx.events.upsert_run(thread_id, query=req.query, status="cancelled")
            ctx.emit("done", {"status": "cancelled", "thread_id": thread_id})
            raise
        except Exception as exc:
            ctx.events.upsert_run(
                thread_id,
                query=req.query,
                status="failed",
                telemetry=ctx.telemetry(),
                error=str(exc),
            )
            ctx.emit("error", {"error": str(exc)})
            ctx.emit("done", {"status": "failed", "thread_id": thread_id})


DASHBOARD_HTML_PATH = Path(__file__).resolve().parent / "dashboard.html"


@app.get("/", response_class=HTMLResponse)
async def serve_dashboard() -> HTMLResponse:
    """Serve zero-build interactive SSE Research & API Pool Console."""
    if not DASHBOARD_HTML_PATH.exists():
        return HTMLResponse("<h1>Open Deep Research Pro</h1><p>Dashboard missing.</p>")
    return HTMLResponse(DASHBOARD_HTML_PATH.read_text(encoding="utf-8"))


@app.get("/health")
async def health_check() -> Dict[str, Any]:
    return {"status": "ok", "service": "open-deep-research-pro", "version": "0.2.0"}


@app.get("/v1/config/public")
async def get_public_config() -> Dict[str, Any]:
    """Return public demo auth requirement and remaining quota status."""
    return _PUBLIC_GUARD.status()


@app.get("/v1/showcase")
async def list_showcase_reports() -> Dict[str, Any]:
    """List pre-generated showcase reports viewable at zero token cost."""
    items = []
    for entry in _SHOWCASE_CATALOG:
        p = EXAMPLES_DIR / entry["file"]
        if p.exists():
            items.append({**entry, "chars": len(p.read_text(encoding="utf-8"))})
    return {"items": items}


def _extract_showcase_sources(md_text: str) -> List[Dict[str, Any]]:
    """Parse ### Sources entries from a showcase markdown report for instant [E#] traceability."""
    items: List[Dict[str, Any]] = []
    pat = re.compile(r"^\s*[-*]\s*\[(E\d+)\]\s*(.+?)\s*[:：]\s*((?:https?://|local://)\S+)\s*$")
    for line in (md_text or "").splitlines():
        m = pat.match(line)
        if m:
            eid, title, uri = m.group(1), m.group(2).strip(), m.group(3).strip()
            src_type = "local_kb" if uri.startswith("local://") else ("arxiv" if "arxiv.org" in uri else "web")
            items.append(
                {
                    "evidence_id": eid,
                    "source_type": src_type,
                    "title": title,
                    "uri": uri,
                    "snippet": f"已通过程序化引用审计验证的权威来源（{src_type}）。点击实时研究可查看完整入池原文切片。",
                }
            )
    return items


@app.get("/v1/showcase/{slug}")
async def get_showcase_report(slug: str) -> Dict[str, Any]:
    """Fetch a pre-generated showcase report at zero token cost."""
    match = next((e for e in _SHOWCASE_CATALOG if e["slug"] == slug), None)
    if not match:
        raise HTTPException(status_code=404, detail=f"Showcase report '{slug}' not found")
    p = EXAMPLES_DIR / match["file"]
    if not p.exists():
        raise HTTPException(status_code=404, detail=f"Showcase file missing for '{slug}'")
    report_text = p.read_text(encoding="utf-8")
    return {
        "slug": slug,
        "title": match["title"],
        "badge": match["badge"],
        "report": report_text,
        "evidence": _extract_showcase_sources(report_text),
    }


@app.get("/v1/models/pool")
async def get_model_pool_status() -> Dict[str, Any]:
    """Inspect live multi-provider API pool health, circuit-breaker cooldowns, and RMB cost ledger."""
    return get_model_pool_router().telemetry()


@app.post("/v1/research/runs", response_model=ResearchRunResponse)
async def create_or_resume_run(
    req: ResearchRunRequest,
    request: Request,
    x_demo_token: Optional[str] = Header(default=None, alias="X-Demo-Token"),
) -> ResearchRunResponse:
    _PUBLIC_GUARD.check_token(x_demo_token)
    client_ip = (
        request.headers.get("x-forwarded-for", "").split(",")[0].strip()
        or (request.client.host if request.client else "unknown")
    )
    thread_id = req.thread_id or f"odr-{uuid.uuid4().hex[:12]}"
    mgr = get_run_context_manager(db_path=RUNTIME_DB)

    existing_task = _APP_STATE["tasks"].get(thread_id)
    if existing_task is not None and not existing_task.done():
        return ResearchRunResponse(
            thread_id=thread_id,
            status="running",
            stream_url=f"/v1/research/runs/{thread_id}/stream",
            report_url=f"/v1/research/runs/{thread_id}/report",
        )

    existing_record = mgr.events.get_run(thread_id)
    if existing_record and existing_record.get("status") == "completed":
        return ResearchRunResponse(
            thread_id=thread_id,
            status="completed",
            stream_url=f"/v1/research/runs/{thread_id}/stream",
            report_url=f"/v1/research/runs/{thread_id}/report",
        )

    _PUBLIC_GUARD.consume_quota(client_ip)
    mgr.events.upsert_run(thread_id, query=req.query, status="queued")
    task = asyncio.create_task(_execute_research_task(req, thread_id))
    _APP_STATE["tasks"][thread_id] = task

    return ResearchRunResponse(
        thread_id=thread_id,
        status="queued",
        stream_url=f"/v1/research/runs/{thread_id}/stream",
        report_url=f"/v1/research/runs/{thread_id}/report",
    )


@app.get("/v1/research/runs/{thread_id}/stream")
async def stream_run_events(
    thread_id: str,
    last_event_id_query: int = Query(default=0, alias="last_event_id"),
    last_event_id_header: Optional[str] = Header(default=None, alias="Last-Event-ID"),
) -> StreamingResponse:
    """SSE event stream supporting seamless Last-Event-ID reconnect & replay."""
    mgr = get_run_context_manager(db_path=RUNTIME_DB)
    record = mgr.events.get_run(thread_id)
    if not record:
        raise HTTPException(status_code=404, detail=f"Run '{thread_id}' not found")

    cursor = last_event_id_query
    if last_event_id_header and last_event_id_header.isdigit():
        cursor = max(cursor, int(last_event_id_header))

    async def _event_gen() -> AsyncGenerator[str, None]:
        queue = mgr.events.subscribe(thread_id)
        seen_id = cursor
        try:
            # Step 1: Replay persisted events strictly after cursor
            for ev in mgr.events.replay(thread_id, last_event_id=cursor):
                seen_id = max(seen_id, int(ev["id"]))
                yield _format_sse(ev)
                if ev["event"] == "done":
                    return

            # If already finished before subscription attached
            latest = mgr.events.get_run(thread_id)
            if latest and latest["status"] in ("completed", "failed", "cancelled"):
                return

            # Step 2: Stream live events until 'done'
            while True:
                try:
                    ev = await asyncio.wait_for(queue.get(), timeout=20.0)
                    if int(ev["id"]) <= seen_id:
                        continue
                    seen_id = int(ev["id"])
                    yield _format_sse(ev)
                    if ev["event"] == "done":
                        return
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
        finally:
            mgr.events.unsubscribe(thread_id, queue)

    return StreamingResponse(
        _event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/v1/research/runs/{thread_id}/report")
async def get_run_report(thread_id: str) -> Dict[str, Any]:
    mgr = get_run_context_manager(db_path=RUNTIME_DB)
    record = mgr.events.get_run(thread_id)
    if not record:
        raise HTTPException(status_code=404, detail=f"Run '{thread_id}' not found")
    return record


@app.get("/v1/research/runs/{thread_id}/evidence")
async def get_run_evidence(thread_id: str) -> Dict[str, Any]:
    """Return all deduplicated global EvidenceStore entries for interactive [E#] inspection."""
    mgr = get_run_context_manager(db_path=RUNTIME_DB)
    ctx = mgr.get_or_create(thread_id, db_path=RUNTIME_DB)
    return {
        "thread_id": thread_id,
        "stats": ctx.evidence_store.stats(),
        "items": [it.to_dict() for it in ctx.evidence_store.all_items()],
    }


async def _resume_after_approval(thread_id: str, req: PlanApprovalRequest) -> None:
    mgr = get_run_context_manager(db_path=RUNTIME_DB)
    ctx = mgr.get_or_create(thread_id, db_path=RUNTIME_DB)
    record = mgr.events.get_run(thread_id) or {"query": ""}
    config = {
        "configurable": {
            "thread_id": thread_id,
            "runtime_db_path": RUNTIME_DB,
            "pro_mode": True,
            "require_plan_approval": True,
            "allow_clarification": False,
        }
    }
    graph = _APP_STATE["graph"]
    async with ctx.locks.intervention_lock:
        ctx.events.upsert_run(thread_id, query=record["query"], status="running")
        ctx.emit("plan_approved", {"approved": req.approved})
        try:
            result = await graph.ainvoke(
                Command(resume={"approved": req.approved, "updated_brief": req.updated_brief}),
                config=config,
            )
            status = "completed" if req.approved else "cancelled"
            ctx.events.upsert_run(
                thread_id,
                query=record["query"],
                status=status,
                final_report=result.get("final_report", ""),
                citation_audit=result.get("citation_audit"),
                telemetry=result.get("run_telemetry") or ctx.telemetry(),
            )
            ctx.emit("done", {"status": status, "thread_id": thread_id})
        except Exception as exc:
            ctx.events.upsert_run(
                thread_id, query=record["query"], status="failed", error=str(exc)
            )
            ctx.emit("error", {"error": str(exc)})
            ctx.emit("done", {"status": "failed", "thread_id": thread_id})


@app.post("/v1/research/runs/{thread_id}/approve")
async def approve_research_plan_endpoint(
    thread_id: str,
    req: PlanApprovalRequest,
    x_demo_token: Optional[str] = Header(default=None, alias="X-Demo-Token"),
) -> Dict[str, Any]:
    """Resume a LangGraph HITL-paused research run after human approval or plan editing."""
    _PUBLIC_GUARD.check_token(x_demo_token)
    mgr = get_run_context_manager(db_path=RUNTIME_DB)
    record = mgr.events.get_run(thread_id)
    if not record:
        raise HTTPException(status_code=404, detail=f"Run '{thread_id}' not found")
    task = asyncio.create_task(_resume_after_approval(thread_id, req))
    _APP_STATE["tasks"][thread_id] = task
    return {"thread_id": thread_id, "status": "resuming", "approved": req.approved}


@app.post("/v1/research/runs/{thread_id}/cancel")
async def cancel_run(thread_id: str) -> Dict[str, Any]:
    mgr = get_run_context_manager(db_path=RUNTIME_DB)
    ctx = mgr.get_or_create(thread_id, db_path=RUNTIME_DB)
    async with ctx.locks.intervention_lock:
        task = _APP_STATE["tasks"].get(thread_id)
        if task and not task.done():
            task.cancel()
            return {"thread_id": thread_id, "status": "cancelling"}
    return {"thread_id": thread_id, "status": "not_running"}


def _format_sse(ev: Dict[str, Any]) -> str:
    payload = json.dumps(ev["data"], ensure_ascii=False, default=str)
    return f"id: {ev['id']}\nevent: {ev['event']}\ndata: {payload}\n\n"
