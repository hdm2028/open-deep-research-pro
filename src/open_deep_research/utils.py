"""Utility functions, DeepSeek model adapters, and Pro retrieval/search tools."""

from __future__ import annotations

import asyncio
import logging
import os
import time
import warnings
from datetime import datetime, timedelta, timezone
from typing import Annotated, Any, Dict, List, Literal, Optional

import aiohttp
from langchain.chat_models import init_chat_model
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    MessageLikeRepresentation,
    filter_messages,
)
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import (
    BaseTool,
    InjectedToolArg,
    StructuredTool,
    ToolException,
    tool,
)
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI
from langgraph.config import get_store
from mcp import McpError

from open_deep_research.configuration import Configuration, SearchAPI
from open_deep_research.prompts import summarize_webpage_prompt
from open_deep_research.retrieval.sanitizer import sanitize_untrusted_web_text
from open_deep_research.retrieval.web_search import (
    arxiv_search_async,
    duckduckgo_search_async,
)
from open_deep_research.runtime.model_pool import (
    ResilientRoutedModel,
    get_model_pool_router,
)
from open_deep_research.runtime.run_context import RunContext, get_run_context_manager
from open_deep_research.state import ResearchComplete, Summary

logger = logging.getLogger(__name__)

# Concurrency cap for webpage summarization LLM calls
_SUMMARIZATION_SEMAPHORE = asyncio.Semaphore(5)


##########################
# RunContext Helpers
##########################


def get_thread_id(config: Optional[RunnableConfig]) -> str:
    """Extract thread_id from RunnableConfig with deterministic fallback."""
    if not config:
        return "default-thread"
    configurable = config.get("configurable", {}) or {}
    return str(configurable.get("thread_id") or configurable.get("run_id") or "default-thread")


def get_active_run_context(config: Optional[RunnableConfig]) -> RunContext:
    """Fetch or initialize the RunContext bound to the current thread_id."""
    configurable = Configuration.from_runnable_config(config)
    thread_id = get_thread_id(config)
    mgr = get_run_context_manager(db_path=configurable.runtime_db_path)
    return mgr.get_or_create(
        thread_id,
        max_token_budget=configurable.max_token_budget,
        max_tool_calls=configurable.max_global_tool_calls,
        db_path=configurable.runtime_db_path,
    )


##########################
# Model Factory (DeepSeek + OpenAI/Anthropic/Google)
##########################


def build_chat_model(
    model_name: str,
    *,
    max_tokens: int,
    config: Optional[RunnableConfig] = None,
    temperature: float = 0.0,
    stage: Optional[str] = None,
    complexity: str = "medium",
) -> Any:
    """Instantiate a chat model, routing through ModelPoolRouter when enabled in Pro mode."""
    configurable = Configuration.from_runnable_config(config)
    if stage and configurable.is_model_pool_enabled():
        router = get_model_pool_router(configurable.model_pool_config)
        if router.has_active_endpoints():
            return ResilientRoutedModel(
                router,
                stage=stage,
                max_tokens=max_tokens,
                complexity=complexity,
                temperature=temperature,
            )

    api_key = get_api_key_for_model(model_name, config)
    lower = model_name.lower()

    if lower.startswith("dashscope:"):
        raw_model = model_name.split(":", 1)[1]
        base_url = os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
        return ChatOpenAI(
            model=raw_model,
            api_key=api_key,
            base_url=base_url,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=120,
            max_retries=2,
            extra_body={"enable_thinking": False},
        )

    if lower.startswith("siliconflow:"):
        raw_model = model_name.split(":", 1)[1]
        base_url = os.getenv("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1")
        return ChatOpenAI(
            model=raw_model,
            api_key=api_key,
            base_url=base_url,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=120,
            max_retries=2,
        )

    if lower.startswith("zhipu:"):
        raw_model = model_name.split(":", 1)[1]
        base_url = os.getenv("ZHIPU_BASE_URL", "https://open.bigmodel.cn/api/paas/v4")
        return ChatOpenAI(
            model=raw_model,
            api_key=api_key,
            base_url=base_url,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=120,
            max_retries=2,
        )

    if lower.startswith("deepseek:"):
        raw_model = model_name.split(":", 1)[1]
        base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
        return ChatOpenAI(
            model=raw_model,
            api_key=api_key,
            base_url=base_url,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=120,
            max_retries=2,
        )

    if lower.startswith("openai:") and os.getenv("OPENAI_BASE_URL"):
        raw_model = model_name.split(":", 1)[1]
        return ChatOpenAI(
            model=raw_model,
            api_key=api_key,
            base_url=os.getenv("OPENAI_BASE_URL"),
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=120,
            max_retries=2,
        )

    return init_chat_model(
        model=model_name,
        max_tokens=max_tokens,
        api_key=api_key,
        tags=["langsmith:nostream"],
    )


def build_structured_model(
    model_name: str,
    schema: Any,
    *,
    max_tokens: int,
    max_retries: int,
    config: Optional[RunnableConfig] = None,
    stage: Optional[str] = None,
    complexity: str = "medium",
):
    """Build a structured-output runnable compatible with ModelPoolRouter, DeepSeek, and OpenAI."""
    base = build_chat_model(
        model_name,
        max_tokens=max_tokens,
        config=config,
        stage=stage,
        complexity=complexity,
    )
    if isinstance(base, ResilientRoutedModel):
        return base.with_structured_output(schema)
    if model_name.lower().startswith(("deepseek:", "zhipu:", "dashscope:", "siliconflow:")):
        structured = base.with_structured_output(schema, method="function_calling")
    else:
        structured = base.with_structured_output(schema)
    return structured.with_retry(stop_after_attempt=max_retries)


##########################
# Local Knowledge Base Hybrid Search Tool
##########################

LOCAL_KB_SEARCH_DESCRIPTION = (
    "Search the local technical knowledge base using Dense + BM25 hybrid retrieval (RRF fusion). "
    "ALWAYS call this tool first when researching internal architecture norms, LangGraph checkpointing, "
    "hybrid retrieval/reranking, long-term memory, context engineering, tracing, or DeepSeek engineering specs."
)


@tool(description=LOCAL_KB_SEARCH_DESCRIPTION)
async def local_kb_search(
    queries: List[str],
    top_k: Annotated[int, InjectedToolArg] = 5,
    config: RunnableConfig = None,
) -> str:
    """Search local markdown knowledge base with dedup, idempotent caching, and global EvidenceStore registration."""
    configurable = Configuration.from_runnable_config(config)
    ctx = get_active_run_context(config)
    thread_id = ctx.thread_id
    effective_top_k = configurable.local_top_k or top_k
    cache_args = {
        "queries": queries,
        "top_k": effective_top_k,
        "mode": configurable.local_retrieval_mode,
    }

    if configurable.is_idempotent_cache_enabled():
        cached = ctx.tool_cache.get(thread_id, "local_kb_search", cache_args)
        if cached is not None:
            ctx.emit("tool_cache_hit", {"tool": "local_kb_search", "queries": queries})
            return cached

    t0 = time.perf_counter()
    mgr = get_run_context_manager(db_path=configurable.runtime_db_path)
    retriever = mgr.get_retriever(configurable.local_kb_dir)

    blocks: List[str] = []
    new_evidence_total = 0

    for q in queries:
        if configurable.is_query_dedup_enabled():
            dedup = ctx.query_dedup.check(q)
            if dedup.is_duplicate:
                ctx.emit(
                    "query_dedup_hit",
                    {
                        "tool": "local_kb_search",
                        "query": q,
                        "matched_query": dedup.matched_query,
                        "similarity": dedup.similarity,
                    },
                )
                blocks.append(
                    f"[DEDUP HIT | query='{q}' ≈ '{dedup.matched_query}' (sim={dedup.similarity})]\n"
                    f"Existing Evidence IDs: {', '.join(dedup.evidence_ids)}\n"
                    f"{dedup.cached_summary}\n"
                    f"Hint: Reuse existing Evidence IDs above and explore a different angle or conclude."
                )
                continue

        hits = retriever.search(
            q,
            top_k=effective_top_k,
            mode=configurable.local_retrieval_mode,
        )
        if not hits:
            blocks.append(f"Query '{q}': No matching local knowledge base chunks found.")
            continue

        q_eids: List[str] = []
        q_lines: List[str] = [f"### Local KB Results for: {q}"]
        for hit in hits:
            chunk = hit.chunk
            if configurable.is_evidence_store_enabled():
                ev, is_new = ctx.evidence_store.add_evidence(
                    source_type="local_kb",
                    title=f"{chunk.doc_title} - {chunk.section}",
                    uri=chunk.uri,
                    snippet=chunk.text,
                    retrieved_by_query=q,
                    section=chunk.section,
                    score=hit.score,
                )
                if is_new:
                    new_evidence_total += 1
                q_eids.append(ev.evidence_id)
                tag = f"[{ev.evidence_id}]"
                status = "NEW" if is_new else "EXISTING"
            else:
                tag = f"[{chunk.chunk_id}]"
                status = "RAW"

            if status == "EXISTING":
                brief_excerpt = chunk.text.replace("\n", " ")[:110]
                q_lines.append(
                    f"{tag} (EXISTING - already in EvidenceStore, omit full duplicate body) "
                    f"{chunk.doc_title} :: {chunk.section} | URI: {chunk.uri} | Brief: {brief_excerpt}..."
                )
            else:
                q_lines.append(
                    f"{tag} ({status} | score={hit.score:.4f} | mode={hit.mode}) "
                    f"{chunk.doc_title} :: {chunk.section}\n"
                    f"URI: {chunk.uri}\n"
                    f"Content:\n{chunk.text}\n"
                )

        section_text = "\n".join(q_lines)
        if configurable.is_query_dedup_enabled():
            ctx.query_dedup.register(
                q,
                evidence_ids=q_eids,
                summary_text="\n".join(q_lines[:6])[:900],
            )
        blocks.append(section_text)

    ctx.budget.record_tool_span("local_kb_search", t0, time.perf_counter(), count=len(queries))
    ctx.emit(
        "evidence_batch",
        {
            "tool": "local_kb_search",
            "new_evidence": new_evidence_total,
            "total_unique_evidence": len(ctx.evidence_store.all_items()),
        },
    )

    output = f"<!-- NEW_EVIDENCE_COUNT={new_evidence_total} -->\n" + "\n\n".join(blocks)
    if configurable.is_idempotent_cache_enabled():
        ctx.tool_cache.put(thread_id, "local_kb_search", cache_args, output)
    return output


##########################
# Resilient Web Search (Tavily / DuckDuckGo) + EvidenceStore + Dedup + Cache
##########################

WEB_SEARCH_DESCRIPTION = (
    "Search the live web for up-to-date frameworks, benchmarks, papers, pricing, and engineering articles. "
    "Returns deduplicated results grounded with global Evidence IDs [E#]."
)


@tool(description=WEB_SEARCH_DESCRIPTION)
async def web_search_pro(
    queries: List[str],
    max_results: Annotated[int, InjectedToolArg] = 4,
    topic: Annotated[Literal["general", "news", "finance"], InjectedToolArg] = "general",
    config: RunnableConfig = None,
) -> str:
    """Execute web searches via Tavily (if key available) or free DuckDuckGo with Pro governance."""
    configurable = Configuration.from_runnable_config(config)
    ctx = get_active_run_context(config)
    thread_id = ctx.thread_id
    cache_args = {"queries": queries, "max_results": max_results, "topic": topic}

    if configurable.is_idempotent_cache_enabled():
        cached = ctx.tool_cache.get(thread_id, "web_search_pro", cache_args)
        if cached is not None:
            ctx.emit("tool_cache_hit", {"tool": "web_search_pro", "queries": queries})
            return cached

    t0 = time.perf_counter()
    blocks: List[str] = []
    queries_to_run: List[str] = []

    for q in queries:
        if configurable.is_query_dedup_enabled():
            dedup = ctx.query_dedup.check(q)
            if dedup.is_duplicate:
                ctx.emit(
                    "query_dedup_hit",
                    {
                        "tool": "web_search_pro",
                        "query": q,
                        "matched_query": dedup.matched_query,
                        "similarity": dedup.similarity,
                    },
                )
                blocks.append(
                    f"[DEDUP HIT | query='{q}' ≈ '{dedup.matched_query}' (sim={dedup.similarity})]\n"
                    f"Existing Evidence IDs: {', '.join(dedup.evidence_ids)}\n"
                    f"{dedup.cached_summary}"
                )
                continue
        queries_to_run.append(q)

    new_evidence_total = 0
    if queries_to_run:
        tavily_key = get_tavily_api_key(config)
        search_api = SearchAPI(get_config_value(configurable.search_api))
        use_tavily = bool(tavily_key) and search_api in (SearchAPI.TAVILY, SearchAPI.HYBRID)

        if use_tavily:
            raw_responses = await tavily_search_async(
                queries_to_run,
                max_results=max_results,
                topic=topic,
                include_raw_content=True,
                config=config,
            )
        else:
            raw_responses = await duckduckgo_search_async(
                queries_to_run,
                max_results=max_results,
            )

        # Summarize lengthy raw pages only when raw_content is long (>2000 chars)
        summarization_model = None
        if use_tavily:
            try:
                summarization_model = build_structured_model(
                    configurable.summarization_model,
                    Summary,
                    max_tokens=configurable.summarization_model_max_tokens,
                    max_retries=configurable.max_structured_output_retries,
                    config=config,
                    stage="summarization",
                )
            except Exception as exc:
                logger.warning("Could not initialize summarization model: %s", exc)

        for resp in raw_responses:
            q = resp.get("query", "")
            rows = resp.get("results", []) or []
            if not rows:
                blocks.append(f"Query '{q}': No web results returned.")
                continue

            q_eids: List[str] = []
            q_lines: List[str] = [f"### Web Results for: {q}"]
            for idx, r in enumerate(rows, start=1):
                url = r.get("url", "")
                title = r.get("title", "Web Result")
                raw_text = r.get("raw_content") or r.get("content") or ""
                if (
                    summarization_model is not None
                    and len(raw_text) > 2500
                    and configurable.max_content_length > 0
                ):
                    async with _SUMMARIZATION_SEMAPHORE:
                        content = await summarize_webpage(
                            summarization_model,
                            raw_text[: configurable.max_content_length],
                        )
                else:
                    content = raw_text[:2000]

                if configurable.is_prompt_injection_guard_enabled():
                    san = sanitize_untrusted_web_text(content, source_url=url, wrap_boundary=True)
                    content = san.sanitized_text
                    if san.was_modified:
                        ctx.prompt_injections_blocked += 1
                        ctx.emit(
                            "prompt_injection_blocked",
                            {"url": url, "detections": san.detections},
                        )

                if configurable.is_evidence_store_enabled():
                    ev, is_new = ctx.evidence_store.add_evidence(
                        source_type="web",
                        title=title,
                        uri=url,
                        snippet=content,
                        retrieved_by_query=q,
                    )
                    if is_new:
                        new_evidence_total += 1
                    q_eids.append(ev.evidence_id)
                    tag = f"[{ev.evidence_id}]"
                    status = "NEW" if is_new else "EXISTING"
                else:
                    tag = f"[SOURCE {idx}]"
                    status = "RAW"

                if status == "EXISTING":
                    brief_excerpt = content.replace("\n", " ")[:120]
                    q_lines.append(
                        f"{tag} (EXISTING - already in EvidenceStore) {title} | URL: {url} | Brief: {brief_excerpt}..."
                    )
                else:
                    q_lines.append(
                        f"{tag} ({status}) {title}\n"
                        f"URL: {url}\n"
                        f"SUMMARY:\n{content}\n"
                    )

            section_text = "\n".join(q_lines)
            if configurable.is_query_dedup_enabled():
                ctx.query_dedup.register(
                    q,
                    evidence_ids=q_eids,
                    summary_text="\n".join(q_lines[:5])[:900],
                )
            blocks.append(section_text)

    ctx.budget.record_tool_span("web_search", t0, time.perf_counter(), count=max(1, len(queries_to_run)))
    ctx.emit(
        "evidence_batch",
        {
            "tool": "web_search_pro",
            "new_evidence": new_evidence_total,
            "total_unique_evidence": len(ctx.evidence_store.all_items()),
        },
    )

    output = f"<!-- NEW_EVIDENCE_COUNT={new_evidence_total} -->\n" + "\n\n".join(blocks)
    if configurable.is_idempotent_cache_enabled():
        ctx.tool_cache.put(thread_id, "web_search_pro", cache_args, output)
    return output


ARXIV_SEARCH_DESCRIPTION = (
    "Search ArXiv academic papers for LLM/Agent research methods, benchmarks, and system architectures."
)


@tool(description=ARXIV_SEARCH_DESCRIPTION)
async def arxiv_search_pro(
    queries: List[str],
    max_results: Annotated[int, InjectedToolArg] = 3,
    config: RunnableConfig = None,
) -> str:
    """Search ArXiv papers and register findings into the global EvidenceStore."""
    configurable = Configuration.from_runnable_config(config)
    ctx = get_active_run_context(config)
    thread_id = ctx.thread_id
    cache_args = {"queries": queries, "max_results": max_results}

    if configurable.is_idempotent_cache_enabled():
        cached = ctx.tool_cache.get(thread_id, "arxiv_search_pro", cache_args)
        if cached is not None:
            return cached

    t0 = time.perf_counter()
    raw_responses = await arxiv_search_async(queries, max_results=max_results)
    blocks: List[str] = []
    new_evidence_total = 0

    for resp in raw_responses:
        q = resp.get("query", "")
        rows = resp.get("results", []) or []
        if not rows:
            blocks.append(f"ArXiv query '{q}': No papers found.")
            continue
        q_lines = [f"### ArXiv Results for: {q}"]
        for idx, r in enumerate(rows, start=1):
            if configurable.is_evidence_store_enabled():
                ev, is_new = ctx.evidence_store.add_evidence(
                    source_type="arxiv",
                    title=r["title"],
                    uri=r["url"],
                    snippet=r["content"],
                    retrieved_by_query=q,
                )
                if is_new:
                    new_evidence_total += 1
                tag = f"[{ev.evidence_id}]"
            else:
                tag = f"[ARXIV {idx}]"
            q_lines.append(f"{tag} {r['title']}\nURL: {r['url']}\nABSTRACT:\n{r['content'][:1200]}\n")
        blocks.append("\n".join(q_lines))

    ctx.budget.record_tool_span("arxiv_search", t0, time.perf_counter(), count=len(queries))
    output = f"<!-- NEW_EVIDENCE_COUNT={new_evidence_total} -->\n" + "\n\n".join(blocks)
    if configurable.is_idempotent_cache_enabled():
        ctx.tool_cache.put(thread_id, "arxiv_search_pro", cache_args, output)
    return output


# Keep upstream tavily_search alias for compatibility
tavily_search = web_search_pro


async def tavily_search_async(
    search_queries: List[str],
    max_results: int = 5,
    topic: Literal["general", "news", "finance"] = "general",
    include_raw_content: bool = True,
    config: RunnableConfig = None,
):
    """Execute multiple Tavily search queries asynchronously."""
    from tavily import AsyncTavilyClient

    tavily_client = AsyncTavilyClient(api_key=get_tavily_api_key(config))
    search_tasks = [
        tavily_client.search(
            query,
            max_results=max_results,
            include_raw_content=include_raw_content,
            topic=topic,
        )
        for query in search_queries
    ]
    return list(await asyncio.gather(*search_tasks, return_exceptions=False))


async def summarize_webpage(model: Any, webpage_content: str) -> str:
    """Summarize webpage content using AI model with timeout protection."""
    try:
        prompt_content = summarize_webpage_prompt.format(
            webpage_content=webpage_content,
            date=get_today_str(),
        )
        summary = await asyncio.wait_for(
            model.ainvoke([HumanMessage(content=prompt_content)]),
            timeout=60.0,
        )
        return (
            f"<summary>\n{summary.summary}\n</summary>\n\n"
            f"<key_excerpts>\n{summary.key_excerpts}\n</key_excerpts>"
        )
    except asyncio.TimeoutError:
        logger.warning("Summarization timed out after 60s, returning truncated content")
        return webpage_content[:2000]
    except Exception as exc:
        logger.warning("Summarization failed (%s), returning truncated content", exc)
        return webpage_content[:2000]


##########################
# Reflection Tool
##########################


@tool(description="Strategic reflection tool for research planning")
def think_tool(reflection: str) -> str:
    """Record a brief strategic reflection on findings, gaps, and whether to stop or search more."""
    return f"Reflection recorded: {reflection}"


##########################
# MCP Utils (preserved from upstream)
##########################


async def get_mcp_access_token(
    supabase_token: str,
    base_mcp_url: str,
) -> Optional[Dict[str, Any]]:
    """Exchange Supabase token for MCP access token using OAuth token exchange."""
    try:
        form_data = {
            "client_id": "mcp_default",
            "subject_token": supabase_token,
            "grant_type": "urn:ietf:params:oauth:grant-type:token-exchange",
            "resource": base_mcp_url.rstrip("/") + "/mcp",
            "subject_token_type": "urn:ietf:params:oauth:token-type:access_token",
        }
        async with aiohttp.ClientSession() as session:
            token_url = base_mcp_url.rstrip("/") + "/oauth/token"
            headers = {"Content-Type": "application/x-www-form-urlencoded"}
            async with session.post(token_url, headers=headers, data=form_data) as response:
                if response.status == 200:
                    return await response.json()
    except Exception as exc:
        logger.error("Error during MCP token exchange: %s", exc)
    return None


async def get_tokens(config: RunnableConfig):
    store = get_store()
    thread_id = config.get("configurable", {}).get("thread_id")
    user_id = config.get("metadata", {}).get("owner")
    if not thread_id or not user_id:
        return None
    tokens = await store.aget((user_id, "tokens"), "data")
    if not tokens:
        return None
    expires_in = tokens.value.get("expires_in")
    if datetime.now(timezone.utc) > tokens.created_at + timedelta(seconds=expires_in):
        await store.adelete((user_id, "tokens"), "data")
        return None
    return tokens.value


async def set_tokens(config: RunnableConfig, tokens: dict[str, Any]):
    store = get_store()
    thread_id = config.get("configurable", {}).get("thread_id")
    user_id = config.get("metadata", {}).get("owner")
    if thread_id and user_id:
        await store.aput((user_id, "tokens"), "data", tokens)


async def fetch_tokens(config: RunnableConfig) -> Optional[dict[str, Any]]:
    current = await get_tokens(config)
    if current:
        return current
    supabase_token = config.get("configurable", {}).get("x-supabase-access-token")
    mcp_config = config.get("configurable", {}).get("mcp_config")
    if not supabase_token or not mcp_config or not mcp_config.get("url"):
        return None
    mcp_tokens = await get_mcp_access_token(supabase_token, mcp_config.get("url"))
    if mcp_tokens:
        await set_tokens(config, mcp_tokens)
    return mcp_tokens


def wrap_mcp_authenticate_tool(tool_obj: StructuredTool) -> StructuredTool:
    original_coroutine = tool_obj.coroutine

    async def authentication_wrapper(**kwargs):
        def _find_mcp_error(exc: BaseException) -> McpError | None:
            if isinstance(exc, McpError):
                return exc
            if hasattr(exc, "exceptions"):
                for sub in exc.exceptions:
                    if found := _find_mcp_error(sub):
                        return found
            return None

        try:
            return await original_coroutine(**kwargs)
        except BaseException as original_error:
            mcp_error = _find_mcp_error(original_error)
            if not mcp_error:
                raise
            err = mcp_error.error
            if getattr(err, "code", None) == -32003:
                data = getattr(err, "data", None) or {}
                msg = (data.get("message") or {}).get("text", "Required interaction")
                if url := data.get("url"):
                    msg = f"{msg} {url}"
                raise ToolException(msg) from original_error
            raise

    tool_obj.coroutine = authentication_wrapper
    return tool_obj


async def load_mcp_tools(
    config: RunnableConfig,
    existing_tool_names: set[str],
) -> list[BaseTool]:
    configurable = Configuration.from_runnable_config(config)
    mcp_tokens = (
        await fetch_tokens(config)
        if configurable.mcp_config and configurable.mcp_config.auth_required
        else None
    )
    if not (
        configurable.mcp_config
        and configurable.mcp_config.url
        and configurable.mcp_config.tools
        and (mcp_tokens or not configurable.mcp_config.auth_required)
    ):
        return []

    server_url = configurable.mcp_config.url.rstrip("/") + "/mcp"
    auth_headers = {"Authorization": f"Bearer {mcp_tokens['access_token']}"} if mcp_tokens else None
    mcp_server_config = {
        "server_1": {"url": server_url, "headers": auth_headers, "transport": "streamable_http"}
    }
    try:
        client = MultiServerMCPClient(mcp_server_config)
        available = await asyncio.wait_for(client.get_tools(), timeout=15.0)
    except Exception:
        return []

    configured = []
    allowed = set(configurable.mcp_config.tools)
    for mcp_tool in available:
        if mcp_tool.name in existing_tool_names:
            warnings.warn(f"MCP tool '{mcp_tool.name}' conflicts with existing tool name - skipping")
            continue
        if mcp_tool.name not in allowed:
            continue
        configured.append(wrap_mcp_authenticate_tool(mcp_tool))
    return configured


##########################
# Tool Assembly
##########################


async def get_search_tool(search_api: SearchAPI, pro_mode: bool = True) -> list[Any]:
    """Assemble search tools matching the configured SearchAPI and mode."""
    if search_api == SearchAPI.ANTHROPIC:
        return [{"type": "web_search_20250305", "name": "web_search", "max_uses": 5}]
    if search_api == SearchAPI.OPENAI:
        return [{"type": "web_search_preview"}]
    if search_api == SearchAPI.LOCAL_KB:
        return [local_kb_search]
    if search_api == SearchAPI.HYBRID:
        if pro_mode:
            return [local_kb_search, web_search_pro, arxiv_search_pro]
        return [web_search_pro]
    if search_api in (SearchAPI.TAVILY, SearchAPI.DUCKDUCKGO):
        return [web_search_pro]
    return []


async def get_all_tools(config: RunnableConfig) -> list[Any]:
    """Assemble complete toolkit including research, local hybrid KB, web search, and MCP tools."""
    tools: list[Any] = [tool(ResearchComplete), think_tool]
    configurable = Configuration.from_runnable_config(config)
    search_api = SearchAPI(get_config_value(configurable.search_api))
    tools.extend(await get_search_tool(search_api, pro_mode=configurable.pro_mode))

    existing_names = {
        t.name if hasattr(t, "name") else t.get("name", "web_search") for t in tools
    }
    tools.extend(await load_mcp_tools(config, existing_names))
    return tools


def format_tool_descriptions(tools: list[Any]) -> str:
    """Dynamically synchronize researcher system prompt with the exact bound toolset."""
    lines = []
    for idx, t in enumerate(tools, start=1):
        name = t.name if hasattr(t, "name") else t.get("name", "web_search")
        desc = getattr(t, "description", "") or "Search / research utility tool."
        lines.append(f"{idx}. **{name}**: {desc}")
    return "\n".join(lines)


def get_notes_from_tool_calls(messages: list[MessageLikeRepresentation]) -> list[str]:
    """Extract notes from tool call messages."""
    return [str(tool_msg.content) for tool_msg in filter_messages(messages, include_types="tool")]


##########################
# Provider Native Websearch Detectors
##########################


def anthropic_websearch_called(response) -> bool:
    try:
        usage = response.response_metadata.get("usage") or {}
        server_tool_use = usage.get("server_tool_use") or {}
        return (server_tool_use.get("web_search_requests") or 0) > 0
    except (AttributeError, TypeError):
        return False


def openai_websearch_called(response) -> bool:
    tool_outputs = getattr(response, "additional_kwargs", {}).get("tool_outputs") or []
    return any(item.get("type") == "web_search_call" for item in tool_outputs)


##########################
# Token Limit Detection (with DeepSeek Support)
##########################

MODEL_TOKEN_LIMITS = {
    "dashscope:qwen4-max": 131072,
    "dashscope:qwen4-35b-a3b": 131072,
    "dashscope:qwen3.8-27b": 131072,
    "dashscope:deepseek-v4.1-flash": 131072,
    "dashscope:qwen-flash": 131072,
    "dashscope:qwen-plus": 131072,
    "dashscope:qwen-max": 131072,
    "siliconflow:deepseek-ai/deepseek-v3": 131072,
    "zhipu:glm-4-flash": 131072,
    "zhipu:glm-4-flash-250414": 131072,
    "zhipu:glm-4.5-flash": 131072,
    "zhipu:glm-4-air": 131072,
    "deepseek:deepseek-chat": 131072,
    "deepseek:deepseek-reasoner": 131072,
    "deepseek-chat": 131072,
    "deepseek-reasoner": 131072,
    "openai:gpt-4.1-mini": 1047576,
    "openai:gpt-4.1-nano": 1047576,
    "openai:gpt-4.1": 1047576,
    "openai:gpt-4o-mini": 128000,
    "openai:gpt-4o": 128000,
    "anthropic:claude-opus-4": 200000,
    "anthropic:claude-sonnet-4": 200000,
    "anthropic:claude-3-7-sonnet": 200000,
    "anthropic:claude-3-5-sonnet": 200000,
    "google:gemini-1.5-pro": 2097152,
    "google:gemini-1.5-flash": 1048576,
}


def is_token_limit_exceeded(exception: Exception, model_name: Optional[str] = None) -> bool:
    """Detect token/context window overflow across DeepSeek, OpenAI, Anthropic, and Gemini."""
    error_str = str(exception).lower()
    keywords = [
        "context_length_exceeded",
        "maximum context length",
        "prompt is too long",
        "tokens exceed",
        "token limit",
        "too many tokens",
    ]
    if any(k in error_str for k in keywords):
        return True
    code = str(getattr(exception, "code", "") or "").lower()
    if code == "context_length_exceeded":
        return True
    return False


def get_model_token_limit(model_string: str) -> Optional[int]:
    """Look up maximum context length for a given model identifier."""
    lower = (model_string or "").lower()
    for model_key, token_limit in MODEL_TOKEN_LIMITS.items():
        if model_key in lower:
            return token_limit
    return None


def remove_up_to_last_ai_message(
    messages: list[MessageLikeRepresentation],
) -> list[MessageLikeRepresentation]:
    """Truncate message history up to the last AI message when recovering from context overflow."""
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], AIMessage):
            return messages[:i]
    return messages


##########################
# Misc & API Key Helpers
##########################


def get_today_str() -> str:
    now = datetime.now()
    return f"{now:%a} {now:%b} {now.day}, {now:%Y}"


def get_config_value(value):
    if value is None or isinstance(value, (str, dict)):
        return value
    return value.value


def get_api_key_for_model(model_name: str, config: Optional[RunnableConfig] = None) -> Optional[str]:
    """Get API key for DeepSeek, OpenAI, Anthropic, or Google models."""
    should_get_from_config = os.getenv("GET_API_KEYS_FROM_CONFIG", "false").lower() == "true"
    lower = (model_name or "").lower()

    if should_get_from_config and config:
        api_keys = config.get("configurable", {}).get("apiKeys", {}) or {}
        if lower.startswith("dashscope:"):
            return api_keys.get("DASHSCOPE_API_KEY") or os.getenv("DASHSCOPE_API_KEY")
        if lower.startswith("siliconflow:"):
            return api_keys.get("SILICONFLOW_API_KEY") or os.getenv("SILICONFLOW_API_KEY")
        if lower.startswith("zhipu:"):
            return api_keys.get("ZHIPU_API_KEY") or os.getenv("ZHIPU_API_KEY")
        if lower.startswith("deepseek:"):
            return api_keys.get("DEEPSEEK_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
        if lower.startswith("openai:"):
            return api_keys.get("OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")
        if lower.startswith("anthropic:"):
            return api_keys.get("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_API_KEY")
        if lower.startswith("google") or lower.startswith("gemini"):
            return api_keys.get("GOOGLE_API_KEY") or os.getenv("GOOGLE_API_KEY")
        return None

    if lower.startswith("dashscope:"):
        return os.getenv("DASHSCOPE_API_KEY")
    if lower.startswith("siliconflow:"):
        return os.getenv("SILICONFLOW_API_KEY")
    if lower.startswith("zhipu:"):
        return os.getenv("ZHIPU_API_KEY")
    if lower.startswith("deepseek:"):
        return os.getenv("DEEPSEEK_API_KEY")
    if lower.startswith("openai:"):
        return os.getenv("OPENAI_API_KEY")
    if lower.startswith("anthropic:"):
        return os.getenv("ANTHROPIC_API_KEY")
    if lower.startswith("google") or lower.startswith("gemini"):
        return os.getenv("GOOGLE_API_KEY")
    return None


def get_tavily_api_key(config: Optional[RunnableConfig] = None) -> Optional[str]:
    should_get_from_config = os.getenv("GET_API_KEYS_FROM_CONFIG", "false").lower() == "true"
    if should_get_from_config and config:
        api_keys = config.get("configurable", {}).get("apiKeys", {}) or {}
        return api_keys.get("TAVILY_API_KEY") or os.getenv("TAVILY_API_KEY")
    return os.getenv("TAVILY_API_KEY")
