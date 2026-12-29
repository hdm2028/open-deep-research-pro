"""Free & resilient Web + ArXiv search adapters with rate limiting and backoff."""

from __future__ import annotations

import asyncio
import logging
import random
from typing import Any, Dict, List

logger = logging.getLogger(__name__)

# Global semaphore preventing 429 cascade across parallel sub-agents
_WEB_SEARCH_SEMAPHORE = asyncio.Semaphore(4)


async def duckduckgo_search_async(
    queries: List[str],
    max_results: int = 5,
    max_retries: int = 3,
) -> List[Dict[str, Any]]:
    """Run DuckDuckGo web search asynchronously with semaphore throttling and jittered backoff."""

    async def _single_query(q: str) -> Dict[str, Any]:
        for attempt in range(max_retries):
            try:
                async with _WEB_SEARCH_SEMAPHORE:
                    results = await asyncio.to_thread(_ddg_sync, q, max_results)
                return {"query": q, "results": results}
            except Exception as exc:
                if attempt + 1 >= max_retries:
                    logger.warning("DuckDuckGo search failed for '%s': %s", q, exc)
                    return {"query": q, "results": [], "error": str(exc)}
                delay = min(8.0, (1.0 * (2**attempt)) + random.uniform(0.1, 0.6))
                await asyncio.sleep(delay)
        return {"query": q, "results": []}

    return list(await asyncio.gather(*[_single_query(q) for q in queries]))


def _ddg_sync(query: str, max_results: int) -> List[Dict[str, Any]]:
    """Execute synchronous DDG query using ddgs / duckduckgo_search."""
    try:
        from ddgs import DDGS  # newer package name
    except ImportError:
        from duckduckgo_search import DDGS  # fallback to legacy name

    hits: List[Dict[str, Any]] = []
    with DDGS() as ddgs:
        for row in ddgs.text(query, max_results=max_results) or []:
            url = row.get("href") or row.get("url") or ""
            title = row.get("title") or "Web Result"
            body = row.get("body") or row.get("snippet") or ""
            if url:
                hits.append(
                    {
                        "title": title,
                        "url": url,
                        "content": body,
                        "raw_content": body,
                    }
                )
    return hits


async def arxiv_search_async(
    queries: List[str],
    max_results: int = 3,
) -> List[Dict[str, Any]]:
    """Search ArXiv papers asynchronously for technical/academic deep research queries."""

    def _run_one(q: str) -> Dict[str, Any]:
        try:
            import arxiv

            client = arxiv.Client()
            search = arxiv.Search(
                query=q,
                max_results=max_results,
                sort_by=arxiv.SortCriterion.Relevance,
            )
            hits: List[Dict[str, Any]] = []
            for paper in client.results(search):
                hits.append(
                    {
                        "title": paper.title,
                        "url": paper.entry_id,
                        "content": paper.summary.replace("\n", " ").strip(),
                        "raw_content": paper.summary.replace("\n", " ").strip(),
                    }
                )
            return {"query": q, "results": hits}
        except Exception as exc:
            logger.warning("ArXiv search failed for '%s': %s", q, exc)
            return {"query": q, "results": [], "error": str(exc)}

    async def _wrapped(q: str) -> Dict[str, Any]:
        async with _WEB_SEARCH_SEMAPHORE:
            return await asyncio.to_thread(_run_one, q)

    return list(await asyncio.gather(*[_wrapped(q) for q in queries]))
