"""Heterogeneous Tiered Model Router & Resilient Multi-Provider API Pool.

Routes each Deep Research workflow stage to the optimal reasoning tier:
- `fast`     : webpage summarization, research note compression, lightweight helpers
- `balanced` : researcher tool-calling loops, planning, routine synthesis
- `strong`   : supervisor strategic planning, final report synthesis, citation repair, judge

Provides automatic circuit-breaking and failover across OpenAI-compatible providers:
- HTTP 402 / 401 -> marks endpoint EXHAUSTED (long cooldown) and fails over immediately
- HTTP 429 / 5xx / timeout -> exponential short cooldown + failover to next healthy endpoint
- Per-endpoint & per-tier token + RMB cost accounting
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml
from langchain_openai import ChatOpenAI

logger = logging.getLogger(__name__)

# Stage -> default reasoning tier mapping (cost-aware: keep flagship models strictly for high-leverage steps)
STAGE_DEFAULT_TIER: Dict[str, str] = {
    "summarization": "fast",
    "compression": "fast",
    "clarify": "fast",
    "planning": "balanced",
    "researcher": "balanced",
    "supervisor": "balanced",
    "final_report": "strong",
    "citation_repair": "balanced",
    "judge": "balanced",
}

# Graceful cross-tier fallback order when all endpoints in target tier are unavailable
TIER_FALLBACK_ORDER: Dict[str, List[str]] = {
    "fast": ["fast", "balanced", "strong"],
    "balanced": ["balanced", "fast", "strong"],
    "strong": ["strong", "balanced", "fast"],
}


def assess_query_complexity(query: str) -> str:
    """Heuristically classify research query complexity into low / medium / high.

    Used for adaptive tier routing so simple queries avoid paying flagship-tier costs.
    """
    q = (query or "").strip()
    if not q:
        return "medium"
    score = 0
    has_cjk = bool(re.search(r"[\u4e00-\u9fff]", q))
    if len(q) >= (45 if has_cjk else 90):
        score += 1
    if len(q) >= (90 if has_cjk else 180):
        score += 1
    # Multi-hop / comparative / synthesis signals
    complex_markers = [
        "对比", "比较", "综合", "架构", "权衡", "消融", "根因", "方案", "结合", "同时", "选型",
        "compare", "trade-off", "architecture", "benchmark", "synthesis", "multi-hop", "vs",
    ]
    hits = sum(1 for m in complex_markers if m in q.lower())
    if hits >= 2:
        score += 1
    if hits >= 4:
        score += 1
    # Multiple sub-questions or multi-entity clauses
    if q.count("？") + q.count("?") >= 2 or len(re.findall(r"[、，,]", q)) >= 2:
        score += 1

    if score <= 1:
        return "low"
    if score >= 3:
        return "high"
    return "medium"


def resolve_tier_for_stage(stage: str, complexity: str = "medium") -> str:
    """Resolve effective reasoning tier combining stage role and task complexity."""
    base_tier = STAGE_DEFAULT_TIER.get(stage, "balanced")
    if complexity == "low" and stage == "final_report":
        return "balanced"
    if complexity == "high" and stage in ("supervisor", "judge"):
        return "strong"
    return base_tier


@dataclass
class ProviderEndpoint:
    """Configuration for a single OpenAI-compatible model endpoint inside the API pool."""

    name: str
    provider: str
    model: str
    base_url: str
    api_key_env: str
    tier: str = "balanced"  # fast | balanced | strong
    priority: int = 10  # lower number = higher priority
    enabled: bool = True
    input_price_rmb_1m: float = 2.0
    output_price_rmb_1m: float = 8.0
    structured_method: str = "function_calling"  # function_calling | json_mode | default
    enable_thinking: Optional[bool] = None
    timeout_s: float = 120.0
    api_key_literal: Optional[str] = None

    def resolve_api_key(self) -> Optional[str]:
        if self.api_key_literal:
            return self.api_key_literal
        if self.api_key_env == "NONE" or self.provider.lower() == "ollama":
            return "ollama-local"
        val = os.getenv(self.api_key_env, "").strip()
        return val or None


@dataclass
class EndpointHealth:
    """Live health, circuit-breaker cooldown, and cost ledger for a single endpoint."""

    status: str = "HEALTHY"  # HEALTHY | COOLDOWN | EXHAUSTED | NO_KEY
    cooldown_until: float = 0.0
    consecutive_failures: int = 0
    total_calls: int = 0
    total_errors: int = 0
    failovers_from: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_rmb: float = 0.0
    last_error: str = ""


def _classify_error(exc: Exception) -> str:
    """Classify provider exception into billing/auth exhaustion vs transient rate/network error."""
    msg = str(exc).lower()
    status_code = getattr(exc, "status_code", None)
    if status_code in (401, 402, 403) or any(
        k in msg
        for k in (
            "402",
            "insufficient balance",
            "insufficient_quota",
            "quota exceeded",
            "overdue-payment",
            "arrearage",
            "account is in good standing",
            "401",
            "invalid api key",
            "authentication",
            "account balance",
        )
    ):
        return "exhausted"
    if status_code == 429 or "429" in msg or "rate limit" in msg or "too many requests" in msg:
        return "rate_limit"
    if status_code and int(status_code) >= 500:
        return "server_error"
    if any(k in msg for k in ("timeout", "timed out", "connection", "502", "503", "504")):
        return "transient"
    return "other"


class ModelPoolRouter:
    """Thread-safe multi-provider model pool with tiered routing, circuit breaking, and cost tracking."""

    def __init__(self, endpoints: Optional[Sequence[ProviderEndpoint]] = None) -> None:
        self._lock = threading.Lock()
        self._endpoints: List[ProviderEndpoint] = list(endpoints or [])
        self._health: Dict[str, EndpointHealth] = {}
        self._rr_cursor: Dict[str, int] = {}
        self.total_failovers = 0
        self._refresh_initial_health()

    def _refresh_initial_health(self) -> None:
        for ep in self._endpoints:
            has_key = bool(ep.resolve_api_key()) and ep.enabled
            self._health[ep.name] = EndpointHealth(
                status="HEALTHY" if has_key else "NO_KEY"
            )

    @classmethod
    def from_yaml(cls, yaml_path: str | Path) -> "ModelPoolRouter":
        """Load pool endpoints from a YAML configuration file."""
        path = Path(yaml_path)
        if not path.exists():
            return cls.from_env_defaults()
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        endpoints: List[ProviderEndpoint] = []
        for item in raw.get("endpoints", []) or []:
            endpoints.append(
                ProviderEndpoint(
                    name=item["name"],
                    provider=item.get("provider", "openai_compat"),
                    model=item["model"],
                    base_url=item["base_url"],
                    api_key_env=item.get("api_key_env", "OPENAI_API_KEY"),
                    tier=item.get("tier", "balanced"),
                    priority=int(item.get("priority", 10)),
                    enabled=bool(item.get("enabled", True)),
                    input_price_rmb_1m=float(item.get("input_price_rmb_1m", 2.0)),
                    output_price_rmb_1m=float(item.get("output_price_rmb_1m", 8.0)),
                    structured_method=item.get("structured_method", "function_calling"),
                    enable_thinking=item.get("enable_thinking"),
                    timeout_s=float(item.get("timeout_s", 120.0)),
                )
            )
        return cls(endpoints)

    @classmethod
    def from_env_defaults(cls) -> "ModelPoolRouter":
        """Auto-discover available providers purely from standard environment variables."""
        candidates = [
            ProviderEndpoint(
                name="deepseek-chat-balanced",
                provider="deepseek",
                model="deepseek-chat",
                base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
                api_key_env="DEEPSEEK_API_KEY",
                tier="balanced",
                priority=10,
                input_price_rmb_1m=2.0,
                output_price_rmb_1m=8.0,
            ),
            ProviderEndpoint(
                name="deepseek-chat-fast",
                provider="deepseek",
                model="deepseek-chat",
                base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
                api_key_env="DEEPSEEK_API_KEY",
                tier="fast",
                priority=20,
                input_price_rmb_1m=2.0,
                output_price_rmb_1m=8.0,
            ),
            ProviderEndpoint(
                name="deepseek-reasoner-strong",
                provider="deepseek",
                model="deepseek-chat",
                base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
                api_key_env="DEEPSEEK_API_KEY",
                tier="strong",
                priority=20,
                input_price_rmb_1m=2.0,
                output_price_rmb_1m=8.0,
            ),
            ProviderEndpoint(
                name="dashscope-qwen-turbo",
                provider="dashscope",
                model="qwen-turbo-latest",
                base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                api_key_env="DASHSCOPE_API_KEY",
                tier="fast",
                priority=5,
                input_price_rmb_1m=0.3,
                output_price_rmb_1m=0.6,
            ),
            ProviderEndpoint(
                name="dashscope-qwen-plus",
                provider="dashscope",
                model="qwen-plus-latest",
                base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                api_key_env="DASHSCOPE_API_KEY",
                tier="balanced",
                priority=8,
                input_price_rmb_1m=0.8,
                output_price_rmb_1m=2.0,
            ),
            ProviderEndpoint(
                name="dashscope-qwen-max",
                provider="dashscope",
                model="qwen-max-latest",
                base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                api_key_env="DASHSCOPE_API_KEY",
                tier="strong",
                priority=8,
                input_price_rmb_1m=2.4,
                output_price_rmb_1m=9.6,
            ),
            ProviderEndpoint(
                name="zhipu-glm4-flash",
                provider="zhipu",
                model="glm-4-flash",
                base_url="https://open.bigmodel.cn/api/paas/v4",
                api_key_env="ZHIPU_API_KEY",
                tier="fast",
                priority=1,
                input_price_rmb_1m=0.0,
                output_price_rmb_1m=0.0,
            ),
            ProviderEndpoint(
                name="siliconflow-qwen-7b",
                provider="siliconflow",
                model="Qwen/Qwen2.5-7B-Instruct",
                base_url="https://api.siliconflow.cn/v1",
                api_key_env="SILICONFLOW_API_KEY",
                tier="fast",
                priority=3,
                input_price_rmb_1m=0.0,
                output_price_rmb_1m=0.0,
            ),
            ProviderEndpoint(
                name="siliconflow-deepseek-v3",
                provider="siliconflow",
                model="deepseek-ai/DeepSeek-V3",
                base_url="https://api.siliconflow.cn/v1",
                api_key_env="SILICONFLOW_API_KEY",
                tier="balanced",
                priority=12,
                input_price_rmb_1m=2.0,
                output_price_rmb_1m=8.0,
            ),
            ProviderEndpoint(
                name="openai-gpt41-mini",
                provider="openai",
                model="gpt-4.1-mini",
                base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
                api_key_env="OPENAI_API_KEY",
                tier="balanced",
                priority=15,
                input_price_rmb_1m=2.9,
                output_price_rmb_1m=11.6,
            ),
        ]
        return cls(candidates)

    def candidate_chain(
        self,
        target_tier: str,
        *,
        exclude: Optional[set[str]] = None,
    ) -> List[ProviderEndpoint]:
        """Return ordered healthy endpoints across target tier and fallback tiers."""
        excluded = exclude or set()
        now = time.monotonic()
        chain: List[ProviderEndpoint] = []
        seen_names: set[str] = set()

        with self._lock:
            for tier in TIER_FALLBACK_ORDER.get(target_tier, ["balanced", "fast", "strong"]):
                tier_eps: List[ProviderEndpoint] = []
                for ep in self._endpoints:
                    if not ep.enabled or ep.tier != tier or ep.name in excluded or ep.name in seen_names:
                        continue
                    if not ep.resolve_api_key():
                        self._health[ep.name].status = "NO_KEY"
                        continue
                    h = self._health[ep.name]
                    if h.status == "EXHAUSTED" and now < h.cooldown_until:
                        continue
                    if h.status == "COOLDOWN" and now < h.cooldown_until:
                        continue
                    # Cooldown expired -> restore to HEALTHY
                    if h.status in ("COOLDOWN", "EXHAUSTED") and now >= h.cooldown_until:
                        h.status = "HEALTHY"
                        h.consecutive_failures = 0
                    tier_eps.append(ep)

                tier_eps.sort(key=lambda e: (e.priority, self._health[e.name].consecutive_failures))
                # Round-robin among endpoints sharing the same top priority within the tier
                if len(tier_eps) > 1:
                    top_prio = tier_eps[0].priority
                    same_prio = [e for e in tier_eps if e.priority == top_prio]
                    rest = [e for e in tier_eps if e.priority != top_prio]
                    if len(same_prio) > 1:
                        shift = self._rr_cursor.get(tier, 0) % len(same_prio)
                        self._rr_cursor[tier] = shift + 1
                        same_prio = same_prio[shift:] + same_prio[:shift]
                    tier_eps = same_prio + rest

                for ep in tier_eps:
                    seen_names.add(ep.name)
                    chain.append(ep)

        return chain

    def record_success(
        self,
        ep: ProviderEndpoint,
        *,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> float:
        """Record a successful invocation and compute real estimated RMB cost."""
        cost = (
            (prompt_tokens / 1_000_000.0) * ep.input_price_rmb_1m
            + (completion_tokens / 1_000_000.0) * ep.output_price_rmb_1m
        )
        with self._lock:
            h = self._health[ep.name]
            h.status = "HEALTHY"
            h.consecutive_failures = 0
            h.total_calls += 1
            h.prompt_tokens += prompt_tokens
            h.completion_tokens += completion_tokens
            h.estimated_cost_rmb += cost
        return cost

    def record_failure(self, ep: ProviderEndpoint, exc: Exception) -> str:
        """Trip circuit breaker / cooldown on endpoint failure and return error class."""
        kind = _classify_error(exc)
        now = time.monotonic()
        with self._lock:
            h = self._health[ep.name]
            h.total_errors += 1
            h.consecutive_failures += 1
            h.failovers_from += 1
            h.last_error = str(exc)[:200]
            self.total_failovers += 1

            if kind == "exhausted":
                h.status = "EXHAUSTED"
                h.cooldown_until = now + 3600.0  # 1h cooldown for 402/401
            elif kind in ("rate_limit", "server_error", "transient"):
                h.status = "COOLDOWN"
                backoff = min(300.0, 20.0 * (2 ** min(4, h.consecutive_failures - 1)))
                h.cooldown_until = now + backoff
        logger.warning(
            "ModelPoolRouter failover from '%s' (%s/%s) due to %s: %s",
            ep.name,
            ep.provider,
            ep.model,
            kind,
            str(exc)[:140],
        )
        return kind

    def build_langchain_client(
        self,
        ep: ProviderEndpoint,
        *,
        max_tokens: int,
        temperature: float = 0.0,
    ) -> ChatOpenAI:
        """Create a ChatOpenAI client bound to the given pool endpoint."""
        extra_body = (
            {"enable_thinking": ep.enable_thinking}
            if ep.enable_thinking is not None
            else None
        )
        return ChatOpenAI(
            model=ep.model,
            api_key=ep.resolve_api_key(),
            base_url=ep.base_url,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=ep.timeout_s,
            max_retries=1,  # pool handles cross-provider failover directly
            extra_body=extra_body,
        )

    def has_active_endpoints(self) -> bool:
        """Return True if at least one endpoint in the pool has a configured key and is healthy."""
        return len(self.candidate_chain("balanced")) > 0

    def telemetry(self) -> Dict[str, Any]:
        """Return live pool health, failover stats, and per-tier cost breakdown."""
        now = time.monotonic()
        with self._lock:
            endpoints_info: List[Dict[str, Any]] = []
            by_tier: Dict[str, Dict[str, Any]] = {}
            total_cost = 0.0
            for ep in self._endpoints:
                h = self._health[ep.name]
                cooldown_rem = max(0.0, round(h.cooldown_until - now, 1)) if h.cooldown_until > now else 0.0
                endpoints_info.append(
                    {
                        "name": ep.name,
                        "provider": ep.provider,
                        "model": ep.model,
                        "tier": ep.tier,
                        "priority": ep.priority,
                        "status": h.status,
                        "cooldown_remaining_s": cooldown_rem,
                        "total_calls": h.total_calls,
                        "total_errors": h.total_errors,
                        "prompt_tokens": h.prompt_tokens,
                        "completion_tokens": h.completion_tokens,
                        "estimated_cost_rmb": round(h.estimated_cost_rmb, 4),
                        "last_error": h.last_error,
                    }
                )
                total_cost += h.estimated_cost_rmb
                tier_bucket = by_tier.setdefault(
                    ep.tier, {"calls": 0, "tokens": 0, "estimated_cost_rmb": 0.0}
                )
                tier_bucket["calls"] += h.total_calls
                tier_bucket["tokens"] += h.prompt_tokens + h.completion_tokens
                tier_bucket["estimated_cost_rmb"] = round(
                    tier_bucket["estimated_cost_rmb"] + h.estimated_cost_rmb, 4
                )

            # Compute hypothetical all-flagship cost (if every token had gone to top strong-tier endpoint)
            strong_eps = [e for e in self._endpoints if e.tier == "strong" and e.enabled]
            ref_in_price = strong_eps[0].input_price_rmb_1m if strong_eps else 2.4
            ref_out_price = strong_eps[0].output_price_rmb_1m if strong_eps else 9.6
            tot_prompt = sum(self._health[e.name].prompt_tokens for e in self._endpoints)
            tot_comp = sum(self._health[e.name].completion_tokens for e in self._endpoints)
            flagship_ref_cost = (
                (tot_prompt / 1_000_000.0) * ref_in_price
                + (tot_comp / 1_000_000.0) * ref_out_price
            )
            savings_pct = (
                round((1.0 - (total_cost / flagship_ref_cost)) * 100.0, 1)
                if flagship_ref_cost > 0
                else 0.0
            )

            return {
                "total_failovers": self.total_failovers,
                "total_estimated_cost_rmb": round(total_cost, 4),
                "all_flagship_reference_cost_rmb": round(flagship_ref_cost, 4),
                "estimated_savings_vs_flagship_pct": savings_pct,
                "by_tier": by_tier,
                "endpoints": endpoints_info,
            }


def _extract_usage_tokens(response: Any) -> Tuple[int, int]:
    usage = getattr(response, "usage_metadata", None)
    if isinstance(usage, dict):
        return (
            int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0),
            int(usage.get("output_tokens") or usage.get("completion_tokens") or 0),
        )
    rm = getattr(response, "response_metadata", None) or {}
    tu = rm.get("token_usage") or rm.get("usage") or {}
    if isinstance(tu, dict):
        return (
            int(tu.get("prompt_tokens") or tu.get("input_tokens") or 0),
            int(tu.get("completion_tokens") or tu.get("output_tokens") or 0),
        )
    return 0, 0


class ResilientRoutedModel:
    """Drop-in LangChain-like async wrapper backed by ModelPoolRouter with automatic failover.

    Supports `.ainvoke()`, `.bind_tools()`, `.with_structured_output()`, and `.with_retry()`
    so upstream graph nodes transparently gain tiered routing and 402/429 cross-provider failover.
    """

    def __init__(
        self,
        router: ModelPoolRouter,
        *,
        stage: str,
        max_tokens: int,
        complexity: str = "medium",
        temperature: float = 0.0,
        tools: Optional[List[Any]] = None,
        structured_schema: Any = None,
        client_factory: Optional[Any] = None,
    ) -> None:
        self.router = router
        self.stage = stage
        self.max_tokens = max_tokens
        self.complexity = complexity
        self.temperature = temperature
        self._tools = tools
        self._structured_schema = structured_schema
        self._client_factory = client_factory

    def bind_tools(self, tools: List[Any]) -> "ResilientRoutedModel":
        return ResilientRoutedModel(
            self.router,
            stage=self.stage,
            max_tokens=self.max_tokens,
            complexity=self.complexity,
            temperature=self.temperature,
            tools=list(tools),
            structured_schema=self._structured_schema,
            client_factory=self._client_factory,
        )

    def with_structured_output(self, schema: Any, **_kwargs: Any) -> "ResilientRoutedModel":
        return ResilientRoutedModel(
            self.router,
            stage=self.stage,
            max_tokens=self.max_tokens,
            complexity=self.complexity,
            temperature=self.temperature,
            tools=self._tools,
            structured_schema=schema,
            client_factory=self._client_factory,
        )

    def with_retry(self, **_kwargs: Any) -> "ResilientRoutedModel":
        # Pool failover already handles resilient retries across endpoints
        return self

    async def ainvoke(self, messages: Any, config: Any = None) -> Any:
        target_tier = resolve_tier_for_stage(self.stage, self.complexity)
        tried: set[str] = set()
        last_exc: Optional[Exception] = None

        while True:
            candidates = self.router.candidate_chain(target_tier, exclude=tried)
            if not candidates:
                break
            ep = candidates[0]
            tried.add(ep.name)

            try:
                client = (
                    self._client_factory(ep, self.max_tokens)
                    if self._client_factory
                    else self.router.build_langchain_client(
                        ep, max_tokens=self.max_tokens, temperature=self.temperature
                    )
                )
                runnable: Any = client
                if self._structured_schema is not None:
                    if ep.structured_method in ("function_calling", "json_mode"):
                        runnable = client.with_structured_output(
                            self._structured_schema, method=ep.structured_method
                        )
                    else:
                        runnable = client.with_structured_output(self._structured_schema)
                elif self._tools:
                    runnable = client.bind_tools(self._tools)

                response = await runnable.ainvoke(messages)
                p_tok, c_tok = _extract_usage_tokens(response)
                self.router.record_success(ep, prompt_tokens=p_tok, completion_tokens=c_tok)
                return response
            except Exception as exc:
                last_exc = exc
                self.router.record_failure(ep, exc)
                continue

        raise RuntimeError(
            f"All endpoints in ModelPoolRouter exhausted for stage='{self.stage}' "
            f"(target_tier='{target_tier}', tried={sorted(tried)}). Last error: {last_exc}"
        )


_GLOBAL_POOL: Optional[ModelPoolRouter] = None
_GLOBAL_POOL_LOCK = threading.Lock()


def get_model_pool_router(yaml_path: Optional[str | Path] = None) -> ModelPoolRouter:
    """Return process-wide singleton ModelPoolRouter loaded from YAML or environment defaults."""
    global _GLOBAL_POOL
    with _GLOBAL_POOL_LOCK:
        if _GLOBAL_POOL is None:
            project_root = Path(__file__).resolve().parents[3]
            if not (project_root / "config" / "model_pool.yaml").exists() and (Path.cwd() / "config" / "model_pool.yaml").exists():
                project_root = Path.cwd()
            default_yaml = project_root / "config" / "model_pool.yaml"
            raw_path = yaml_path or os.getenv("MODEL_POOL_CONFIG")
            if raw_path:
                path = Path(raw_path)
                if not path.is_absolute() and not path.exists():
                    alt = project_root / path
                    if alt.exists():
                        path = alt
            else:
                path = default_yaml
            _GLOBAL_POOL = ModelPoolRouter.from_yaml(path) if path.exists() else ModelPoolRouter.from_env_defaults()
        return _GLOBAL_POOL


def reset_model_pool_router() -> None:
    """Reset singleton pool router (useful in tests or hot reload)."""
    global _GLOBAL_POOL
    with _GLOBAL_POOL_LOCK:
        _GLOBAL_POOL = None
