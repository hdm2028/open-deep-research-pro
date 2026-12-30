"""Configuration management for the Open Deep Research Pro system."""

import os
from enum import Enum
from pathlib import Path
from typing import Any, List, Optional

from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, ConfigDict, Field

_PKG_KB_DIR = Path(__file__).resolve().parents[2] / "knowledge_base"
DEFAULT_KB_DIR = str(_PKG_KB_DIR if _PKG_KB_DIR.exists() else (Path.cwd() / "knowledge_base"))


class SearchAPI(Enum):
    """Enumeration of available search API providers."""

    ANTHROPIC = "anthropic"
    OPENAI = "openai"
    TAVILY = "tavily"
    DUCKDUCKGO = "duckduckgo"
    LOCAL_KB = "local_kb"
    HYBRID = "hybrid"  # Local Dense+BM25 KB + Web (Tavily if key set else DuckDuckGo) + ArXiv
    NONE = "none"


class MCPConfig(BaseModel):
    """Configuration for Model Context Protocol (MCP) servers."""

    url: Optional[str] = Field(default=None)
    tools: Optional[List[str]] = Field(default=None)
    auth_required: Optional[bool] = Field(default=False)


class Configuration(BaseModel):
    """Main configuration class for the Deep Research agent (supports Baseline vs Pro toggle)."""

    # General Configuration
    max_structured_output_retries: int = Field(default=3)
    allow_clarification: bool = Field(default=False)
    max_concurrent_research_units: int = Field(default=3)

    # Research Configuration
    search_api: SearchAPI = Field(default=SearchAPI.HYBRID)
    max_researcher_iterations: int = Field(default=4)
    max_react_tool_calls: int = Field(default=6)

    # Model Configuration (defaults to cost-effective DeepSeek API)
    summarization_model: str = Field(default="deepseek:deepseek-chat")
    summarization_model_max_tokens: int = Field(default=4096)
    max_content_length: int = Field(default=30000)

    research_model: str = Field(default="deepseek:deepseek-chat")
    research_model_max_tokens: int = Field(default=2048)

    compression_model: str = Field(default="deepseek:deepseek-chat")
    compression_model_max_tokens: int = Field(default=1500)

    final_report_model: str = Field(default="deepseek:deepseek-chat")
    final_report_model_max_tokens: int = Field(default=3200)

    # MCP server configuration
    mcp_config: Optional[MCPConfig] = Field(default=None)
    mcp_prompt: Optional[str] = Field(default=None)

    # ------------------------------------------------------------------
    # Pro Engine Feature Switches (set pro_mode=False for clean Baseline)
    # ------------------------------------------------------------------
    pro_mode: bool = Field(
        default=True,
        description="Master toggle: True enables all Pro enhancements; False runs clean upstream Baseline behavior.",
    )
    enable_evidence_store: bool = Field(default=True)
    enable_query_dedup: bool = Field(default=True)
    enable_early_stopping: bool = Field(default=True)
    enable_citation_audit: bool = Field(default=True)
    enable_idempotent_tool_cache: bool = Field(default=True)
    enable_model_pool: bool = Field(default=True)
    enable_prompt_injection_guard: bool = Field(default=True)
    require_plan_approval: bool = Field(default=False)
    model_pool_config: Optional[str] = Field(default=None)

    # Local Hybrid Retrieval & Budget Controls
    local_kb_dir: str = Field(default=DEFAULT_KB_DIR)
    local_retrieval_mode: str = Field(default="hybrid_diverse")  # dense | bm25 | hybrid | hybrid_rerank | hybrid_diverse
    local_top_k: int = Field(default=4)
    max_token_budget: int = Field(default=45000)
    max_global_tool_calls: int = Field(default=18)
    enable_observation_masking: bool = Field(default=True)
    subagent_timeout_seconds: float = Field(default=120.0)
    runtime_db_path: str = Field(default="./data/runtime.sqlite")

    def is_evidence_store_enabled(self) -> bool:
        return bool(self.pro_mode and self.enable_evidence_store)

    def is_query_dedup_enabled(self) -> bool:
        return bool(self.pro_mode and self.enable_query_dedup)

    def is_early_stopping_enabled(self) -> bool:
        return bool(self.pro_mode and self.enable_early_stopping)

    def is_citation_audit_enabled(self) -> bool:
        return bool(self.pro_mode and self.enable_citation_audit)

    def is_idempotent_cache_enabled(self) -> bool:
        return bool(self.pro_mode and self.enable_idempotent_tool_cache)

    def is_observation_masking_enabled(self) -> bool:
        return bool(self.pro_mode and self.enable_observation_masking)

    def is_model_pool_enabled(self) -> bool:
        return bool(self.pro_mode and self.enable_model_pool)

    def is_prompt_injection_guard_enabled(self) -> bool:
        return bool(self.pro_mode and self.enable_prompt_injection_guard)

    @classmethod
    def from_runnable_config(
        cls, config: Optional[RunnableConfig] = None
    ) -> "Configuration":
        """Create a Configuration instance from a RunnableConfig (explicit config > env > default)."""
        configurable = config.get("configurable", {}) if config else {}
        field_names = list(cls.model_fields.keys())
        values: dict[str, Any] = {}
        for field_name in field_names:
            if field_name in configurable and configurable[field_name] is not None:
                values[field_name] = configurable[field_name]
            else:
                env_val = os.environ.get(field_name.upper())
                if env_val is not None and env_val != "":
                    values[field_name] = env_val
        return cls(**values)

    model_config = ConfigDict(arbitrary_types_allowed=True)
