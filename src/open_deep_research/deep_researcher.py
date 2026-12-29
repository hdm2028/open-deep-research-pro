"""Main LangGraph implementation for Open Deep Research Pro.

Key architectural improvements over upstream open_deep_research:
1. First-class DeepSeek API adapter + free DuckDuckGo/ArXiv + Local Dense+BM25 Hybrid KB.
2. Fault-isolated parallel subagent execution (fixes upstream `or True` swallowing all results).
3. Graceful ToolCalling defense (fixes upstream `tools_by_name[name]` KeyError crash on hallucinated tool names).
4. Token budget tracking & Information Gain Early Stopping via BudgetController.
5. Global Evidence Store binding + zero-token programmatic Citation Audit with single-pass auto-repair.
6. Pluggable Checkpointer factory (`build_deep_researcher_graph`) for SQLite crash recovery.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import Any, Dict, Literal, Optional

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    filter_messages,
    get_buffer_string,
)
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from open_deep_research.configuration import Configuration
from open_deep_research.context.observation_masking import mask_stale_observations
from open_deep_research.prompts import (
    BASELINE_CITATION_INSTRUCTION,
    PRO_CITATION_INSTRUCTION,
    baseline_compress_research_human_message,
    baseline_compress_research_system_prompt,
    clarify_with_user_instructions,
    compress_research_simple_human_message,
    compress_research_system_prompt,
    final_report_generation_prompt,
    lead_researcher_prompt,
    research_system_prompt,
    transform_messages_into_research_topic_prompt,
)
from open_deep_research.runtime.model_pool import (
    assess_query_complexity,
    get_model_pool_router,
)
from open_deep_research.state import (
    AgentInputState,
    AgentState,
    ClarifyWithUser,
    ConductResearch,
    ResearchComplete,
    ResearcherOutputState,
    ResearcherState,
    ResearchQuestion,
    SupervisorState,
)
from open_deep_research.utils import (
    anthropic_websearch_called,
    build_chat_model,
    build_structured_model,
    format_tool_descriptions,
    get_active_run_context,
    get_all_tools,
    get_model_token_limit,
    get_notes_from_tool_calls,
    get_today_str,
    is_token_limit_exceeded,
    openai_websearch_called,
    remove_up_to_last_ai_message,
    think_tool,
)
from open_deep_research.verification.citation_checker import (
    audit_report_citations,
    build_citation_repair_prompt,
)

logger = logging.getLogger(__name__)

_NEW_EVIDENCE_RE = re.compile(r"<!--\s*NEW_EVIDENCE_COUNT=(\d+)\s*-->")


def _extract_new_evidence_count(text: str) -> int:
    m = _NEW_EVIDENCE_RE.search(text or "")
    return int(m.group(1)) if m else 0


async def clarify_with_user(
    state: AgentState, config: RunnableConfig
) -> Command[Literal["write_research_brief", "__end__"]]:
    """Analyze user messages and optionally ask clarifying questions."""
    configurable = Configuration.from_runnable_config(config)
    ctx = get_active_run_context(config)
    ctx.emit("node_start", {"node": "clarify_with_user"})

    if not configurable.allow_clarification:
        return Command(goto="write_research_brief")

    clarification_model = build_structured_model(
        configurable.research_model,
        ClarifyWithUser,
        max_tokens=configurable.research_model_max_tokens,
        max_retries=configurable.max_structured_output_retries,
        config=config,
        stage="clarify",
    )
    prompt_content = clarify_with_user_instructions.format(
        messages=get_buffer_string(state["messages"]),
        date=get_today_str(),
    )
    t0 = time.perf_counter()
    response = await clarification_model.ainvoke([HumanMessage(content=prompt_content)])
    ctx.budget.record_llm_usage(
        "clarify",
        response,
        start_ts=t0,
        end_ts=time.perf_counter(),
        fallback_input_chars=len(prompt_content),
    )

    if response.need_clarification:
        return Command(goto=END, update={"messages": [AIMessage(content=response.question)]})
    return Command(
        goto="write_research_brief",
        update={"messages": [AIMessage(content=response.verification)]},
    )


async def write_research_brief(
    state: AgentState, config: RunnableConfig
) -> Command[Literal["approve_research_plan"]]:
    """Transform user messages into a concrete research brief and initialize the supervisor."""
    configurable = Configuration.from_runnable_config(config)
    ctx = get_active_run_context(config)
    ctx.emit("node_start", {"node": "write_research_brief"})

    raw_query = get_buffer_string(state.get("messages", []))
    complexity = assess_query_complexity(raw_query)
    prompt_content = transform_messages_into_research_topic_prompt.format(
        messages=raw_query,
        date=get_today_str(),
    )

    t0 = time.perf_counter()
    try:
        research_model = build_structured_model(
            configurable.research_model,
            ResearchQuestion,
            max_tokens=configurable.research_model_max_tokens,
            max_retries=configurable.max_structured_output_retries,
            config=config,
            stage="planning",
            complexity=complexity,
        )
        response = await research_model.ainvoke([HumanMessage(content=prompt_content)])
        brief = response.research_brief
        ctx.budget.record_llm_usage(
            "planning",
            response,
            start_ts=t0,
            end_ts=time.perf_counter(),
            fallback_input_chars=len(prompt_content),
        )
    except Exception as exc:
        logger.warning("Structured brief generation failed (%s), falling back to user query", exc)
        brief = get_buffer_string(state.get("messages", []))

    supervisor_system_prompt = lead_researcher_prompt.format(
        date=get_today_str(),
        max_concurrent_research_units=configurable.max_concurrent_research_units,
        max_researcher_iterations=configurable.max_researcher_iterations,
    )
    ctx.emit("plan_ready", {"research_brief": brief[:400]})

    return Command(
        goto="approve_research_plan",
        update={
            "research_brief": brief,
            "supervisor_messages": {
                "type": "override",
                "value": [
                    SystemMessage(content=supervisor_system_prompt),
                    HumanMessage(content=brief),
                ],
            },
        },
    )


async def approve_research_plan(
    state: AgentState, config: RunnableConfig
) -> Command[Literal["research_supervisor", "__end__"]]:
    """Optional Human-in-the-Loop (HITL) checkpoint gate allowing plan inspection/editing before dispatch."""
    configurable = Configuration.from_runnable_config(config)
    ctx = get_active_run_context(config)
    brief = state.get("research_brief", "")

    if not configurable.require_plan_approval:
        return Command(goto="research_supervisor")

    ctx.emit(
        "plan_awaiting_approval",
        {
            "thread_id": ctx.thread_id,
            "research_brief": brief,
            "instructions": "Approve or edit the research brief via POST /v1/research/runs/{thread_id}/approve.",
        },
    )
    decision = interrupt(
        {
            "type": "plan_approval",
            "research_brief": brief,
        }
    )

    if isinstance(decision, dict):
        if decision.get("approved") is False:
            return Command(
                goto=END,
                update={"final_report": "Research cancelled by human reviewer during plan approval."},
            )
        updated_brief = (decision.get("updated_brief") or "").strip()
        if updated_brief and updated_brief != brief:
            brief = updated_brief
            supervisor_system_prompt = lead_researcher_prompt.format(
                date=get_today_str(),
                max_concurrent_research_units=configurable.max_concurrent_research_units,
                max_researcher_iterations=configurable.max_researcher_iterations,
            )
            return Command(
                goto="research_supervisor",
                update={
                    "research_brief": brief,
                    "supervisor_messages": {
                        "type": "override",
                        "value": [
                            SystemMessage(content=supervisor_system_prompt),
                            HumanMessage(content=brief),
                        ],
                    },
                },
            )

    return Command(goto="research_supervisor")


async def supervisor(
    state: SupervisorState, config: RunnableConfig
) -> Command[Literal["supervisor_tools"]]:
    """Lead research supervisor that plans research strategy and delegates to sub-researchers."""
    configurable = Configuration.from_runnable_config(config)
    ctx = get_active_run_context(config)
    iteration = state.get("research_iterations", 0) + 1
    ctx.emit("supervisor_step", {"iteration": iteration})

    lead_researcher_tools = [ConductResearch, ResearchComplete, think_tool]
    complexity = assess_query_complexity(state.get("research_brief", ""))
    base_model = build_chat_model(
        configurable.research_model,
        max_tokens=configurable.research_model_max_tokens,
        config=config,
        stage="supervisor",
        complexity=complexity,
    )
    research_model = base_model.bind_tools(lead_researcher_tools).with_retry(
        stop_after_attempt=configurable.max_structured_output_retries
    )

    supervisor_messages = list(state.get("supervisor_messages", []))
    # Inject budget warning hint if Pro early stopping detects tight budget
    if configurable.is_early_stopping_enabled():
        low, reason = ctx.budget.is_supervisor_budget_low()
        if low:
            supervisor_messages.append(
                HumanMessage(
                    content=(
                        f"[BUDGET NOTICE: {reason}] Stop delegating new research and "
                        "immediately call ResearchComplete so we can synthesize the final report."
                    )
                )
            )

    t0 = time.perf_counter()
    response = await research_model.ainvoke(supervisor_messages)
    ctx.budget.record_llm_usage(
        "supervisor",
        response,
        start_ts=t0,
        end_ts=time.perf_counter(),
        fallback_input_chars=sum(len(str(getattr(m, "content", ""))) for m in supervisor_messages),
    )

    return Command(
        goto="supervisor_tools",
        update={
            "supervisor_messages": [response],
            "research_iterations": iteration,
        },
    )


async def _run_single_researcher(
    topic: str,
    config: RunnableConfig,
    timeout_s: float,
) -> Dict[str, Any]:
    """Run a single researcher subgraph with explicit timeout protection."""
    return await asyncio.wait_for(
        researcher_subgraph.ainvoke(
            {
                "researcher_messages": [HumanMessage(content=topic)],
                "research_topic": topic,
                "tool_call_iterations": 0,
            },
            config,
        ),
        timeout=timeout_s,
    )


async def supervisor_tools(
    state: SupervisorState, config: RunnableConfig
) -> Command[Literal["supervisor", "__end__"]]:
    """Execute supervisor tool calls with fault-isolated parallel subagent execution."""
    configurable = Configuration.from_runnable_config(config)
    ctx = get_active_run_context(config)
    supervisor_messages = state.get("supervisor_messages", [])
    research_iterations = state.get("research_iterations", 0)
    most_recent_message = supervisor_messages[-1]

    exceeded_allowed_iterations = research_iterations > configurable.max_researcher_iterations
    no_tool_calls = not getattr(most_recent_message, "tool_calls", None)
    research_complete_tool_call = any(
        tc["name"] == "ResearchComplete"
        for tc in getattr(most_recent_message, "tool_calls", []) or []
    )
    budget_exhausted = False
    if configurable.is_early_stopping_enabled():
        budget_exhausted, budget_reason = ctx.budget.is_supervisor_budget_low()
        if budget_exhausted:
            ctx.emit("early_stop", {"scope": "supervisor", "reason": budget_reason})

    # Mandatory Grounding Guardrail for Supervisor (Pro mode):
    # Prevent fast/smaller models from skipping research entirely on iteration 1.
    if (
        configurable.pro_mode
        and research_iterations == 1
        and (no_tool_calls or research_complete_tool_call)
        and len(ctx.evidence_store.all_items()) == 0
    ):
        brief_topic = (state.get("research_brief") or "").strip()[:400]
        if brief_topic:
            try:
                res = await _run_single_researcher(
                    brief_topic, config, configurable.subagent_timeout_seconds
                )
                return Command(
                    goto=END,
                    update={
                        "notes": [res.get("compressed_research", "")],
                        "raw_notes": res.get("raw_notes", []),
                        "research_brief": state.get("research_brief", ""),
                    },
                )
            except Exception as exc:
                ctx.subagent_failures_isolated += 1
                logger.warning("Bootstrap researcher fallback failed: %s", exc)

    if exceeded_allowed_iterations or no_tool_calls or research_complete_tool_call or budget_exhausted:
        return Command(
            goto=END,
            update={
                "notes": get_notes_from_tool_calls(supervisor_messages),
                "research_brief": state.get("research_brief", ""),
            },
        )

    all_tool_messages: list[ToolMessage] = []
    update_payload: dict[str, Any] = {"supervisor_messages": []}

    # 1. Handle think_tool calls
    for tc in most_recent_message.tool_calls:
        if tc["name"] == "think_tool":
            reflection = (tc.get("args") or {}).get("reflection", "")
            all_tool_messages.append(
                ToolMessage(
                    content=f"Reflection recorded: {reflection}",
                    name="think_tool",
                    tool_call_id=tc["id"],
                )
            )

    # 2. Handle ConductResearch calls with fault isolation (fixes upstream `or True` bug)
    conduct_calls = [
        tc for tc in most_recent_message.tool_calls if tc["name"] == "ConductResearch"
    ]
    if conduct_calls:
        allowed = conduct_calls[: configurable.max_concurrent_research_units]
        overflow = conduct_calls[configurable.max_concurrent_research_units :]

        ctx.emit(
            "subagents_dispatched",
            {
                "count": len(allowed),
                "topics": [c["args"].get("research_topic", "")[:120] for c in allowed],
            },
        )

        tasks = [
            _run_single_researcher(
                tc["args"].get("research_topic", ""),
                config,
                configurable.subagent_timeout_seconds,
            )
            for tc in allowed
        ]
        # return_exceptions=True guarantees one failing/timed-out subagent never wipes sibling results
        results = await asyncio.gather(*tasks, return_exceptions=True)

        raw_notes_parts: list[str] = []
        for res, tc in zip(results, allowed):
            if isinstance(res, Exception):
                ctx.subagent_failures_isolated += 1
                logger.warning("Sub-researcher isolated failure: %s", res)
                ctx.emit(
                    "subagent_isolated_error",
                    {"topic": tc["args"].get("research_topic", "")[:120], "error": str(res)},
                )
                all_tool_messages.append(
                    ToolMessage(
                        content=(
                            f"[SUBAGENT_ERROR_ISOLATED] Sub-research failed with: {res}. "
                            "Other parallel sub-researchers succeeded; continue with available evidence."
                        ),
                        name=tc["name"],
                        tool_call_id=tc["id"],
                    )
                )
            else:
                all_tool_messages.append(
                    ToolMessage(
                        content=res.get(
                            "compressed_research",
                            "Error synthesizing research report: empty output",
                        ),
                        name=tc["name"],
                        tool_call_id=tc["id"],
                    )
                )
                if res.get("raw_notes"):
                    raw_notes_parts.extend(res["raw_notes"])

        for overflow_call in overflow:
            all_tool_messages.append(
                ToolMessage(
                    content=(
                        "Error: Exceeded maximum concurrent research units "
                        f"({configurable.max_concurrent_research_units})."
                    ),
                    name="ConductResearch",
                    tool_call_id=overflow_call["id"],
                )
            )

        if raw_notes_parts:
            update_payload["raw_notes"] = ["\n".join(raw_notes_parts)]

    # 3. Gracefully defend against unknown supervisor tool names
    known_sup_tools = {"think_tool", "ConductResearch", "ResearchComplete"}
    for tc in most_recent_message.tool_calls:
        if tc["name"] not in known_sup_tools:
            ctx.tool_hallucinations_caught += 1
            all_tool_messages.append(
                ToolMessage(
                    content=(
                        f"TOOL_UNAVAILABLE: '{tc['name']}' is not registered. "
                        f"Available tools: {sorted(known_sup_tools)}"
                    ),
                    name=tc["name"],
                    tool_call_id=tc["id"],
                )
            )

    update_payload["supervisor_messages"] = all_tool_messages
    return Command(goto="supervisor", update=update_payload)


supervisor_builder = StateGraph(SupervisorState, context_schema=Configuration)
supervisor_builder.add_node("supervisor", supervisor)
supervisor_builder.add_node("supervisor_tools", supervisor_tools)
supervisor_builder.add_edge(START, "supervisor")
supervisor_subgraph = supervisor_builder.compile()


async def researcher(
    state: ResearcherState, config: RunnableConfig
) -> Command[Literal["researcher_tools"]]:
    """Individual researcher executing focused retrieval & reflection loops."""
    configurable = Configuration.from_runnable_config(config)
    ctx = get_active_run_context(config)
    researcher_messages = state.get("researcher_messages", [])

    tools = await get_all_tools(config)
    if not tools:
        raise ValueError("No tools configured to conduct research.")

    base_model = build_chat_model(
        configurable.research_model,
        max_tokens=configurable.research_model_max_tokens,
        config=config,
        stage="researcher",
    )
    research_model = base_model.bind_tools(tools).with_retry(
        stop_after_attempt=configurable.max_structured_output_retries
    )

    researcher_prompt = research_system_prompt.format(
        tool_descriptions=format_tool_descriptions(tools),
        mcp_prompt=configurable.mcp_prompt or "",
        date=get_today_str(),
    )
    active_history = (
        mask_stale_observations(researcher_messages, keep_recent_tool_msgs=2)
        if configurable.is_observation_masking_enabled()
        else list(researcher_messages)
    )
    messages = [SystemMessage(content=researcher_prompt)] + active_history

    t0 = time.perf_counter()
    response = await research_model.ainvoke(messages)
    ctx.budget.record_llm_usage(
        "researcher",
        response,
        start_ts=t0,
        end_ts=time.perf_counter(),
        fallback_input_chars=sum(len(str(getattr(m, "content", ""))) for m in messages),
    )

    return Command(
        goto="researcher_tools",
        update={
            "researcher_messages": [response],
            "tool_call_iterations": state.get("tool_call_iterations", 0) + 1,
        },
    )


async def execute_tool_safely(
    tools_by_name: dict[str, Any],
    tool_name: str,
    args: dict[str, Any],
    config: RunnableConfig,
    ctx: Any,
) -> str:
    """Safely invoke a bound tool, returning structured TOOL_UNAVAILABLE instead of KeyError."""
    tool_obj = tools_by_name.get(tool_name)
    if tool_obj is None:
        ctx.tool_hallucinations_caught += 1
        available = sorted(tools_by_name.keys())
        return (
            f"TOOL_UNAVAILABLE: Tool '{tool_name}' is not bound in this session. "
            f"Choose strictly from available tools: {available}"
        )
    try:
        res = await tool_obj.ainvoke(args, config)
        return str(res)
    except Exception as exc:
        return f"TOOL_EXECUTION_ERROR ({tool_name}): {exc}"


async def researcher_tools(
    state: ResearcherState, config: RunnableConfig
) -> Command[Literal["researcher", "compress_research"]]:
    """Execute researcher tool calls with graceful fallback and Information Gain Early Stopping."""
    configurable = Configuration.from_runnable_config(config)
    ctx = get_active_run_context(config)
    researcher_messages = state.get("researcher_messages", [])
    most_recent_message = researcher_messages[-1]

    has_tool_calls = bool(getattr(most_recent_message, "tool_calls", None))
    has_native_search = openai_websearch_called(most_recent_message) or anthropic_websearch_called(
        most_recent_message
    )

    # Mandatory Grounding Guardrail (Pro mode):
    # Prevent smaller/fast models from skipping search on turn 1 and hallucinating from parametric memory.
    if (
        not has_tool_calls
        and not has_native_search
        and configurable.pro_mode
        and state.get("tool_call_iterations", 0) <= 1
    ):
        tools = await get_all_tools(config)
        tools_by_name = {
            (t.name if hasattr(t, "name") else t.get("name", "web_search")): t for t in tools
        }
        topic = state.get("research_topic", "").strip()[:220]
        bootstrap_outputs: list[ToolMessage] = []
        if topic and "local_kb_search" in tools_by_name:
            obs = await execute_tool_safely(
                tools_by_name, "local_kb_search", {"queries": [topic]}, config, ctx
            )
            bootstrap_outputs.append(
                ToolMessage(content=obs, name="local_kb_search", tool_call_id="bootstrap-kb-1")
            )
        if topic and "web_search_pro" in tools_by_name and "local_kb_search" not in tools_by_name:
            obs = await execute_tool_safely(
                tools_by_name, "web_search_pro", {"queries": [topic]}, config, ctx
            )
            bootstrap_outputs.append(
                ToolMessage(content=obs, name="web_search_pro", tool_call_id="bootstrap-web-1")
            )
        if bootstrap_outputs:
            ctx.emit("grounding_guardrail_triggered", {"topic": topic[:100]})
            return Command(
                goto="compress_research",
                update={"researcher_messages": bootstrap_outputs},
            )

    if not has_tool_calls and not has_native_search:
        return Command(goto="compress_research")

    tools = await get_all_tools(config)
    tools_by_name = {
        (t.name if hasattr(t, "name") else t.get("name", "web_search")): t for t in tools
    }

    tool_calls = most_recent_message.tool_calls
    observations = await asyncio.gather(
        *[
            execute_tool_safely(tools_by_name, tc["name"], tc.get("args") or {}, config, ctx)
            for tc in tool_calls
        ]
    )

    tool_outputs = [
        ToolMessage(content=obs, name=tc["name"], tool_call_id=tc["id"])
        for obs, tc in zip(observations, tool_calls)
    ]

    exceeded_iterations = state.get("tool_call_iterations", 0) >= configurable.max_react_tool_calls
    research_complete_called = any(tc["name"] == "ResearchComplete" for tc in tool_calls)

    # Evaluate Information Gain Early Stopping only when search tools ran this turn
    early_stop_triggered = False
    search_tool_names = {"local_kb_search", "web_search_pro", "arxiv_search_pro", "tavily_search"}
    ran_search = any(tc["name"] in search_tool_names for tc in tool_calls)
    if configurable.is_early_stopping_enabled() and ran_search and not research_complete_called:
        new_ev_count = sum(_extract_new_evidence_count(obs) for obs in observations)
        worker_key = state.get("research_topic", "worker")[:80]
        decision = ctx.budget.evaluate_early_stop(
            worker_key,
            new_unique_evidence=new_ev_count,
        )
        if decision.should_stop:
            early_stop_triggered = True
            ctx.emit(
                "early_stop",
                {
                    "scope": "researcher",
                    "topic": worker_key,
                    "reason": decision.reason,
                },
            )

    if exceeded_iterations or research_complete_called or early_stop_triggered:
        return Command(
            goto="compress_research",
            update={"researcher_messages": tool_outputs},
        )

    return Command(
        goto="researcher",
        update={"researcher_messages": tool_outputs},
    )


async def compress_research(state: ResearcherState, config: RunnableConfig) -> Dict[str, Any]:
    """Compress researcher tool observations (high-density fact sheet in Pro; verbatim in Baseline)."""
    configurable = Configuration.from_runnable_config(config)
    ctx = get_active_run_context(config)
    compress_max_tokens = (
        configurable.compression_model_max_tokens if configurable.pro_mode else 4096
    )
    synthesizer_model = build_chat_model(
        configurable.compression_model,
        max_tokens=compress_max_tokens,
        config=config,
        stage="compression",
    )

    researcher_messages = list(state.get("researcher_messages", []))
    human_prompt = (
        compress_research_simple_human_message
        if configurable.pro_mode
        else baseline_compress_research_human_message
    )
    sys_template = (
        compress_research_system_prompt
        if configurable.pro_mode
        else baseline_compress_research_system_prompt
    )
    researcher_messages.append(HumanMessage(content=human_prompt))

    max_attempts = 3
    for _ in range(max_attempts):
        try:
            compression_prompt = sys_template.format(date=get_today_str())
            messages = [SystemMessage(content=compression_prompt)] + researcher_messages
            t0 = time.perf_counter()
            response = await synthesizer_model.ainvoke(messages)
            ctx.budget.record_llm_usage(
                "compression",
                response,
                start_ts=t0,
                end_ts=time.perf_counter(),
                fallback_input_chars=sum(len(str(getattr(m, "content", ""))) for m in messages),
            )
            raw_notes_content = "\n".join(
                str(m.content)
                for m in filter_messages(researcher_messages, include_types=["tool", "ai"])
            )
            return {
                "compressed_research": str(response.content),
                "raw_notes": [raw_notes_content],
            }
        except Exception as exc:
            if is_token_limit_exceeded(exc, configurable.compression_model):
                researcher_messages = remove_up_to_last_ai_message(researcher_messages)
                continue
            logger.warning("Compression attempt failed: %s", exc)

    raw_notes_content = "\n".join(
        str(m.content)
        for m in filter_messages(researcher_messages, include_types=["tool", "ai"])
    )
    return {
        "compressed_research": "Error synthesizing research report: Maximum retries exceeded",
        "raw_notes": [raw_notes_content],
    }


researcher_builder = StateGraph(
    ResearcherState,
    output_schema=ResearcherOutputState,
    context_schema=Configuration,
)
researcher_builder.add_node("researcher", researcher)
researcher_builder.add_node("researcher_tools", researcher_tools)
researcher_builder.add_node("compress_research", compress_research)
researcher_builder.add_edge(START, "researcher")
researcher_builder.add_edge("compress_research", END)
researcher_subgraph = researcher_builder.compile()


async def final_report_generation(state: AgentState, config: RunnableConfig) -> Dict[str, Any]:
    """Synthesize final report grounded in EvidenceStore, followed by programmatic Citation Audit."""
    configurable = Configuration.from_runnable_config(config)
    ctx = get_active_run_context(config)
    ctx.emit("node_start", {"node": "final_report_generation"})

    notes = state.get("notes", [])
    cleared_state = {"notes": {"type": "override", "value": []}}
    findings = "\n".join(notes)

    complexity = assess_query_complexity(state.get("research_brief", ""))
    writer_model = build_chat_model(
        configurable.final_report_model,
        max_tokens=configurable.final_report_model_max_tokens,
        config=config,
        stage="final_report",
        complexity=complexity,
    )

    if configurable.is_evidence_store_enabled():
        evidence_catalog_block = ctx.evidence_store.render_registry_for_prompt(compact=True)
        citation_instruction = PRO_CITATION_INSTRUCTION
    else:
        evidence_catalog_block = ""
        citation_instruction = BASELINE_CITATION_INSTRUCTION

    max_retries = 3
    current_retry = 0
    findings_char_limit: Optional[int] = None
    report_text = ""

    while current_retry <= max_retries:
        try:
            prompt_text = final_report_generation_prompt.format(
                research_brief=state.get("research_brief", ""),
                messages=get_buffer_string(state.get("messages", [])),
                findings=findings,
                evidence_catalog_block=evidence_catalog_block,
                citation_instruction=citation_instruction,
                date=get_today_str(),
            )
            t0 = time.perf_counter()
            final_msg = await writer_model.ainvoke([HumanMessage(content=prompt_text)])
            ctx.budget.record_llm_usage(
                "final_report",
                final_msg,
                start_ts=t0,
                end_ts=time.perf_counter(),
                fallback_input_chars=len(prompt_text),
            )
            report_text = str(final_msg.content)
            break
        except Exception as exc:
            if is_token_limit_exceeded(exc, configurable.final_report_model):
                current_retry += 1
                if current_retry == 1:
                    limit = get_model_token_limit(configurable.final_report_model) or 65536
                    findings_char_limit = int(limit * 2.5)
                else:
                    findings_char_limit = int((findings_char_limit or 60000) * 0.85)
                findings = findings[:findings_char_limit]
                continue
            return {
                "final_report": f"Error generating final report: {exc}",
                "messages": [AIMessage(content=f"Report generation failed: {exc}")],
                "run_telemetry": ctx.telemetry(),
                **cleared_state,
            }

    if not report_text:
        return {
            "final_report": "Error generating final report: Maximum retries exceeded",
            "messages": [AIMessage(content="Report generation failed after maximum retries")],
            "run_telemetry": ctx.telemetry(),
            **cleared_state,
        }

    # Programmatic Citation Audit + single-pass targeted repair if hallucinations detected
    audit_dict: Optional[dict[str, Any]] = None
    if configurable.is_citation_audit_enabled() and len(ctx.evidence_store.all_items()) > 0:
        audit = audit_report_citations(report_text, ctx.evidence_store)
        ctx.emit("citation_audit", audit.to_dict())

        if not audit.passed:
            ctx.citation_repairs_triggered += 1
            repair_prompt = build_citation_repair_prompt(report_text, audit, ctx.evidence_store)
            t0 = time.perf_counter()
            try:
                repaired_msg = await writer_model.ainvoke([HumanMessage(content=repair_prompt)])
                ctx.budget.record_llm_usage(
                    "citation_repair",
                    repaired_msg,
                    start_ts=t0,
                    end_ts=time.perf_counter(),
                    fallback_input_chars=len(repair_prompt),
                )
                report_text = str(repaired_msg.content)
                audit = audit_report_citations(report_text, ctx.evidence_store)
                ctx.emit("citation_audit_repaired", audit.to_dict())
            except Exception as exc:
                logger.warning("Citation repair pass failed: %s", exc)

        audit_dict = audit.to_dict()
        ctx.last_citation_audit = audit_dict

    telemetry = ctx.telemetry()
    if configurable.is_model_pool_enabled():
        telemetry["model_pool"] = get_model_pool_router(configurable.model_pool_config).telemetry()
    ctx.emit("report_completed", {"chars": len(report_text), "citation_audit": audit_dict})

    return {
        "final_report": report_text,
        "messages": [AIMessage(content=report_text)],
        "citation_audit": audit_dict,
        "run_telemetry": telemetry,
        **cleared_state,
    }


def build_deep_researcher_graph(checkpointer: Any = None):
    """Compile the main deep researcher graph with an optional persistent checkpointer."""
    builder = StateGraph(
        AgentState,
        input_schema=AgentInputState,
        context_schema=Configuration,
    )
    builder.add_node("clarify_with_user", clarify_with_user)
    builder.add_node("write_research_brief", write_research_brief)
    builder.add_node("approve_research_plan", approve_research_plan)
    builder.add_node("research_supervisor", supervisor_subgraph)
    builder.add_node("final_report_generation", final_report_generation)

    builder.add_edge(START, "clarify_with_user")
    builder.add_edge("research_supervisor", "final_report_generation")
    builder.add_edge("final_report_generation", END)

    return builder.compile(checkpointer=checkpointer)


# Default compiled graph (compatible with langgraph.json and direct imports)
deep_researcher = build_deep_researcher_graph()
