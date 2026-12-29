"""Token budget governance, Information Gain Early Stopping, and parallel span attribution."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


def merge_time_intervals(intervals: List[Tuple[float, float]]) -> float:
    """Merge overlapping [start, end] spans to compute true Wall-Clock duration."""
    valid = [(s, e) for s, e in intervals if e >= s]
    if not valid:
        return 0.0
    valid.sort(key=lambda x: x[0])
    merged: List[List[float]] = [[valid[0][0], valid[0][1]]]
    for start, end in valid[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return round(sum(e - s for s, e in merged), 4)


@dataclass
class EarlyStopDecision:
    """Decision returned by BudgetController after a tool execution round."""

    should_stop: bool
    reason: str = ""
    remaining_token_ratio: float = 1.0
    consecutive_low_gain: int = 0


@dataclass
class _StageMetrics:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    calls: int = 0
    intervals: List[Tuple[float, float]] = field(default_factory=list)


class BudgetController:
    """Tracks real token/tool consumption, stage-level spans, and Information Gain Early Stopping."""

    def __init__(
        self,
        *,
        max_token_budget: int = 80000,
        max_tool_calls: int = 24,
        reserve_ratio: float = 0.15,
        min_new_evidence_per_round: int = 1,
        max_consecutive_low_gain: int = 2,
    ) -> None:
        self.max_token_budget = max(1000, max_token_budget)
        self.max_tool_calls = max(1, max_tool_calls)
        self.reserve_ratio = reserve_ratio
        self.min_new_evidence_per_round = min_new_evidence_per_round
        self.max_consecutive_low_gain = max_consecutive_low_gain

        self._lock = threading.Lock()
        self._start_ts = time.perf_counter()
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.tool_calls = 0
        self.early_stops_triggered = 0
        self._low_gain_streak: Dict[str, int] = {}
        self._stages: Dict[str, _StageMetrics] = {}

    @property
    def total_tokens(self) -> int:
        with self._lock:
            return self.prompt_tokens + self.completion_tokens

    def record_llm_usage(
        self,
        stage: str,
        response: Any,
        *,
        start_ts: Optional[float] = None,
        end_ts: Optional[float] = None,
        fallback_input_chars: int = 0,
    ) -> Tuple[int, int]:
        """Extract token usage from a LangChain AIMessage / response and attribute to a stage."""
        p_tok = 0
        c_tok = 0

        usage = getattr(response, "usage_metadata", None)
        if isinstance(usage, dict):
            p_tok = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
            c_tok = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)

        if p_tok == 0 and c_tok == 0:
            rm = getattr(response, "response_metadata", None) or {}
            tu = rm.get("token_usage") or rm.get("usage") or {}
            if isinstance(tu, dict):
                p_tok = int(tu.get("prompt_tokens") or tu.get("input_tokens") or 0)
                c_tok = int(tu.get("completion_tokens") or tu.get("output_tokens") or 0)

        if p_tok == 0 and c_tok == 0:
            # Conservative fallback estimate when model omits usage_metadata
            content = str(getattr(response, "content", "") or "")
            p_tok = max(1, fallback_input_chars // 3) if fallback_input_chars else 0
            c_tok = max(1, len(content) // 3) if content else 0

        with self._lock:
            self.prompt_tokens += p_tok
            self.completion_tokens += c_tok
            st = self._stages.setdefault(stage, _StageMetrics())
            st.prompt_tokens += p_tok
            st.completion_tokens += c_tok
            st.calls += 1
            if start_ts is not None and end_ts is not None:
                st.intervals.append((start_ts, end_ts))

        return p_tok, c_tok

    def record_tool_span(self, stage: str, start_ts: float, end_ts: float, count: int = 1) -> None:
        """Record tool execution span and increment tool call counter."""
        with self._lock:
            self.tool_calls += count
            st = self._stages.setdefault(stage, _StageMetrics())
            st.calls += count
            st.intervals.append((start_ts, end_ts))

    def evaluate_early_stop(
        self,
        worker_key: str,
        *,
        new_unique_evidence: int,
    ) -> EarlyStopDecision:
        """Evaluate whether a researcher should stop searching early and compress findings."""
        with self._lock:
            used_tokens = self.prompt_tokens + self.completion_tokens
            remaining_ratio = max(0.0, 1.0 - (used_tokens / self.max_token_budget))

            if remaining_ratio <= self.reserve_ratio:
                self.early_stops_triggered += 1
                return EarlyStopDecision(
                    should_stop=True,
                    reason=(
                        f"token_budget_reserve_reached "
                        f"(used={used_tokens}/{self.max_token_budget}, remaining={remaining_ratio:.1%})"
                    ),
                    remaining_token_ratio=round(remaining_ratio, 4),
                    consecutive_low_gain=self._low_gain_streak.get(worker_key, 0),
                )

            if self.tool_calls >= self.max_tool_calls:
                self.early_stops_triggered += 1
                return EarlyStopDecision(
                    should_stop=True,
                    reason=f"global_tool_budget_reached ({self.tool_calls}/{self.max_tool_calls})",
                    remaining_token_ratio=round(remaining_ratio, 4),
                    consecutive_low_gain=self._low_gain_streak.get(worker_key, 0),
                )

            if new_unique_evidence < self.min_new_evidence_per_round:
                streak = self._low_gain_streak.get(worker_key, 0) + 1
                self._low_gain_streak[worker_key] = streak
            else:
                self._low_gain_streak[worker_key] = 0
                streak = 0

            if streak >= self.max_consecutive_low_gain:
                self.early_stops_triggered += 1
                return EarlyStopDecision(
                    should_stop=True,
                    reason=(
                        f"information_gain_saturated "
                        f"(consecutive_low_gain_rounds={streak}, new_evidence={new_unique_evidence})"
                    ),
                    remaining_token_ratio=round(remaining_ratio, 4),
                    consecutive_low_gain=streak,
                )

            return EarlyStopDecision(
                should_stop=False,
                remaining_token_ratio=round(remaining_ratio, 4),
                consecutive_low_gain=streak,
            )

    def is_supervisor_budget_low(self) -> Tuple[bool, str]:
        """Check whether the supervisor should stop delegating new sub-agents and finalize."""
        with self._lock:
            used = self.prompt_tokens + self.completion_tokens
            remaining_ratio = max(0.0, 1.0 - (used / self.max_token_budget))
            if remaining_ratio <= self.reserve_ratio:
                return True, f"token_budget_low ({used}/{self.max_token_budget})"
            if self.tool_calls >= self.max_tool_calls:
                return True, f"tool_budget_reached ({self.tool_calls}/{self.max_tool_calls})"
            return False, ""

    def summary(self) -> Dict[str, Any]:
        """Return stage-attributed token consumption and merged Wall-Clock durations."""
        with self._lock:
            stage_breakdown: Dict[str, Any] = {}
            all_intervals: List[Tuple[float, float]] = []
            for name, st in self._stages.items():
                all_intervals.extend(st.intervals)
                wall_s = merge_time_intervals(st.intervals)
                cum_s = round(sum(max(0.0, e - s) for s, e in st.intervals), 4)
                stage_breakdown[name] = {
                    "calls": st.calls,
                    "prompt_tokens": st.prompt_tokens,
                    "completion_tokens": st.completion_tokens,
                    "total_tokens": st.prompt_tokens + st.completion_tokens,
                    "wall_clock_seconds": wall_s,
                    "cumulative_seconds": cum_s,
                }
            return {
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.prompt_tokens + self.completion_tokens,
                "max_token_budget": self.max_token_budget,
                "tool_calls": self.tool_calls,
                "early_stops_triggered": self.early_stops_triggered,
                "elapsed_wall_seconds": round(time.perf_counter() - self._start_ts, 3),
                "merged_active_seconds": merge_time_intervals(all_intervals),
                "stages": stage_breakdown,
            }
