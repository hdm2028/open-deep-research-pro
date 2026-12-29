"""Long-horizon context engineering: query deduplication and budget/early-stopping control."""

from open_deep_research.context.budget_controller import (
    BudgetController,
    EarlyStopDecision,
    merge_time_intervals,
)
from open_deep_research.context.observation_masking import mask_stale_observations
from open_deep_research.context.query_dedup import DedupLookupResult, QueryDedupRegistry

__all__ = [
    "BudgetController",
    "DedupLookupResult",
    "EarlyStopDecision",
    "QueryDedupRegistry",
    "mask_stale_observations",
    "merge_time_intervals",
]
