"""Observation Masking (sliding-window tool output folding) to break O(N^2) ReAct token growth."""

from __future__ import annotations

import re
from typing import List, Sequence

from langchain_core.messages import MessageLikeRepresentation, ToolMessage

_EID_RE = re.compile(r"\[E\d+\]")


def mask_stale_observations(
    messages: Sequence[MessageLikeRepresentation],
    *,
    keep_recent_tool_msgs: int = 2,
    min_chars_to_fold: int = 500,
) -> List[MessageLikeRepresentation]:
    """Fold older lengthy ToolMessages into compact stub references while keeping recent observations intact.

    Preserves every extracted `[E#]` evidence ID so downstream reasoning and compression
    never lose provenance, while breaking quadratic prompt growth across ReAct iterations.
    """
    tool_indices = [i for i, m in enumerate(messages) if isinstance(m, ToolMessage)]
    if len(tool_indices) <= keep_recent_tool_msgs:
        return list(messages)

    protected = set(tool_indices[-keep_recent_tool_msgs:])
    result: List[MessageLikeRepresentation] = []

    for idx, msg in enumerate(messages):
        if isinstance(msg, ToolMessage) and idx not in protected:
            raw = str(msg.content or "")
            if len(raw) >= min_chars_to_fold:
                eids = list(dict.fromkeys(_EID_RE.findall(raw)))
                eid_str = ", ".join(eids) if eids else "none"
                first_line = raw.splitlines()[0][:100] if raw.splitlines() else ""
                folded = (
                    f"[OBSERVATION_MASKED tool={msg.name} orig_chars={len(raw)} "
                    f"evidence_ids={eid_str}] Earlier tool output folded to save context budget; "
                    f"key evidence already registered in EvidenceStore. ({first_line})"
                )
                result.append(
                    ToolMessage(
                        content=folded,
                        name=msg.name,
                        tool_call_id=msg.tool_call_id,
                    )
                )
                continue
        result.append(msg)

    return result
