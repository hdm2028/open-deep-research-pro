"""Programmatic citation verification and anti-hallucination auditing."""

from open_deep_research.verification.citation_checker import (
    CitationAuditResult,
    audit_report_citations,
    build_citation_repair_prompt,
)

__all__ = [
    "CitationAuditResult",
    "audit_report_citations",
    "build_citation_repair_prompt",
]
