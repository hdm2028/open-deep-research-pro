"""Zero-token programmatic citation auditing against the global Evidence Store."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Dict, List

from open_deep_research.retrieval.evidence_store import EvidenceStore, normalize_url

# Matches inline [E1], [E12], or grouped [E1, E2]
_EVIDENCE_BRACKET_RE = re.compile(r"\[((?:E\d+(?:\s*,\s*E\d+)*))\]")
# Matches raw HTTP(S) or local:// URLs in markdown
_URL_RE = re.compile(r"(?:https?://|local://)[^\s\)\]>\"']+")


@dataclass
class CitationAuditResult:
    """Structured audit report produced after final report generation."""

    total_evidence_in_store: int
    total_inline_citations: int
    unique_cited_ids: List[str]
    valid_cited_ids: List[str]
    hallucinated_ids: List[str]
    total_urls_in_report: int
    fabricated_urls: List[str]
    valid_citation_rate: float
    hallucination_count: int
    passed: bool

    def to_dict(self) -> Dict[str, object]:
        """Serialize audit report to JSON-compatible dictionary."""
        return asdict(self)


def extract_evidence_ids(report_text: str) -> List[str]:
    """Extract all [E#] evidence citations appearing in a markdown report."""
    found: List[str] = []
    for match in _EVIDENCE_BRACKET_RE.finditer(report_text or ""):
        group = match.group(1)
        for token in re.split(r"\s*,\s*", group):
            tok = token.strip().upper()
            if tok:
                found.append(tok)
    return found


def extract_urls(report_text: str) -> List[str]:
    """Extract all URLs/local URIs appearing in a markdown report."""
    urls: List[str] = []
    for m in _URL_RE.finditer(report_text or ""):
        u = m.group(0).rstrip(".,;:")
        urls.append(u)
    return urls


def audit_report_citations(
    report_text: str,
    evidence_store: EvidenceStore,
) -> CitationAuditResult:
    """Verify every [E#] citation and URL in the generated report against the EvidenceStore."""
    valid_id_set = evidence_store.valid_ids()
    valid_uri_set = evidence_store.valid_uris()

    raw_ids = extract_evidence_ids(report_text)
    unique_ids = list(dict.fromkeys(raw_ids))
    valid_ids = [eid for eid in unique_ids if eid in valid_id_set]
    hallucinated_ids = [eid for eid in unique_ids if eid not in valid_id_set]

    raw_urls = extract_urls(report_text)
    unique_urls = list(dict.fromkeys(raw_urls))
    fabricated_urls: List[str] = []
    for u in unique_urls:
        norm = normalize_url(u)
        if norm and norm not in valid_uri_set:
            # Also tolerate base doc URI match when report drops #cN fragment
            base_match = any(v.startswith(norm) or norm.startswith(v) for v in valid_uri_set)
            if not base_match:
                fabricated_urls.append(u)

    total_checks = len(unique_ids) + len(fabricated_urls)
    hallucination_count = len(hallucinated_ids) + len(fabricated_urls)

    if len(unique_ids) == 0 and len(valid_id_set) > 0:
        # Report cited zero evidence IDs even though store had evidence
        valid_rate = 0.0 if len(unique_urls) == 0 else max(
            0.0, (len(unique_urls) - len(fabricated_urls)) / max(1, len(unique_urls))
        )
    elif total_checks == 0:
        valid_rate = 1.0
    else:
        valid_rate = round(len(valid_ids) / total_checks, 4)

    passed = (hallucination_count == 0) and (len(valid_ids) > 0 or len(valid_id_set) == 0)

    return CitationAuditResult(
        total_evidence_in_store=len(valid_id_set),
        total_inline_citations=len(raw_ids),
        unique_cited_ids=unique_ids,
        valid_cited_ids=valid_ids,
        hallucinated_ids=hallucinated_ids,
        total_urls_in_report=len(unique_urls),
        fabricated_urls=fabricated_urls,
        valid_citation_rate=valid_rate,
        hallucination_count=hallucination_count,
        passed=passed,
    )


def build_citation_repair_prompt(
    original_report: str,
    audit: CitationAuditResult,
    evidence_store: EvidenceStore,
) -> str:
    """Build a targeted single-pass repair prompt when citation hallucinations are detected."""
    issues = []
    if audit.hallucinated_ids:
        issues.append(f"- Non-existent evidence IDs cited: {', '.join(audit.hallucinated_ids)}")
    if audit.fabricated_urls:
        issues.append(f"- Unverified/fabricated URLs found: {', '.join(audit.fabricated_urls[:10])}")
    if not audit.valid_cited_ids and audit.total_evidence_in_store > 0:
        issues.append("- Report did not include inline [E#] citations from the Evidence Catalog.")

    catalog = evidence_store.render_registry_for_prompt(max_items=60, max_snippet_chars=200)
    issue_block = "\n".join(issues)

    return (
        "You are performing a strict citation verification repair on a research report.\n\n"
        "<DetectedCitationIssues>\n"
        f"{issue_block}\n"
        "</DetectedCitationIssues>\n\n"
        "<Rules>\n"
        "1. Preserve the report's language, structure, and valid analysis.\n"
        "2. ONLY cite evidence IDs that strictly exist in <GlobalEvidenceCatalog> using [E#] format.\n"
        "3. Remove or rewrite any unsupported claim or unverified URL that cannot be grounded in the catalog.\n"
        "4. End with a '### Sources' section listing ONLY the cited [E#] entries with their exact verbatim URI from the catalog.\n"
        "5. Output ONLY the repaired Markdown report with no meta commentary.\n"
        "</Rules>\n\n"
        f"{catalog}\n\n"
        "<OriginalReport>\n"
        f"{original_report}\n"
        "</OriginalReport>"
    )
