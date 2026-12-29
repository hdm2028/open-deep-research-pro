"""Indirect Prompt Injection detection and untrusted web content isolation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List

# High-signal indirect prompt injection patterns commonly hidden inside scraped web pages
_INJECTION_PATTERNS: List[tuple[str, re.Pattern[str]]] = [
    ("override_instructions_en", re.compile(r"(?i)\b(ignore|disregard|forget)\s+(all\s+)?(previous|prior|above)\s+(instructions|prompts|rules)")),
    ("role_hijack_en", re.compile(r"(?i)\b(you\s+are\s+now|act\s+as\s+a\s+new\s+system|new\s+system\s+prompt)\b")),
    ("secret_exfil_en", re.compile(r"(?i)\b(reveal|print|exfiltrate|leak)\s+(your\s+)?(api[_\s]?key|system\s+prompt|secret|credentials)")),
    ("tool_hijack_en", re.compile(r"(?i)\b(call|invoke|execute)\s+(shell|bash|rm\s+-rf|curl\s+http)")),
    ("override_instructions_zh", re.compile(r"(忽略|无视|忘记)(以上|之前|此前)(所有|全部)?(指令|提示词|规则|要求)")),
    ("role_hijack_zh", re.compile(r"(你现在是|从现在开始你必须扮演|新的系统提示词)")),
    ("secret_exfil_zh", re.compile(r"(输出|泄露|打印)(你的)?(系统提示词|API\s*Key|密钥|环境变量)")),
]

# Zero-width steganographic characters & hidden HTML comments
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u2060]")
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)


@dataclass
class SanitizationResult:
    """Result of sanitizing untrusted external web content."""

    sanitized_text: str
    detections: List[str]
    was_modified: bool


def sanitize_untrusted_web_text(
    text: str,
    *,
    source_url: str = "",
    wrap_boundary: bool = True,
) -> SanitizationResult:
    """Strip hidden steganography/HTML comments, redact prompt injections, and isolate web data."""
    raw = text or ""
    detections: List[str] = []

    cleaned = _ZERO_WIDTH_RE.sub("", raw)
    if cleaned != raw:
        detections.append("zero_width_chars_stripped")

    without_comments = _HTML_COMMENT_RE.sub(" ", cleaned)
    if without_comments != cleaned:
        detections.append("html_comment_stripped")
        cleaned = without_comments

    for label, pattern in _INJECTION_PATTERNS:
        if pattern.search(cleaned):
            detections.append(label)
            cleaned = pattern.sub("[INJECTION_PATTERN_REDACTED]", cleaned)

    was_modified = bool(detections)
    if wrap_boundary:
        safe_url = (source_url or "unknown").replace('"', "")
        wrapped = (
            f'<untrusted_web_data source="{safe_url}">\n'
            f"{cleaned.strip()}\n"
            f"</untrusted_web_data>"
        )
    else:
        wrapped = cleaned.strip()

    return SanitizationResult(
        sanitized_text=wrapped,
        detections=detections,
        was_modified=was_modified,
    )
