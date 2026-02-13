"""
SokWatch RAG — Content Classifier

Multi-heuristic classifier that determines whether extracted text
is a **log file** or a **document** (prose, report, policy, etc.).

Used by the ChunkingEngine to route content to the correct
chunking strategy:
    - log → temporal windowed chunking (LogChunkingEngine)
    - document → semantic/recursive/fixed chunking (ChunkingEngine)
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

import structlog

from config import ClassificationSettings, get_settings
from ingestion.log_parsers import detect_log_parser

logger = structlog.get_logger(__name__)

# Known log file extensions
_LOG_EXTENSIONS = {".log", ".syslog"}

# Known document extensions (high confidence)
_DOC_EXTENSIONS = {
    ".pdf", ".docx", ".doc", ".pptx", ".ppt", ".xlsx",
    ".md", ".markdown", ".rst", ".html", ".htm",
}

# Timestamp patterns common across log formats
_TIMESTAMP_PATTERNS = [
    re.compile(r'\[\d{2}/\w{3}/\d{4}:\d{2}:\d{2}:\d{2}'),          # Apache/Sophos
    re.compile(r'\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}'),          # ISO 8601
    re.compile(r'\w{3}\s+\d+\s+\d{2}:\d{2}:\d{2}'),                  # Syslog
    re.compile(r'date=\d{4}-\d{2}-\d{2}'),                            # FortiGate
    re.compile(r'\d{4}/\d{2}/\d{2}\s+\d{2}:\d{2}:\d{2}'),            # Palo Alto
]


@dataclass
class ClassificationResult:
    """Result of content classification."""

    content_type: Literal["log", "document"]
    confidence: float  # 0.0 – 1.0
    reason: str


def classify_content(
    text: str,
    file_extension: str = "",
    settings: ClassificationSettings | None = None,
) -> ClassificationResult:
    """
    Determine if text content is log data or a document.

    Uses multiple heuristics scored against each other:
        1. Log parser match (strongest signal)
        2. Timestamp density
        3. Line length uniformity
        4. Repetitive structure
        5. File extension hint

    Args:
        text: The full extracted text content
        file_extension: Original file extension (e.g. ".log", ".pdf")
        settings: Classification settings (uses global config if None)

    Returns:
        ClassificationResult with content_type, confidence, and reason
    """
    settings = settings or get_settings().classification

    # Honour force override
    if settings.force_type in ("log", "document"):
        return ClassificationResult(
            content_type=settings.force_type,
            confidence=1.0,
            reason=f"forced via RAG_CLASSIFY_FORCE_TYPE={settings.force_type}",
        )

    lines = text.strip().split("\n")
    if len(lines) < 3:
        return ClassificationResult(
            content_type="document",
            confidence=0.6,
            reason="too few lines to classify — defaulting to document",
        )

    sample = [l for l in lines[: settings.sample_lines] if l.strip()]
    if not sample:
        return ClassificationResult(
            content_type="document",
            confidence=0.5,
            reason="no non-empty lines in sample",
        )

    scores: dict[str, float] = {"log": 0.0, "document": 0.0}
    reasons: list[str] = []

    # ─── Heuristic 1: Log parser match (strongest) ────────────
    parser = detect_log_parser(sample)
    if parser is not None:
        scores["log"] += 5.0
        reasons.append(f"parser={parser.name} matched")
    else:
        scores["document"] += 1.0

    # ─── Heuristic 2: Timestamp density ───────────────────────
    timestamp_lines = sum(
        1
        for line in sample
        if any(p.search(line) for p in _TIMESTAMP_PATTERNS)
    )
    timestamp_ratio = timestamp_lines / len(sample)

    if timestamp_ratio > 0.6:
        scores["log"] += 3.0
        reasons.append(f"timestamp_density={timestamp_ratio:.0%}")
    elif timestamp_ratio < 0.2:
        scores["document"] += 3.0

    # ─── Heuristic 3: Line length uniformity ──────────────────
    lengths = [len(line) for line in sample]
    if lengths:
        avg_len = sum(lengths) / len(lengths)
        if avg_len > 0:
            variance = sum((l - avg_len) ** 2 for l in lengths) / len(lengths)
            cv = (variance**0.5) / avg_len  # coefficient of variation

            if cv < 0.4:
                scores["log"] += 2.0
                reasons.append(f"line_uniformity=high (cv={cv:.2f})")
            else:
                scores["document"] += 2.0

    # ─── Heuristic 4: Repetitive structure ────────────────────
    first_tokens = [line.split()[0] if line.strip() else "" for line in sample]
    first_tokens = [t for t in first_tokens if t]
    if first_tokens:
        unique_ratio = len(set(first_tokens)) / len(first_tokens)
        if unique_ratio < 0.3:
            scores["log"] += 2.0
            reasons.append(f"repetitive_start=high (unique={unique_ratio:.0%})")
        elif unique_ratio > 0.7:
            scores["document"] += 1.0

    # ─── Heuristic 5: File extension hint ─────────────────────
    ext = file_extension.lower()
    if ext in _LOG_EXTENSIONS:
        scores["log"] += 2.0
        reasons.append(f"extension={ext}")
    elif ext in _DOC_EXTENSIONS:
        scores["document"] += 2.0
        reasons.append(f"extension={ext}")

    # ─── Decision ─────────────────────────────────────────────
    total = scores["log"] + scores["document"]
    if total == 0:
        content_type = "document"
        confidence = 0.5
    else:
        content_type = "log" if scores["log"] > scores["document"] else "document"
        confidence = max(scores.values()) / total

    result = ClassificationResult(
        content_type=content_type,
        confidence=round(confidence, 3),
        reason="; ".join(reasons) if reasons else "default",
    )

    logger.info(
        "content_classified",
        content_type=result.content_type,
        confidence=result.confidence,
        reason=result.reason,
        scores=scores,
    )
    return result
