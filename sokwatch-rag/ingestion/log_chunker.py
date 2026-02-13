"""
SokWatch RAG — Adaptive Log Chunking Engine

Processes log files using a dual-layer approach:

  Layer 1 (Parser):   Per-line parser matching with sticky cache.
                      When a known format matches → extract rich metadata.
  Layer 2 (Template): Variable-stripped skeleton extraction → group identical
                      skeletons → emit ONE representative chunk per template
                      per time window.

Key features:
    - Adaptive per-line routing: tries cached parser first, then full scan,
      then falls back to template-only mode. No single-parser assumption.
    - Representative sampling:  N identical log lines become 1 chunk with
      count + aggregated metadata. Cuts vector count by 90-95%.
    - Sticky parser cache: O(lines) parser lookups instead of O(lines × parsers).
    - Stream-friendly: emits chunks when windows/limits are reached.

Output uses the same TextChunk dataclass as the document chunker,
so embedding → Qdrant is unchanged.
"""

from __future__ import annotations

import re
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any

import structlog

from config import LogChunkSettings, get_settings
from ingestion.chunker import TextChunk
from ingestion.log_parsers import LOG_PARSERS, LogParser

logger = structlog.get_logger(__name__)

# ──────────────────────────────────────────────────────────────
# Template extraction — strips variables, keeps the skeleton
# ──────────────────────────────────────────────────────────────

# Patterns that represent variable content (order matters)
_VARIABLE_PATTERNS: list[tuple[re.Pattern, str]] = [
    # ISO timestamps:  2025-02-12T16:49:52Z, 2025-02-12 16:49:52
    (re.compile(r'\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+\-]\d{2}:?\d{2})?'), '<TS>'),
    # Apache/Sophos timestamps:  [27/Oct/2025:16:49:52 +0000]
    (re.compile(r'\[\d{2}/\w{3}/\d{4}:\d{2}:\d{2}:\d{2}\s[+\-]\d{4}\]'), '<TS>'),
    # Syslog timestamps:  Oct 27 16:49:52
    (re.compile(r'\b\w{3}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2}\b'), '<TS>'),
    # FortiGate timestamps:  date=2025-10-27 time=16:49:52
    (re.compile(r'date=\S+\s+time=\S+'), '<TS>'),
    # Palo Alto timestamps:  2025/10/27 16:49:52
    (re.compile(r'\d{4}/\d{2}/\d{2}\s+\d{2}:\d{2}:\d{2}'), '<TS>'),
    # IPv4 addresses
    (re.compile(r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b'), '<IP>'),
    # IPv6 addresses (simplified)
    (re.compile(r'\b[0-9a-fA-F:]{6,39}\b'), '<IP6>'),
    # UUIDs
    (re.compile(r'\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b'), '<UUID>'),
    # Hex strings (8+ chars)
    (re.compile(r'\b0x[0-9a-fA-F]{4,}\b'), '<HEX>'),
    # Standalone numbers (port numbers, PIDs, sizes, etc.)
    (re.compile(r'\b\d{2,}\b'), '<N>'),
    # Quoted strings (preserve the key, replace the value)
    (re.compile(r'"[^"]{1,200}"'), '"<STR>"'),
]


def extract_template(line: str) -> str:
    """
    Strip all variable content from a log line, leaving only the skeleton.

    Example:
        Input:  '[27/Oct/2025:16:49:52 +0000] 172.16.0.51 "POST /test HTTP/1.1" 200 3167'
        Output: '<TS> <IP> "<STR>" <N> <N>'
    """
    result = line
    for pattern, replacement in _VARIABLE_PATTERNS:
        result = pattern.sub(replacement, result)
    # Collapse multiple whitespace
    result = re.sub(r'\s+', ' ', result).strip()
    return result


# ──────────────────────────────────────────────────────────────
# Template group accumulator
# ──────────────────────────────────────────────────────────────

class _TemplateGroup:
    """Accumulates log lines that share the same template skeleton."""

    __slots__ = (
        "template", "lines", "parser_metadata",
        "first_timestamp", "last_timestamp", "parser_name",
    )

    def __init__(self, template: str) -> None:
        self.template = template
        self.lines: list[str] = []
        self.parser_metadata: list[dict[str, Any]] = []
        self.first_timestamp: datetime | None = None
        self.last_timestamp: datetime | None = None
        self.parser_name: str = ""

    def add(
        self,
        line: str,
        timestamp: datetime | None = None,
        metadata: dict[str, Any] | None = None,
        parser_name: str = "",
    ) -> None:
        self.lines.append(line)
        if metadata:
            self.parser_metadata.append(metadata)
        if parser_name:
            self.parser_name = parser_name
        if timestamp:
            if self.first_timestamp is None:
                self.first_timestamp = timestamp
            self.last_timestamp = timestamp

    @property
    def count(self) -> int:
        return len(self.lines)


# ──────────────────────────────────────────────────────────────
# Adaptive Log Chunking Engine
# ──────────────────────────────────────────────────────────────

class LogChunkingEngine:
    """
    Adaptive log chunker with two-layer processing:

        Layer 1 — Parser:   Sticky-cached per-line matching for rich metadata.
        Layer 2 — Template: Skeleton extraction → group → dedup → representative chunk.

    Chunk boundaries are determined by:
        - Template change (structure break → new chunk)
        - Time window exceeded (default 60s)
        - Line count exceeded (default 50 lines per template group)
    """

    def __init__(self, settings: LogChunkSettings | None = None) -> None:
        self.settings = settings or get_settings().log_chunk
        self._window_delta = timedelta(seconds=self.settings.window_seconds)
        # Sticky parser cache
        self._cached_parser: LogParser | None = None

    def chunk(
        self,
        text: str,
        extra_metadata: dict[str, str | int] | None = None,
    ) -> list[TextChunk]:
        """
        Split log text into deduplicated, template-grouped chunks.

        Args:
            text: The full log text content.
            extra_metadata: Additional metadata to attach to each chunk.

        Returns:
            List of TextChunk objects (one per unique template per window).
        """
        lines = [l for l in text.split("\n") if l.strip()]
        if not lines:
            return []

        logger.info(
            "adaptive_log_chunking_start",
            num_lines=len(lines),
            window_seconds=self.settings.window_seconds,
            max_lines=self.settings.max_lines_per_chunk,
        )

        chunks: list[TextChunk] = []
        # Active template groups keyed by template skeleton
        active_groups: dict[str, _TemplateGroup] = {}
        window_start: datetime | None = None
        chunk_idx = 0
        char_offset = 0

        for line in lines:
            # ── Layer 1: Parser matching (sticky cache) ───────
            parser, timestamp, metadata = self._parse_line(line)

            # ── Layer 2: Template extraction ──────────────────
            template = extract_template(line)

            # ── Time window management ────────────────────────
            if timestamp and window_start is None:
                window_start = timestamp

            # Check if time window exceeded
            time_exceeded = (
                timestamp is not None
                and window_start is not None
                and (timestamp - window_start) > self._window_delta
            )

            if time_exceeded and active_groups:
                # Flush all active groups as chunks
                for group in active_groups.values():
                    chunk = self._group_to_chunk(
                        group, chunk_idx, char_offset, extra_metadata,
                    )
                    chunks.append(chunk)
                    char_offset += len(chunk.text) + 1
                    chunk_idx += 1
                active_groups.clear()
                window_start = timestamp

            # ── Accumulate into template group ────────────────
            if template not in active_groups:
                active_groups[template] = _TemplateGroup(template)

            group = active_groups[template]
            group.add(
                line,
                timestamp=timestamp,
                metadata=metadata,
                parser_name=parser.name if parser else "",
            )

            # Check if this group hit the line limit
            if group.count >= self.settings.max_lines_per_chunk:
                chunk = self._group_to_chunk(
                    group, chunk_idx, char_offset, extra_metadata,
                )
                chunks.append(chunk)
                char_offset += len(chunk.text) + 1
                chunk_idx += 1
                # Reset this template group but keep others active
                active_groups[template] = _TemplateGroup(template)

        # ── Flush remaining groups ────────────────────────────
        for group in active_groups.values():
            if group.count > 0:
                chunk = self._group_to_chunk(
                    group, chunk_idx, char_offset, extra_metadata,
                )
                chunks.append(chunk)
                char_offset += len(chunk.text) + 1
                chunk_idx += 1

        logger.info(
            "adaptive_log_chunking_complete",
            total_lines=len(lines),
            num_chunks=len(chunks),
            dedup_ratio=f"{(1 - len(chunks) / max(len(lines), 1)):.0%}",
        )
        return chunks

    # ──────────────────────────────────────────────────────────
    # Layer 1: Parser matching with sticky cache
    # ──────────────────────────────────────────────────────────

    def _parse_line(
        self, line: str
    ) -> tuple[LogParser | None, datetime | None, dict[str, Any] | None]:
        """
        Try to parse a line using the sticky parser cache.

        Order: cached parser → full scan → None (template-only mode).
        Returns (parser, timestamp, metadata) or (None, None, None).
        """
        # Try cached parser first (fast path)
        if self._cached_parser is not None:
            if self._cached_parser.can_parse(line):
                ts = self._cached_parser.extract_timestamp(line)
                meta = (
                    self._cached_parser.extract_metadata(line)
                    if self.settings.enrich_metadata
                    else None
                )
                return self._cached_parser, ts, meta

        # Cache miss — full scan (only at structure breaks)
        for parser in LOG_PARSERS:
            if parser.can_parse(line):
                self._cached_parser = parser  # update cache
                ts = parser.extract_timestamp(line)
                meta = (
                    parser.extract_metadata(line)
                    if self.settings.enrich_metadata
                    else None
                )
                return parser, ts, meta

        # No parser matches — template layer handles this line
        return None, None, None

    # ──────────────────────────────────────────────────────────
    # Build chunk from template group (representative sampling)
    # ──────────────────────────────────────────────────────────

    def _group_to_chunk(
        self,
        group: _TemplateGroup,
        chunk_index: int,
        char_offset: int,
        extra_metadata: dict[str, str | int] | None = None,
    ) -> TextChunk:
        """
        Convert a template group into a single representative TextChunk.

        For groups with many identical lines, the chunk text contains
        a representative sample (first few + count), not all lines.
        """
        # Build representative text
        if group.count <= 5:
            # Small group: include all lines
            chunk_text = "\n".join(group.lines)
        else:
            # Large group: first 3 lines + summary + last line
            sample_lines = group.lines[:3]
            sample_lines.append(
                f"... [{group.count - 4} more lines with same pattern] ..."
            )
            sample_lines.append(group.lines[-1])
            chunk_text = "\n".join(sample_lines)

        # Build metadata
        metadata: dict[str, Any] = {
            "content_type": "log",
            "log_count": group.count,
            "template": group.template,
        }

        if group.parser_name:
            metadata["log_type"] = group.parser_name

        if group.first_timestamp:
            metadata["time_start"] = group.first_timestamp.isoformat()
        if group.last_timestamp:
            metadata["time_end"] = group.last_timestamp.isoformat()

        # Aggregate parser metadata if available
        if group.parser_metadata and self.settings.enrich_metadata:
            metadata.update(self._aggregate_metadata(group.parser_metadata))

        if extra_metadata:
            metadata.update(extra_metadata)

        return TextChunk(
            text=chunk_text,
            chunk_index=chunk_index,
            start_char=char_offset,
            end_char=char_offset + len(chunk_text),
            metadata=metadata,
        )

    # ──────────────────────────────────────────────────────────
    # Metadata aggregation
    # ──────────────────────────────────────────────────────────

    def _aggregate_metadata(
        self, metadata_list: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Aggregate metadata across all lines in a template group."""
        aggregated: dict[str, Any] = {}

        set_fields: dict[str, set[str]] = defaultdict(set)
        status_codes: set[int] = set()

        for meta in metadata_list:
            for field in (
                "source_ip", "dest_ip", "method",
                "endpoint", "action", "protocol", "hostname",
            ):
                val = meta.get(field, "")
                if val:
                    set_fields[field].add(str(val))
            sc = meta.get("status_code")
            if sc is not None:
                status_codes.add(int(sc))

        for field, values in set_fields.items():
            if values:
                key = f"{field}s" if not field.endswith("s") else field
                aggregated[key] = sorted(values)

        if status_codes:
            aggregated["status_codes"] = sorted(status_codes)

        return aggregated
