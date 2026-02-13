"""
SokWatch RAG — Chunking Engine

Splits extracted text into overlapping chunks suitable for embedding.
Supports semantic, recursive, and fixed-size strategies for documents,
and temporal windowed chunking for log files.

Automatic content classification routes logs vs documents to the
appropriate chunking strategy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import structlog

from config import ChunkSettings, ClassificationSettings, LogChunkSettings, get_settings

logger = structlog.get_logger(__name__)


@dataclass
class TextChunk:
    """A chunk of text with metadata for embedding."""

    text: str
    chunk_index: int
    start_char: int
    end_char: int
    metadata: dict[str, str | int] = field(default_factory=dict)

    @property
    def token_estimate(self) -> int:
        """Rough token estimate (1 token ≈ 4 chars for English)."""
        return len(self.text) // 4


class ChunkingEngine:
    """
    Splits text into chunks using configurable strategies.

    Strategies:
        - fixed: Split every N tokens (char-estimated) with overlap
        - recursive: Split by paragraph → sentence → word boundaries
        - semantic: (placeholder) Future: split by semantic similarity
    """

    def __init__(
        self,
        settings: ChunkSettings | None = None,
        log_settings: LogChunkSettings | None = None,
        classify_settings: ClassificationSettings | None = None,
    ) -> None:
        _s = get_settings()
        self.settings = settings or _s.chunk
        self.log_settings = log_settings or _s.log_chunk
        self.classify_settings = classify_settings or _s.classification
        self._chars_per_chunk = self.settings.size * 4  # rough token→char
        self._chars_overlap = self.settings.overlap * 4

    def chunk(
        self,
        text: str,
        strategy: Literal["semantic", "recursive", "fixed"] | None = None,
        content_type: Literal["log", "document"] | None = None,
        file_extension: str = "",
        extra_metadata: dict[str, str | int] | None = None,
    ) -> list[TextChunk]:
        """
        Split text into chunks using the appropriate strategy.

        If content_type is not specified and auto-classification is enabled,
        the engine will detect whether the text is log data or a document
        and route to the correct strategy automatically.

        Args:
            text: The full text to split
            strategy: Override the default document chunking strategy
            content_type: Explicit log/document classification
            file_extension: Original file extension for classification hints
            extra_metadata: Additional metadata to attach to each chunk

        Returns:
            List of TextChunk objects
        """
        if not text or not text.strip():
            return []

        # ── Auto-classify if needed ────────────────────────────
        if content_type is None and self.classify_settings.auto_classify:
            from ingestion.content_classifier import classify_content

            result = classify_content(
                text,
                file_extension=file_extension,
                settings=self.classify_settings,
            )
            content_type = result.content_type
            logger.info(
                "auto_classified",
                content_type=content_type,
                confidence=result.confidence,
                reason=result.reason,
            )

        # ── Route to log chunker ───────────────────────────────
        if content_type == "log":
            from ingestion.log_chunker import LogChunkingEngine

            log_engine = LogChunkingEngine(self.log_settings)
            return log_engine.chunk(text, extra_metadata=extra_metadata)

        # ── Document chunking (existing strategies) ────────────
        strategy = strategy or self.settings.strategy
        logger.info(
            "chunking_text",
            text_length=len(text),
            strategy=strategy,
            chunk_size=self.settings.size,
            overlap=self.settings.overlap,
        )

        if strategy == "fixed":
            chunks = self._fixed_chunk(text)
        elif strategy == "recursive":
            chunks = self._recursive_chunk(text)
        elif strategy == "semantic":
            # Semantic chunking falls back to recursive for now
            # TODO: Implement true semantic chunking with embedding similarity
            chunks = self._recursive_chunk(text)
        else:
            raise ValueError(f"Unknown chunking strategy: {strategy}")

        # Attach extra metadata to all chunks
        if extra_metadata:
            for chunk in chunks:
                chunk.metadata.update(extra_metadata)

        # Tag as document content
        for chunk in chunks:
            chunk.metadata.setdefault("content_type", "document")

        logger.info("chunking_complete", num_chunks=len(chunks), strategy=strategy)
        return chunks

    def _fixed_chunk(self, text: str) -> list[TextChunk]:
        """Split text into fixed-size character windows with overlap."""
        chunks: list[TextChunk] = []
        start = 0
        idx = 0

        while start < len(text):
            end = min(start + self._chars_per_chunk, len(text))

            # Try to break at a natural boundary (newline or period)
            if end < len(text):
                for boundary_char in ["\n\n", "\n", ". ", " "]:
                    boundary = text.rfind(boundary_char, start + self._chars_per_chunk // 2, end)
                    if boundary != -1:
                        end = boundary + len(boundary_char)
                        break

            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(
                    TextChunk(
                        text=chunk_text,
                        chunk_index=idx,
                        start_char=start,
                        end_char=end,
                    )
                )
                idx += 1

            # Move forward, keeping overlap
            start = end - self._chars_overlap
            if start <= chunks[-1].start_char if chunks else 0:
                start = end  # Prevent infinite loop

        return chunks

    def _recursive_chunk(self, text: str) -> list[TextChunk]:
        """
        Recursively split text by paragraph → sentence → word boundaries.
        Tries the most natural split first, then falls back to finer splits.
        """
        separators = ["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " "]
        raw_chunks = self._recursive_split(text, separators, self._chars_per_chunk)

        # Merge small chunks and split oversized ones
        merged = self._merge_small_chunks(raw_chunks)

        chunks: list[TextChunk] = []
        offset = 0
        for idx, chunk_text in enumerate(merged):
            chunk_text = chunk_text.strip()
            if chunk_text:
                start = text.find(chunk_text, offset)
                if start == -1:
                    start = offset
                chunks.append(
                    TextChunk(
                        text=chunk_text,
                        chunk_index=idx,
                        start_char=start,
                        end_char=start + len(chunk_text),
                    )
                )
                offset = start + len(chunk_text)

        return chunks

    def _recursive_split(
        self, text: str, separators: list[str], max_size: int
    ) -> list[str]:
        """Recursively split using the first applicable separator."""
        if len(text) <= max_size:
            return [text]

        for sep in separators:
            if sep in text:
                parts = text.split(sep)
                result: list[str] = []
                current = ""

                for part in parts:
                    candidate = f"{current}{sep}{part}" if current else part
                    if len(candidate) <= max_size:
                        current = candidate
                    else:
                        if current:
                            result.append(current)
                        # If single part is still too large, recurse with next separator
                        if len(part) > max_size:
                            remaining_seps = separators[separators.index(sep) + 1:]
                            if remaining_seps:
                                result.extend(
                                    self._recursive_split(part, remaining_seps, max_size)
                                )
                            else:
                                # Last resort: hard split
                                for i in range(0, len(part), max_size):
                                    result.append(part[i:i + max_size])
                        else:
                            current = part

                if current:
                    result.append(current)

                return result

        # No separator found, hard split
        return [text[i:i + max_size] for i in range(0, len(text), max_size)]

    def _merge_small_chunks(self, chunks: list[str]) -> list[str]:
        """Merge chunks that are too small (< 25% of target size)."""
        min_size = self._chars_per_chunk // 4
        merged: list[str] = []
        buffer = ""

        for chunk in chunks:
            if not chunk.strip():
                continue

            candidate = f"{buffer}\n\n{chunk}" if buffer else chunk

            if len(candidate) <= self._chars_per_chunk:
                buffer = candidate
            else:
                if buffer:
                    merged.append(buffer)
                buffer = chunk

        if buffer:
            # If the last buffer is very small, merge with previous
            if len(buffer) < min_size and merged:
                merged[-1] = f"{merged[-1]}\n\n{buffer}"
            else:
                merged.append(buffer)

        return merged
