"""
SokWatch RAG — Query Router & Hybrid Merger

Classifies user intent and routes queries to the appropriate pipeline:
- Unstructured (Vector RAG) for document questions
- Structured (Text-to-SQL) for database questions
- Hybrid for questions spanning both
- Correlation for entity-based cross-source lookups
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import structlog

from config import get_settings
from pipelines.correlation import CorrelationEngine, CorrelationResult
from pipelines.entity_extractor import extract_entities, has_correlation_entities
from pipelines.text_to_sql import SQLQueryResult, TextToSQLPipeline
from pipelines.unstructured_rag import (
    RAGQueryResult,
    UnstructuredQueryPipeline,
)

logger = structlog.get_logger(__name__)


class QueryIntent(str, Enum):
    UNSTRUCTURED = "unstructured"
    STRUCTURED = "structured"
    HYBRID = "hybrid"
    CORRELATION = "correlation"


@dataclass
class HybridResult:
    """Combined result from both pipelines."""

    query: str
    intent: QueryIntent
    unstructured_result: RAGQueryResult | None = None
    structured_result: SQLQueryResult | None = None
    correlation_result: CorrelationResult | None = None
    merged_answer: str = ""
    sources: list[dict[str, Any]] = field(default_factory=list)


# ──────────────────────────────────────────────────────────────
# Intent Classification
# ──────────────────────────────────────────────────────────────

# Keywords that hint at unstructured document queries
_UNSTRUCTURED_KEYWORDS = [
    "document", "file", "uploaded", "report", "pdf", "notes",
    "policy", "procedure", "guideline", "manual", "playbook",
    "what does the document say", "in the file", "according to",
    "summary of", "content of",
]

# Keywords that hint at structured database queries
_STRUCTURED_KEYWORDS = [
    "how many", "count", "total", "average", "top",
    "alerts", "events", "logs", "detections", "ioc",
    "firewall", "evtx", "pcap", "analysis",
    "between", "last hour", "last day", "last week",
    "severity", "critical", "high", "source ip", "destination",
    "group by", "trending", "statistics",
]


def classify_intent(question: str) -> QueryIntent:
    """
    Classify user question into unstructured, structured, hybrid, or correlation.

    Correlation takes priority when the query contains security entities
    (IPs, hashes, domains, CVEs) — these are best served by cross-source lookup.
    """
    # Check for correlation entities first (highest priority)
    if has_correlation_entities(question):
        return QueryIntent.CORRELATION

    q = question.lower()
    unstructured_score = sum(1 for kw in _UNSTRUCTURED_KEYWORDS if kw in q)
    structured_score = sum(1 for kw in _STRUCTURED_KEYWORDS if kw in q)

    logger.info(
        "intent_classified",
        question=question[:80],
        unstructured_score=unstructured_score,
        structured_score=structured_score,
    )

    if unstructured_score > 0 and structured_score > 0:
        return QueryIntent.HYBRID
    elif unstructured_score > structured_score:
        return QueryIntent.UNSTRUCTURED
    elif structured_score > 0:
        return QueryIntent.STRUCTURED
    else:
        # Default to structured (more common in a SOC)
        return QueryIntent.STRUCTURED


# ──────────────────────────────────────────────────────────────
# Query Router
# ──────────────────────────────────────────────────────────────

class QueryRouter:
    """
    Routes questions to the correct pipeline and merges results.

    Usage:
        router = QueryRouter()
        result = router.query("How many critical alerts?", org_id="org1", project_id="proj1")
    """

    def __init__(self) -> None:
        self._unstructured: UnstructuredQueryPipeline | None = None
        self._structured: TextToSQLPipeline | None = None
        self._correlator: CorrelationEngine | None = None

    @property
    def unstructured(self) -> UnstructuredQueryPipeline:
        if self._unstructured is None:
            self._unstructured = UnstructuredQueryPipeline()
        return self._unstructured

    @property
    def structured(self) -> TextToSQLPipeline:
        if self._structured is None:
            self._structured = TextToSQLPipeline()
        return self._structured

    @property
    def correlator(self) -> CorrelationEngine:
        if self._correlator is None:
            self._correlator = CorrelationEngine()
        return self._correlator

    def query(
        self,
        question: str,
        org_id: str,
        project_id: str,
        force_intent: QueryIntent | None = None,
        sources: list[str] | None = None,
    ) -> HybridResult:
        """
        Route a question to the appropriate pipeline(s).

        Args:
            question: Natural language question
            org_id: Organization ID (mandatory)
            project_id: Project ID (mandatory)
            force_intent: Override auto-classification
            sources: For correlation, optional list of sources to query
                     ('qdrant', 'postgresql', 'questdb', 'clickhouse').

        Returns:
            HybridResult with answers from relevant pipeline(s)
        """
        intent = force_intent or classify_intent(question)

        logger.info(
            "routing_query",
            intent=intent.value,
            question=question[:100],
            org_id=org_id,
        )

        result = HybridResult(query=question, intent=intent)

        # Correlation intent: fan-out to all sources via CorrelationEngine
        if intent == QueryIntent.CORRELATION:
            try:
                result.correlation_result = self.correlator.correlate(
                    question, org_id, project_id, sources=sources,
                )
                result.merged_answer = result.correlation_result.answer
                result.sources = self._collect_correlation_sources(
                    result.correlation_result
                )
            except Exception as e:
                logger.error("correlation_pipeline_error", error=str(e))
                result.merged_answer = f"Correlation failed: {e}"
            return result

        if intent in (QueryIntent.UNSTRUCTURED, QueryIntent.HYBRID):
            try:
                result.unstructured_result = self.unstructured.query(
                    question, org_id, project_id
                )
            except Exception as e:
                logger.error("unstructured_pipeline_error", error=str(e))

        if intent in (QueryIntent.STRUCTURED, QueryIntent.HYBRID):
            try:
                result.structured_result = self.structured.query(
                    question, org_id, project_id
                )
            except Exception as e:
                logger.error("structured_pipeline_error", error=str(e))

        # Merge results
        result.merged_answer = self._merge_answers(result)
        result.sources = self._collect_sources(result)

        return result

    def _merge_answers(self, result: HybridResult) -> str:
        """Merge answers from both pipelines into a single response."""
        parts: list[str] = []

        if result.unstructured_result and result.unstructured_result.answer:
            parts.append(result.unstructured_result.answer)

        if result.structured_result and result.structured_result.natural_language_answer:
            parts.append(result.structured_result.natural_language_answer)

        if not parts:
            return "I couldn't find relevant information to answer your question."

        if len(parts) == 1:
            return parts[0]

        # For hybrid, synthesize with LLM if available
        if result.intent == QueryIntent.HYBRID:
            return self._synthesize_hybrid(result.query, parts)

        return parts[0]

    def _synthesize_hybrid(self, question: str, parts: list[str]) -> str:
        """Use LLM to synthesize a hybrid answer from both pipelines."""
        settings = get_settings().llm

        prompt = (
            f"Question: {question}\n\n"
            f"From internal documents:\n{parts[0]}\n\n"
            f"From database queries:\n{parts[1]}\n\n"
            "Synthesize a comprehensive answer combining both sources. "
            "Cite which source (documents vs. database) each piece of information comes from."
        )

        try:
            if settings.provider in ("openai", "ollama", "azure_openai"):
                from openai import OpenAI

                client = OpenAI(
                    api_key=settings.api_key or "ollama",
                    base_url=settings.base_url,
                )
                response = client.chat.completions.create(
                    model=settings.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.3,
                    max_tokens=1000,
                )
                return response.choices[0].message.content

            elif settings.provider == "anthropic":
                from anthropic import Anthropic

                client = Anthropic(api_key=settings.api_key)
                response = client.messages.create(
                    model=settings.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.3,
                    max_tokens=1000,
                )
                return response.content[0].text

        except Exception as e:
            logger.error("hybrid_synthesis_failed", error=str(e))

        # Fallback: concatenate
        return (
            f"**From documents:** {parts[0]}\n\n"
            f"**From database:** {parts[1]}"
        )

    def _collect_sources(self, result: HybridResult) -> list[dict[str, Any]]:
        """Collect source citations from both pipelines."""
        sources: list[dict[str, Any]] = []

        if result.unstructured_result:
            for src in result.unstructured_result.sources:
                sources.append({
                    "type": "document",
                    "source": src.metadata.get("filename", "unknown"),
                    "score": src.score,
                    "snippet": src.text[:200],
                })

        if result.structured_result and result.structured_result.rows:
            sources.append({
                "type": "database",
                "source": result.structured_result.target_database,
                "sql": result.structured_result.generated_sql,
                "row_count": result.structured_result.row_count,
            })

        return sources

    def _collect_correlation_sources(
        self, corr: CorrelationResult
    ) -> list[dict[str, Any]]:
        """Collect source citations from a correlation result."""
        sources: list[dict[str, Any]] = []

        # Qdrant hits
        for sr in corr.qdrant_results:
            sources.append({
                "type": "log_chunk",
                "source": sr.metadata.get("filename", sr.metadata.get("object_key", "unknown")),
                "score": sr.score,
                "log_type": sr.metadata.get("log_type", ""),
                "snippet": sr.text[:200],
            })

        # Structured DB hits
        for sr in corr.source_results:
            if sr.row_count > 0:
                sources.append({
                    "type": "database",
                    "source": sr.source_name,
                    "entity": f"{sr.entity.type.value}:{sr.entity.value}",
                    "row_count": sr.row_count,
                })

        return sources
