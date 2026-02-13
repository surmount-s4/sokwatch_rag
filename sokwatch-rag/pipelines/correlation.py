"""
SokWatch RAG — Cross-Source Correlation Engine

Orchestrates entity-based correlation across all data sources:
  1. Qdrant vector store (unstructured log/doc chunks with metadata)
  2. PostgreSQL (firewall alerts, IOCs)
  3. QuestDB (parsed log events)
  4. ClickHouse (EVTX events, Chainsaw alerts)

Flow:
  User query → extract entities → fan-out to all sources →
  collect results → merge context → LLM synthesizes unified answer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import structlog

from config import get_settings
from embeddings.embedding_service import EmbeddingService
from pipelines.entity_extractor import EntityType, ExtractedEntity, extract_entities
from vectordb.qdrant_store import QdrantStore, SearchResult

logger = structlog.get_logger(__name__)

# Valid source keys for filtering
VALID_SOURCES = frozenset({"qdrant", "postgresql", "questdb", "clickhouse"})


# ──────────────────────────────────────────────────────────────
# Data models
# ──────────────────────────────────────────────────────────────

@dataclass
class SourceResult:
    """Result from a single data source."""

    source_name: str        # e.g. "qdrant", "postgresql.analysis_alerts"
    entity: ExtractedEntity
    rows: list[dict[str, Any]] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)
    row_count: int = 0
    error: str | None = None
    summary: str = ""       # LLM-friendly one-line summary


@dataclass
class CorrelationResult:
    """Combined result from all sources for a correlation query."""

    query: str
    entities: list[ExtractedEntity] = field(default_factory=list)
    sources_queried: list[str] = field(default_factory=list)
    source_results: list[SourceResult] = field(default_factory=list)
    qdrant_results: list[SearchResult] = field(default_factory=list)
    merged_context: str = ""
    answer: str = ""


# ──────────────────────────────────────────────────────────────
# Entity → SQL mapping
# ──────────────────────────────────────────────────────────────

# Deterministic SQL templates per entity type × table.
# {entity_value} is the only parameter — safely quoted.
_CORRELATION_QUERIES: dict[EntityType, list[dict[str, str]]] = {
    EntityType.IP: [
        {
            "source": "postgresql.analysis_alerts",
            "db": "postgresql",
            "sql": (
                "SELECT aa.rule_id, aa.rule_name, aa.severity, "
                "aa.source_ip::text, aa.destination_ip::text, "
                "aa.description, aa.timestamp "
                "FROM analysis_alerts aa "
                "JOIN analyses a ON aa.analysis_id = a.id "
                "WHERE a.org_id = '{org_id}' AND a.project_id = '{project_id}' "
                "AND (aa.source_ip = '{entity_value}'::inet "
                "OR aa.destination_ip = '{entity_value}'::inet) "
                "ORDER BY aa.timestamp DESC LIMIT 50"
            ),
        },
        {
            "source": "postgresql.analysis_iocs",
            "db": "postgresql",
            "sql": (
                "SELECT ai.ioc_type, ai.ioc_value, ai.is_malicious, "
                "ai.malware_family, ai.source, ai.confidence "
                "FROM analysis_iocs ai "
                "JOIN analyses a ON ai.analysis_id = a.id "
                "WHERE a.org_id = '{org_id}' AND a.project_id = '{project_id}' "
                "AND ai.ioc_value = '{entity_value}' "
                "AND ai.ioc_type = 'ip' "
                "LIMIT 20"
            ),
        },
        {
            "source": "questdb.logs_dynamic",
            "db": "questdb",
            "sql": (
                "SELECT timestamp, src_ip, dst_ip, action, severity, message "
                "FROM {tenant_table} "
                "WHERE (src_ip = '{entity_value}' OR dst_ip = '{entity_value}') "
                "ORDER BY timestamp DESC LIMIT 50"
            ),
        },
    ],
    EntityType.HASH: [
        {
            "source": "postgresql.analysis_iocs",
            "db": "postgresql",
            "sql": (
                "SELECT ai.ioc_type, ai.ioc_value, ai.is_malicious, "
                "ai.malware_family, ai.source, ai.confidence "
                "FROM analysis_iocs ai "
                "JOIN analyses a ON ai.analysis_id = a.id "
                "WHERE a.org_id = '{org_id}' AND a.project_id = '{project_id}' "
                "AND ai.ioc_value = '{entity_value}' "
                "AND ai.ioc_type = 'hash' "
                "LIMIT 20"
            ),
        },
    ],
    EntityType.DOMAIN: [
        {
            "source": "postgresql.analysis_iocs",
            "db": "postgresql",
            "sql": (
                "SELECT ai.ioc_type, ai.ioc_value, ai.is_malicious, "
                "ai.malware_family, ai.source, ai.confidence "
                "FROM analysis_iocs ai "
                "JOIN analyses a ON ai.analysis_id = a.id "
                "WHERE a.org_id = '{org_id}' AND a.project_id = '{project_id}' "
                "AND ai.ioc_value = '{entity_value}' "
                "AND ai.ioc_type = 'domain' "
                "LIMIT 20"
            ),
        },
    ],
    EntityType.HOSTNAME: [
        {
            "source": "clickhouse.evtx_events",
            "db": "clickhouse",
            "sql": (
                "SELECT timestamp, event_type, channel, provider_name, "
                "computer_name, user_id "
                "FROM evtx_events "
                "WHERE org_id = '{org_id}' AND project_id = '{project_id}' "
                "AND computer_name = '{entity_value}' "
                "ORDER BY timestamp DESC LIMIT 50"
            ),
        },
        {
            "source": "clickhouse.evtx_chainsaw_alerts",
            "db": "clickhouse",
            "sql": (
                "SELECT timestamp, rule_name, level, "
                "tactic, technique, computer_name "
                "FROM evtx_chainsaw_alerts "
                "WHERE org_id = '{org_id}' AND project_id = '{project_id}' "
                "AND computer_name = '{entity_value}' "
                "ORDER BY timestamp DESC LIMIT 50"
            ),
        },
    ],
    EntityType.CVE: [
        # CVEs are typically mentioned in alert descriptions or IOC metadata
        {
            "source": "postgresql.analysis_alerts",
            "db": "postgresql",
            "sql": (
                "SELECT aa.rule_id, aa.rule_name, aa.severity, "
                "aa.source_ip::text, aa.description, aa.timestamp "
                "FROM analysis_alerts aa "
                "JOIN analyses a ON aa.analysis_id = a.id "
                "WHERE a.org_id = '{org_id}' AND a.project_id = '{project_id}' "
                "AND aa.description ILIKE '%{entity_value}%' "
                "ORDER BY aa.timestamp DESC LIMIT 30"
            ),
        },
    ],
}


# ──────────────────────────────────────────────────────────────
# Correlation Engine
# ──────────────────────────────────────────────────────────────

class CorrelationEngine:
    """
    Cross-source correlation: extract entities from a query, fan out
    to Qdrant + all structured databases, merge results, and produce
    a unified LLM-synthesized answer.
    """

    def __init__(self) -> None:
        settings = get_settings()
        self.embedder = EmbeddingService(settings.embedding)
        self.vector_store = QdrantStore(
            dimensions=self.embedder.dimensions,
            settings=settings.qdrant,
        )
        self._llm_settings = settings.llm
        self._sql_timeout = settings.sql.timeout
        logger.info(
            "correlation_engine_initialized",
            embedding_model=settings.embedding.model,
            qdrant_host=settings.qdrant.host,
            llm_provider=settings.llm.provider,
            sql_timeout=self._sql_timeout,
        )

    def correlate(
        self,
        query: str,
        org_id: str,
        project_id: str,
        entities: list[ExtractedEntity] | None = None,
        top_k: int = 10,
        sources: list[str] | None = None,
    ) -> CorrelationResult:
        """
        Run a full correlation across selected data sources.

        Args:
            query: The user's natural language question.
            org_id: Organization ID.
            project_id: Project ID.
            entities: Pre-extracted entities (if None, extracts from query).
            top_k: Number of Qdrant results per search.
            sources: List of sources to query. Valid values:
                     'qdrant', 'postgresql', 'questdb', 'clickhouse'.
                     None or empty = query ALL sources.

        Returns:
            CorrelationResult with data from selected sources + LLM answer.
        """
        if entities is None:
            entities = extract_entities(query)

        # Resolve source filter
        active_sources = (
            frozenset(s.lower() for s in sources) & VALID_SOURCES
            if sources
            else VALID_SOURCES
        )

        result = CorrelationResult(
            query=query,
            entities=entities,
            sources_queried=sorted(active_sources),
        )

        logger.info(
            "correlation_start",
            query=query[:100],
            entities=[f"{e.type.value}:{e.value}" for e in entities],
            sources=sorted(active_sources),
            org_id=org_id,
        )

        # 1. Fan-out to Qdrant (semantic search + metadata filters)
        if "qdrant" in active_sources:
            result.qdrant_results = self._search_qdrant(
                query, entities, org_id, project_id, top_k,
            )

        # 2. Fan-out to structured databases
        for entity in entities:
            sql_results = self._query_structured(
                entity, org_id, project_id, active_sources,
            )
            result.source_results.extend(sql_results)

        # 3. Build merged context
        result.merged_context = self._build_context(result)

        # 4. LLM synthesis
        result.answer = self._synthesize_answer(query, result.merged_context)

        sources_with_data = sum(
            1 for sr in result.source_results if sr.row_count > 0
        )
        logger.info(
            "correlation_complete",
            entities=len(entities),
            sources_queried=sorted(active_sources),
            qdrant_hits=len(result.qdrant_results),
            structured_sources=len(result.source_results),
            sources_with_data=sources_with_data,
        )

        return result

    # ──────────────────────────────────────────────────────────
    # Fan-out: Qdrant
    # ──────────────────────────────────────────────────────────

    def _search_qdrant(
        self,
        query: str,
        entities: list[ExtractedEntity],
        org_id: str,
        project_id: str,
        top_k: int,
    ) -> list[SearchResult]:
        """Search Qdrant with semantic + metadata entity filters."""
        import time

        query_vector = self.embedder.embed_texts([query])[0]

        # Build metadata filters from entities
        metadata_filters: dict[str, list[str]] = {}
        for entity in entities:
            if entity.type == EntityType.IP:
                metadata_filters.setdefault("source_ips", []).append(entity.value)
                metadata_filters.setdefault("dest_ips", []).append(entity.value)
            elif entity.type == EntityType.HOSTNAME:
                metadata_filters.setdefault("hostnames", []).append(entity.value)

        logger.debug(
            "qdrant_search_start",
            org_id=org_id,
            project_id=project_id,
            top_k=top_k,
            metadata_filter_keys=list(metadata_filters.keys()) if metadata_filters else [],
        )

        t0 = time.perf_counter()
        try:
            results = self.vector_store.search(
                query_vector=query_vector,
                org_id=org_id,
                project_id=project_id,
                top_k=top_k,
                metadata_filters=metadata_filters if metadata_filters else None,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000
            logger.info(
                "qdrant_search_complete",
                hits=len(results),
                elapsed_ms=round(elapsed_ms, 1),
                org_id=org_id,
            )
            return results
        except Exception as e:
            elapsed_ms = (time.perf_counter() - t0) * 1000
            logger.error(
                "qdrant_correlation_error",
                error=str(e),
                error_type=type(e).__name__,
                elapsed_ms=round(elapsed_ms, 1),
                org_id=org_id,
                project_id=project_id,
            )
            return []

    # ──────────────────────────────────────────────────────────
    # Fan-out: Structured databases
    # ──────────────────────────────────────────────────────────

    def _query_structured(
        self,
        entity: ExtractedEntity,
        org_id: str,
        project_id: str,
        active_sources: frozenset[str] = VALID_SOURCES,
    ) -> list[SourceResult]:
        """Execute relevant SQL queries for an entity, filtered by active sources."""
        queries = _CORRELATION_QUERIES.get(entity.type, [])
        results: list[SourceResult] = []

        if not queries:
            logger.debug(
                "no_sql_templates",
                entity_type=entity.type.value,
                entity_value=entity.value,
            )
            return results

        for query_def in queries:
            source = query_def["source"]
            db_name = query_def["db"]

            # Skip this query if its database isn't in the active sources
            if db_name not in active_sources:
                logger.debug(
                    "source_skipped",
                    source=source,
                    db=db_name,
                    entity=entity.value,
                    reason="not in active sources",
                )
                continue

            # Build tenant table name for QuestDB
            tenant_table = f"{org_id}__{project_id}__logs_csv"

            # Format the SQL
            sql = query_def["sql"].format(
                entity_value=entity.value,
                org_id=org_id,
                project_id=project_id,
                tenant_table=tenant_table,
            )

            sr = SourceResult(
                source_name=source,
                entity=entity,
            )

            logger.debug(
                "correlation_sql_executing",
                source=source,
                db=db_name,
                entity_type=entity.type.value,
                entity_value=entity.value,
                sql_preview=sql[:120],
            )

            try:
                rows, columns = self._execute_sql(sql, db_name)
                sr.rows = rows
                sr.columns = columns
                sr.row_count = len(rows)
                if rows:
                    sr.summary = f"Found {len(rows)} records in {source}"
                    logger.info(
                        "correlation_sql_hit",
                        source=source,
                        entity=f"{entity.type.value}:{entity.value}",
                        row_count=len(rows),
                    )
                else:
                    sr.summary = f"No matches in {source}"
                    logger.debug(
                        "correlation_sql_no_match",
                        source=source,
                        entity=entity.value,
                    )
            except Exception as e:
                sr.error = str(e)
                sr.summary = f"Error querying {source}: {e}"
                logger.error(
                    "correlation_sql_error",
                    source=source,
                    db=db_name,
                    entity_type=entity.type.value,
                    entity_value=entity.value,
                    error=str(e),
                    error_type=type(e).__name__,
                )

            results.append(sr)

        return results

    def _execute_sql(
        self,
        sql: str,
        db_name: str,
    ) -> tuple[list[dict], list[str]]:
        """Execute SQL against the appropriate database."""
        settings = get_settings()

        if db_name == "questdb":
            return self._execute_questdb(sql, settings.questdb)
        elif db_name == "clickhouse":
            return self._execute_clickhouse(sql, settings.clickhouse)
        elif db_name == "postgresql":
            return self._execute_postgresql(sql, settings.postgres)
        else:
            raise ValueError(f"Unknown database: {db_name}")

    def _execute_questdb(
        self, sql: str, settings: Any
    ) -> tuple[list[dict], list[str]]:
        """Execute SQL against QuestDB via HTTP API."""
        import time

        import httpx

        t0 = time.perf_counter()
        try:
            response = httpx.get(
                f"{settings.http_url}/exec",
                params={"query": sql},
                timeout=self._sql_timeout,
            )
            response.raise_for_status()
            data = response.json()

            columns = [col["name"] for col in data.get("columns", [])]
            rows = [
                dict(zip(columns, row_data))
                for row_data in data.get("dataset", [])
            ]
            elapsed_ms = (time.perf_counter() - t0) * 1000
            logger.debug(
                "questdb_query_complete",
                row_count=len(rows),
                elapsed_ms=round(elapsed_ms, 1),
            )
            return rows, columns
        except httpx.HTTPStatusError as e:
            logger.error(
                "questdb_http_error",
                status_code=e.response.status_code,
                response_text=e.response.text[:300],
                sql_preview=sql[:120],
            )
            raise
        except httpx.ConnectError as e:
            logger.error(
                "questdb_connection_failed",
                url=settings.http_url,
                error=str(e),
            )
            raise

    def _execute_clickhouse(
        self, sql: str, settings: Any
    ) -> tuple[list[dict], list[str]]:
        """Execute SQL against ClickHouse via HTTP API."""
        import time

        import httpx

        t0 = time.perf_counter()
        try:
            response = httpx.post(
                settings.http_url,
                params={
                    "database": settings.database,
                    "user": settings.user,
                    "password": settings.password,
                },
                content=f"{sql} FORMAT JSON",
                timeout=self._sql_timeout,
            )
            response.raise_for_status()
            data = response.json()

            rows = data.get("data", [])
            columns = (
                [col["name"] for col in data.get("meta", [])]
                if data.get("meta")
                else (list(rows[0].keys()) if rows else [])
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000
            logger.debug(
                "clickhouse_query_complete",
                row_count=len(rows),
                elapsed_ms=round(elapsed_ms, 1),
            )
            return rows, columns
        except httpx.HTTPStatusError as e:
            logger.error(
                "clickhouse_http_error",
                status_code=e.response.status_code,
                response_text=e.response.text[:300],
                sql_preview=sql[:120],
            )
            raise
        except httpx.ConnectError as e:
            logger.error(
                "clickhouse_connection_failed",
                url=settings.http_url,
                error=str(e),
            )
            raise

    def _execute_postgresql(
        self, sql: str, settings: Any
    ) -> tuple[list[dict], list[str]]:
        """Execute SQL against PostgreSQL via asyncpg."""
        import asyncio
        import time

        t0 = time.perf_counter()

        async def _run():
            import asyncpg

            logger.debug(
                "postgresql_connecting",
                dsn_preview=str(settings.dsn)[:40] + "...",
            )
            conn = await asyncpg.connect(settings.dsn)
            try:
                stmt = await conn.prepare(sql)
                columns = [a.name for a in stmt.get_attributes()]
                records = await stmt.fetch(timeout=self._sql_timeout)
                rows = [dict(record) for record in records]
                return rows, columns
            finally:
                await conn.close()

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        try:
            if loop and loop.is_running():
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor() as pool:
                    future = pool.submit(asyncio.run, _run())
                    result = future.result()
            else:
                result = asyncio.run(_run())

            elapsed_ms = (time.perf_counter() - t0) * 1000
            logger.debug(
                "postgresql_query_complete",
                row_count=len(result[0]),
                elapsed_ms=round(elapsed_ms, 1),
            )
            return result
        except Exception as e:
            elapsed_ms = (time.perf_counter() - t0) * 1000
            logger.error(
                "postgresql_query_error",
                error=str(e),
                error_type=type(e).__name__,
                elapsed_ms=round(elapsed_ms, 1),
                sql_preview=sql[:120],
            )
            raise

    # ──────────────────────────────────────────────────────────
    # Context building
    # ──────────────────────────────────────────────────────────

    def _build_context(self, result: CorrelationResult) -> str:
        """Build a structured context string from all correlation results."""
        parts: list[str] = []

        # Entity summary
        entities_str = ", ".join(
            f"{e.type.value}: {e.value}" for e in result.entities
        )
        parts.append(f"=== Entities Found ===\n{entities_str}\n")

        # Qdrant results
        if result.qdrant_results:
            parts.append("=== From Ingested Log/Document Files (Qdrant) ===")
            for i, sr in enumerate(result.qdrant_results[:8], 1):
                source_file = sr.metadata.get("filename", sr.metadata.get("object_key", "unknown"))
                log_type = sr.metadata.get("log_type", "")
                log_count = sr.metadata.get("log_count", "")
                time_range = ""
                if sr.metadata.get("time_start"):
                    time_range = f" [{sr.metadata['time_start']} → {sr.metadata.get('time_end', '?')}]"

                header = f"\n[Source {i}: {source_file}"
                if log_type:
                    header += f" ({log_type})"
                if log_count:
                    header += f", {log_count} entries"
                header += f"{time_range}, score: {sr.score:.2f}]"
                parts.append(header)
                parts.append(sr.text[:500])  # Truncate long chunks
            parts.append("")

        # Structured DB results
        sources_with_data = [
            sr for sr in result.source_results if sr.row_count > 0
        ]
        if sources_with_data:
            parts.append("=== From Structured Databases ===")
            for sr in sources_with_data:
                parts.append(
                    f"\n[{sr.source_name}] — {sr.row_count} records "
                    f"for {sr.entity.type.value} '{sr.entity.value}':"
                )
                # Format rows as readable text (max 10)
                for row in sr.rows[:10]:
                    row_str = ", ".join(
                        f"{k}={v}" for k, v in row.items()
                        if v is not None and str(v).strip()
                    )
                    parts.append(f"  • {row_str}")
                if sr.row_count > 10:
                    parts.append(f"  ... and {sr.row_count - 10} more rows")
            parts.append("")

        # Sources with no data
        empty_sources = [
            sr for sr in result.source_results if sr.row_count == 0 and not sr.error
        ]
        if empty_sources:
            names = ", ".join(sr.source_name for sr in empty_sources)
            parts.append(f"=== No matches in: {names} ===\n")

        return "\n".join(parts)

    # ──────────────────────────────────────────────────────────
    # LLM synthesis
    # ──────────────────────────────────────────────────────────

    def _synthesize_answer(self, question: str, context: str) -> str:
        """Use the LLM to produce a unified answer from correlated data."""
        import time

        if not context.strip():
            logger.info("correlation_no_context", question=question[:80])
            return "No relevant data found across any source for the entities in your query."

        prompt = (
            "You are SokWatch, a cybersecurity analysis assistant. "
            "The user asked a question and we searched across multiple data sources "
            "(log files, firewall alerts, threat intelligence, EVTX events, and more) "
            "to find all relevant information.\n\n"
            f"User Question: {question}\n\n"
            f"Correlated Data:\n{context}\n\n"
            "Instructions:\n"
            "1. Synthesize a comprehensive answer addressing the user's question.\n"
            "2. CITE which source each piece of information comes from "
            "(e.g., 'According to firewall alerts...', 'Log files show...').\n"
            "3. Highlight any security concerns, anomalies, or patterns.\n"
            "4. If an entity appears across multiple sources, explicitly note the correlation.\n"
            "5. Be specific — include IPs, timestamps, rule names, severity levels.\n"
            "6. If no actionable data was found, say so clearly.\n"
        )

        logger.info(
            "llm_synthesis_start",
            question=question[:80],
            context_length=len(context),
            prompt_length=len(prompt),
            provider=self._llm_settings.provider,
            model=self._llm_settings.model,
        )

        t0 = time.perf_counter()
        try:
            settings = self._llm_settings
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
                    max_tokens=1500,
                )
                answer = response.choices[0].message.content or ""

            elif settings.provider == "anthropic":
                from anthropic import Anthropic

                client = Anthropic(api_key=settings.api_key)
                response = client.messages.create(
                    model=settings.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.3,
                    max_tokens=1500,
                )
                answer = response.content[0].text
            else:
                logger.warning(
                    "unsupported_llm_provider",
                    provider=settings.provider,
                )
                answer = ""

            elapsed_ms = (time.perf_counter() - t0) * 1000
            logger.info(
                "llm_synthesis_complete",
                answer_length=len(answer),
                elapsed_ms=round(elapsed_ms, 1),
            )
            return answer

        except Exception as e:
            elapsed_ms = (time.perf_counter() - t0) * 1000
            logger.error(
                "correlation_synthesis_failed",
                error=str(e),
                error_type=type(e).__name__,
                elapsed_ms=round(elapsed_ms, 1),
                provider=self._llm_settings.provider,
                model=self._llm_settings.model,
            )

        # Fallback: return raw context
        return f"**Correlation results (LLM synthesis unavailable):**\n\n{context}"
