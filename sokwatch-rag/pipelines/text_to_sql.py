"""
SokWatch RAG — Text-to-SQL Pipeline

Translates natural language questions into SQL queries against
the appropriate SokWatch database (QuestDB, ClickHouse, PostgreSQL).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import structlog

from config import get_settings
from pipelines.sql_validator import SQLValidator, ValidationResult
from schema.catalog import SchemaCatalog

logger = structlog.get_logger(__name__)


# ──────────────────────────────────────────────────────────────
# DB Routing — classify which database to query
# ──────────────────────────────────────────────────────────────

# Keyword-based routing hints
_DB_ROUTING_HINTS = {
    "questdb": [
        "logs", "log events", "syslog", "time series", "ingested",
        "parsed", "raw logs", "log count", "log volume",
        "cef", "leef", "key value", "csv",
    ],
    "clickhouse": [
        "evtx", "windows event", "event log", "sigma", "chainsaw",
        "pcap", "packet", "network capture", "flow", "ids",
        "rita", "beaconing", "dns tunnel", "yara",
        "event id", "security channel", "process creation",
    ],
    "postgresql": [
        "firewall", "fortigate", "palo alto", "sophos",
        "alert", "rule", "detection", "ioc", "indicator",
        "malicious", "threat intel", "virustotal", "tip",
        "analysis", "analyze",
    ],
}


def route_to_database(question: str) -> str:
    """
    Route a natural language question to the most likely database.

    Uses keyword matching with scoring. Falls back to PostgreSQL
    as it has the most commonly queried data.
    """
    question_lower = question.lower()
    scores: dict[str, int] = {"questdb": 0, "clickhouse": 0, "postgresql": 0}

    for db, keywords in _DB_ROUTING_HINTS.items():
        for keyword in keywords:
            if keyword in question_lower:
                scores[db] += 1

    best_db = max(scores, key=scores.get)  # type: ignore
    if scores[best_db] == 0:
        best_db = "postgresql"  # default fallback

    logger.info("db_routed", question=question[:80], target=best_db, scores=scores)
    return best_db


# ──────────────────────────────────────────────────────────────
# Data models
# ──────────────────────────────────────────────────────────────

@dataclass
class SQLQueryResult:
    """Result of the Text-to-SQL pipeline."""

    question: str
    target_database: str
    generated_sql: str
    validation: ValidationResult | None = None
    rows: list[dict[str, Any]] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)
    row_count: int = 0
    error: str | None = None
    natural_language_answer: str = ""


# ──────────────────────────────────────────────────────────────
# Text-to-SQL Generator
# ──────────────────────────────────────────────────────────────

class TextToSQLPipeline:
    """
    Converts natural language questions to SQL, executes, and formats results.

    Flow:
    1. Route question → target database
    2. Build LLM prompt with schema context
    3. Generate SQL via LLM
    4. Validate SQL (safety guardrails)
    5. Execute against target DB
    6. Format results as natural language
    """

    def __init__(self) -> None:
        self.catalog = SchemaCatalog()
        self.validator = SQLValidator()
        self._llm_client = None

    def _get_llm_client(self):
        if self._llm_client is None:
            settings = get_settings().llm
            if settings.provider in ("openai", "ollama", "azure_openai"):
                from openai import OpenAI

                self._llm_client = OpenAI(
                    api_key=settings.api_key or "ollama",
                    base_url=settings.base_url,
                )
            elif settings.provider == "anthropic":
                from anthropic import Anthropic

                self._llm_client = Anthropic(api_key=settings.api_key)
        return self._llm_client

    def query(
        self,
        question: str,
        org_id: str,
        project_id: str,
        target_db: str | None = None,
    ) -> SQLQueryResult:
        """
        Answer a question by generating and executing SQL.

        Args:
            question: Natural language question
            org_id: Organization ID (mandatory)
            project_id: Project ID (mandatory)
            target_db: Override auto-routing

        Returns:
            SQLQueryResult with data and natural language answer
        """
        # 1. Route to database
        db_name = target_db or route_to_database(question)
        db_info = self.catalog.databases.get(db_name)
        if not db_info:
            return SQLQueryResult(
                question=question,
                target_database=db_name,
                generated_sql="",
                error=f"Unknown database: {db_name}",
            )

        logger.info(
            "text_to_sql_query",
            question=question[:100],
            target_db=db_name,
            org_id=org_id,
        )

        # 2. Generate SQL via LLM
        try:
            generated_sql = self._generate_sql(
                question, db_info, org_id, project_id
            )
        except Exception as e:
            return SQLQueryResult(
                question=question,
                target_database=db_name,
                generated_sql="",
                error=f"SQL generation failed: {str(e)}",
            )

        # 3. Validate SQL
        validation = self.validator.validate(
            generated_sql,
            org_id=org_id,
            project_id=project_id,
            dialect=db_info.dialect,
        )

        if not validation.is_valid:
            return SQLQueryResult(
                question=question,
                target_database=db_name,
                generated_sql=generated_sql,
                validation=validation,
                error=f"SQL validation failed: {'; '.join(validation.errors)}",
            )

        # 4. Execute SQL
        try:
            rows, columns = self._execute_sql(
                validation.sanitized_sql, db_name, org_id, project_id
            )
        except Exception as e:
            return SQLQueryResult(
                question=question,
                target_database=db_name,
                generated_sql=validation.sanitized_sql,
                validation=validation,
                error=f"Query execution failed: {str(e)}",
            )

        # 5. Format answer
        answer = self._format_answer(question, rows, columns)

        return SQLQueryResult(
            question=question,
            target_database=db_name,
            generated_sql=validation.sanitized_sql,
            validation=validation,
            rows=rows,
            columns=columns,
            row_count=len(rows),
            natural_language_answer=answer,
        )

    def _generate_sql(
        self,
        question: str,
        db_info: Any,
        org_id: str,
        project_id: str,
    ) -> str:
        """Generate SQL using the LLM with schema context."""
        settings = get_settings().llm

        # Build schema context for relevant tables
        tables_prompt = "\n\n".join(t.get_schema_prompt() for t in db_info.tables)

        system_prompt = (
            "You are a SQL expert for the SokWatch security platform. "
            "Generate precise, read-only SQL queries based on the user's question. "
            f"Target database: {db_info.name} (dialect: {db_info.dialect}).\n\n"
            f"Available tables:\n{tables_prompt}\n\n"
            "RULES:\n"
            "1. Generate ONLY a single SELECT statement — no other SQL.\n"
            "2. Always include org_id and project_id filters for multi-tenant isolation.\n"
            f"   Use org_id = '{org_id}' AND project_id = '{project_id}'.\n"
            "3. Include a reasonable LIMIT (default 100).\n"
            "4. Use appropriate aggregations (COUNT, SUM, AVG, GROUP BY) when asked for summaries.\n"
            "5. Return ONLY the SQL query, no explanations or markdown.\n"
            "6. For timestamp filters, use appropriate functions for the dialect.\n"
        )

        user_prompt = f"Question: {question}\n\nSQL:"

        if settings.provider in ("openai", "ollama", "azure_openai"):
            client = self._get_llm_client()
            response = client.chat.completions.create(
                model=settings.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.0,  # deterministic SQL
                max_tokens=500,
            )
            sql = response.choices[0].message.content.strip()

        elif settings.provider == "anthropic":
            client = self._get_llm_client()
            response = client.messages.create(
                model=settings.model,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
                temperature=0.0,
                max_tokens=500,
            )
            sql = response.content[0].text.strip()
        else:
            raise ValueError(f"Unsupported LLM provider: {settings.provider}")

        # Clean up — remove markdown fences if the LLM wrapped it
        if sql.startswith("```"):
            lines = sql.split("\n")
            sql = "\n".join(
                line for line in lines
                if not line.startswith("```")
            ).strip()

        logger.info("sql_generated", sql=sql[:200], db=db_info.name)
        return sql

    def _execute_sql(
        self,
        sql: str,
        db_name: str,
        org_id: str,
        project_id: str,
    ) -> tuple[list[dict], list[str]]:
        """Execute SQL against the target database."""
        settings = get_settings()

        if db_name == "questdb":
            return self._execute_questdb(sql, settings.questdb)
        elif db_name == "clickhouse":
            return self._execute_clickhouse(sql, settings.clickhouse)
        elif db_name == "postgresql":
            return self._execute_postgresql(sql, settings.postgres)
        else:
            raise ValueError(f"Unknown database: {db_name}")

    def _execute_questdb(self, sql: str, settings) -> tuple[list[dict], list[str]]:
        """Execute SQL against QuestDB via HTTP API."""
        import httpx

        response = httpx.get(
            f"{settings.http_url}/exec",
            params={"query": sql},
            timeout=get_settings().sql.timeout,
        )
        response.raise_for_status()
        data = response.json()

        columns = [col["name"] for col in data.get("columns", [])]
        rows = []
        for row_data in data.get("dataset", []):
            rows.append(dict(zip(columns, row_data)))

        return rows, columns

    def _execute_clickhouse(self, sql: str, settings) -> tuple[list[dict], list[str]]:
        """Execute SQL against ClickHouse via HTTP API."""
        import httpx

        response = httpx.post(
            settings.http_url,
            params={
                "database": settings.database,
                "user": settings.user,
                "password": settings.password,
            },
            content=f"{sql} FORMAT JSON",
            timeout=get_settings().sql.timeout,
        )
        response.raise_for_status()
        data = response.json()

        rows = data.get("data", [])
        columns = [
            col["name"] for col in data.get("meta", [])
        ] if data.get("meta") else (list(rows[0].keys()) if rows else [])

        return rows, columns

    def _execute_postgresql(self, sql: str, settings) -> tuple[list[dict], list[str]]:
        """Execute SQL against PostgreSQL via asyncpg (sync wrapper)."""
        import asyncio

        async def _run():
            import asyncpg

            conn = await asyncpg.connect(settings.dsn)
            try:
                stmt = await conn.prepare(sql)
                columns = [a.name for a in stmt.get_attributes()]
                records = await stmt.fetch(timeout=get_settings().sql.timeout)
                rows = [dict(record) for record in records]
                return rows, columns
            finally:
                await conn.close()

        # Run async code in sync context
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as pool:
                future = pool.submit(asyncio.run, _run())
                return future.result()
        else:
            return asyncio.run(_run())

    def _format_answer(
        self,
        question: str,
        rows: list[dict],
        columns: list[str],
    ) -> str:
        """Format query results as a natural language answer using the LLM."""
        if not rows:
            return "No results found for your query."

        if len(rows) == 1 and len(columns) == 1:
            # Simple scalar result
            key = columns[0]
            value = rows[0][key]
            return f"The result is: **{value}**"

        settings = get_settings().llm

        # Truncate results for the LLM context
        display_rows = rows[:20]
        results_text = "\n".join(str(row) for row in display_rows)
        if len(rows) > 20:
            results_text += f"\n... and {len(rows) - 20} more rows"

        prompt = (
            f"Question: {question}\n\n"
            f"Query returned {len(rows)} row(s) with columns: {columns}\n\n"
            f"Results:\n{results_text}\n\n"
            "Provide a concise, human-readable answer based on these results. "
            "Include key numbers and highlight important findings."
        )

        try:
            if settings.provider in ("openai", "ollama", "azure_openai"):
                client = self._get_llm_client()
                response = client.chat.completions.create(
                    model=settings.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.3,
                    max_tokens=500,
                )
                return response.choices[0].message.content

            elif settings.provider == "anthropic":
                client = self._get_llm_client()
                response = client.messages.create(
                    model=settings.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.3,
                    max_tokens=500,
                )
                return response.content[0].text

        except Exception as e:
            logger.error("answer_formatting_failed", error=str(e))
            # Fallback: return raw data summary
            return (
                f"Found {len(rows)} result(s). "
                f"Columns: {', '.join(columns)}. "
                f"First row: {rows[0]}"
            )
