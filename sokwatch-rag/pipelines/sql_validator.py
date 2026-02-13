"""
SokWatch RAG — SQL Validator & Safety Guardrails

Validates LLM-generated SQL before execution to prevent:
- Data modification (only SELECT allowed)
- Missing tenant scoping (org_id/project_id)
- Missing row limits
- Excessive query complexity
"""

from __future__ import annotations

from dataclasses import dataclass

import structlog

from config import SQLSafetySettings, get_settings

logger = structlog.get_logger(__name__)

# Forbidden SQL statements
_FORBIDDEN_KEYWORDS = {
    "INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE",
    "TRUNCATE", "REPLACE", "MERGE", "GRANT", "REVOKE",
    "EXEC", "EXECUTE", "CALL", "ATTACH", "DETACH",
}


@dataclass
class ValidationResult:
    """Result of SQL validation."""

    is_valid: bool
    original_sql: str
    sanitized_sql: str
    errors: list[str]
    warnings: list[str]


class SQLValidator:
    """
    Validates and sanitizes LLM-generated SQL queries.

    Safety layers:
    1. Reject non-SELECT statements
    2. Enforce tenant scoping (org_id, project_id)
    3. Inject LIMIT if missing
    4. Parse with sqlglot for syntax validation
    5. Block dangerous patterns
    """

    def __init__(self, settings: SQLSafetySettings | None = None) -> None:
        self.settings = settings or get_settings().sql

    def validate(
        self,
        sql: str,
        org_id: str,
        project_id: str,
        dialect: str = "postgresql",
    ) -> ValidationResult:
        """
        Validate and sanitize a SQL query.

        Args:
            sql: The raw SQL from the LLM
            org_id: Expected org_id for tenant scoping check
            project_id: Expected project_id for tenant scoping check
            dialect: SQL dialect (postgresql, clickhouse)

        Returns:
            ValidationResult with sanitized SQL or errors
        """
        errors: list[str] = []
        warnings: list[str] = []
        sanitized = sql.strip().rstrip(";")

        # ── 1. Check for forbidden statements ──────────────────────
        upper_sql = sanitized.upper()
        for keyword in _FORBIDDEN_KEYWORDS:
            # Check if keyword appears as a standalone word
            if f" {keyword} " in f" {upper_sql} " or upper_sql.startswith(f"{keyword} "):
                errors.append(
                    f"Forbidden SQL operation: {keyword}. Only SELECT queries are allowed."
                )

        if not upper_sql.lstrip().startswith("SELECT"):
            errors.append("Query must start with SELECT.")

        # ── 2. Check for dangerous patterns ────────────────────────
        dangerous_patterns = [
            ("--", "SQL comment injection"),
            ("/*", "Block comment injection"),
            ("SLEEP(", "Time-based injection"),
            ("BENCHMARK(", "Benchmark injection"),
            ("LOAD_FILE(", "File access attempt"),
            ("INTO OUTFILE", "File write attempt"),
            ("INTO DUMPFILE", "File write attempt"),
            ("@@", "System variable access"),
            ("INFORMATION_SCHEMA", "Schema enumeration"),
        ]

        for pattern, description in dangerous_patterns:
            if pattern in upper_sql:
                errors.append(f"Dangerous pattern detected: {description}")

        # ── 3. Validate with sqlglot (if enabled) ──────────────────
        if self.settings.validate and not errors:
            try:
                import sqlglot

                sqlglot_dialect = self._map_dialect(dialect)
                parsed = sqlglot.parse(sanitized, dialect=sqlglot_dialect)

                if not parsed:
                    errors.append("Failed to parse SQL — empty result")
                elif len(parsed) > 1:
                    errors.append("Multiple statements detected — only single SELECT allowed")

            except ImportError:
                warnings.append("sqlglot not installed — skipping syntax validation")
            except Exception as e:
                errors.append(f"SQL syntax error: {str(e)}")

        # ── 4. Enforce LIMIT ───────────────────────────────────────
        if "LIMIT" not in upper_sql and not errors:
            sanitized = f"{sanitized}\nLIMIT {self.settings.max_rows}"
            warnings.append(f"Injected LIMIT {self.settings.max_rows} (was missing)")

        # ── 5. Check tenant scoping ────────────────────────────────
        # For QuestDB, tenant is encoded in table name, not WHERE clause
        if dialect != "questdb":
            has_org = "org_id" in sanitized.lower()
            has_project = "project_id" in sanitized.lower()

            if not has_org:
                warnings.append(
                    "Missing org_id filter — will be injected by executor"
                )
            if not has_project:
                warnings.append(
                    "Missing project_id filter — will be injected by executor"
                )

        return ValidationResult(
            is_valid=len(errors) == 0,
            original_sql=sql,
            sanitized_sql=sanitized if not errors else "",
            errors=errors,
            warnings=warnings,
        )

    def _map_dialect(self, dialect: str) -> str | None:
        """Map our dialect names to sqlglot dialect names."""
        mapping = {
            "postgresql": "postgres",
            "clickhouse": "clickhouse",
            "questdb": "postgres",  # QuestDB uses PostgreSQL wire protocol
        }
        return mapping.get(dialect)
