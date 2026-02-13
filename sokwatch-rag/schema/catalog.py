"""
SokWatch RAG — Schema Catalog

YAML-driven catalog of all database tables, columns, and descriptions
used by the Text-to-SQL engine to generate accurate queries.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import structlog

logger = structlog.get_logger(__name__)


@dataclass
class ColumnInfo:
    """Metadata for a single database column."""

    name: str
    type: str
    description: str = ""
    is_filterable: bool = True
    sample_values: list[str] = field(default_factory=list)


@dataclass
class TableInfo:
    """Metadata for a single database table."""

    name: str
    database: str  # questdb, clickhouse, postgresql
    description: str = ""
    columns: list[ColumnInfo] = field(default_factory=list)
    sample_query: str = ""
    tenant_column_org: str = "org_id"
    tenant_column_project: str = "project_id"

    @property
    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]

    def get_schema_prompt(self) -> str:
        """Generate a schema description for the LLM prompt."""
        cols = "\n".join(
            f"  - {c.name} ({c.type}): {c.description}"
            for c in self.columns
        )
        return (
            f"Table: {self.name}\n"
            f"Database: {self.database}\n"
            f"Description: {self.description}\n"
            f"Columns:\n{cols}"
        )


@dataclass
class DatabaseInfo:
    """Metadata for a database engine."""

    name: str
    dialect: str  # postgresql, clickhouse, questdb
    description: str = ""
    tables: list[TableInfo] = field(default_factory=list)


class SchemaCatalog:
    """
    Registry of all database schemas available for Text-to-SQL.

    Loads table definitions and provides context to the LLM
    for accurate SQL generation.
    """

    def __init__(self) -> None:
        self.databases: dict[str, DatabaseInfo] = {}
        self.tables: dict[str, TableInfo] = {}
        self._load_builtin_schemas()

    def _load_builtin_schemas(self) -> None:
        """Load the built-in SokWatch database schemas."""
        # ── QuestDB (time-series logs) ──────────────────────────────
        questdb = DatabaseInfo(
            name="questdb",
            dialect="postgresql",
            description="Time-series database storing parsed log events from firewall/syslog files",
            tables=[
                TableInfo(
                    name="logs_dynamic",
                    database="questdb",
                    description=(
                        "Parsed log events from uploaded files. Table names follow the pattern "
                        "{org_id}__{project_id}__logs_{format} (e.g., org1__proj1__logs_csv). "
                        "Columns vary by log format."
                    ),
                    columns=[
                        ColumnInfo("timestamp", "TIMESTAMP", "Event timestamp (designated timestamp)"),
                        ColumnInfo("src_ip", "STRING", "Source IP address (if available)"),
                        ColumnInfo("dst_ip", "STRING", "Destination IP address (if available)"),
                        ColumnInfo("src_port", "INT", "Source port"),
                        ColumnInfo("dst_port", "INT", "Destination port"),
                        ColumnInfo("action", "STRING", "Log action (allow, deny, drop, etc.)"),
                        ColumnInfo("severity", "STRING", "Log severity level"),
                        ColumnInfo("message", "STRING", "Log message content"),
                    ],
                    sample_query=(
                        "SELECT timestamp, src_ip, dst_ip, action "
                        "FROM {table_name} "
                        "WHERE timestamp > dateadd('d', -1, now()) "
                        "ORDER BY timestamp DESC LIMIT 100"
                    ),
                    tenant_column_org="",  # encoded in table name
                    tenant_column_project="",  # encoded in table name
                ),
            ],
        )

        # ── ClickHouse (EVTX + PCAP analytics) ─────────────────────
        clickhouse = DatabaseInfo(
            name="clickhouse",
            dialect="clickhouse",
            description="Columnar analytics database for EVTX events, PCAP packets, and threat detections",
            tables=[
                TableInfo(
                    name="evtx_events",
                    database="clickhouse",
                    description="Parsed Windows Event Log (EVTX) records",
                    columns=[
                        ColumnInfo("org_id", "String", "Organization ID"),
                        ColumnInfo("project_id", "String", "Project ID"),
                        ColumnInfo("analysis_id", "String", "Analysis job ID"),
                        ColumnInfo("timestamp", "DateTime64", "Event timestamp"),
                        ColumnInfo("record_id", "UInt64", "Event record ID"),
                        ColumnInfo("event_type", "UInt32", "Windows Event ID (e.g., 4624=Logon, 4625=Failed)"),
                        ColumnInfo("channel", "String", "Event channel (Security, System, Application)"),
                        ColumnInfo("provider_name", "String", "Event provider"),
                        ColumnInfo("computer_name", "String", "Computer name"),
                        ColumnInfo("user_id", "String", "User SID"),
                        ColumnInfo("event_data", "Map(String,String)", "Event key-value data"),
                        ColumnInfo("source_file", "String", "Source EVTX filename"),
                    ],
                    sample_query=(
                        "SELECT event_type, count() as cnt "
                        "FROM evtx_events "
                        "WHERE org_id = '{org_id}' AND project_id = '{project_id}' "
                        "GROUP BY event_type ORDER BY cnt DESC LIMIT 10"
                    ),
                ),
                TableInfo(
                    name="evtx_chainsaw_alerts",
                    database="clickhouse",
                    description="Sigma-based threat detections from Chainsaw analysis of EVTX files",
                    columns=[
                        ColumnInfo("org_id", "String", "Organization ID"),
                        ColumnInfo("project_id", "String", "Project ID"),
                        ColumnInfo("analysis_id", "String", "Analysis job ID"),
                        ColumnInfo("timestamp", "DateTime64", "Detection timestamp"),
                        ColumnInfo("rule_name", "String", "Sigma rule name"),
                        ColumnInfo("rule_id", "String", "Sigma rule ID"),
                        ColumnInfo("level", "String", "Severity: informational, low, medium, high, critical"),
                        ColumnInfo("tactic", "Array(String)", "MITRE ATT&CK tactics"),
                        ColumnInfo("technique", "Array(String)", "MITRE ATT&CK techniques"),
                        ColumnInfo("event_record_id", "UInt64", "Linked event record ID"),
                        ColumnInfo("computer_name", "String", "Computer name"),
                    ],
                    sample_query=(
                        "SELECT level, count() as cnt "
                        "FROM evtx_chainsaw_alerts "
                        "WHERE org_id = '{org_id}' AND project_id = '{project_id}' "
                        "GROUP BY level ORDER BY cnt DESC"
                    ),
                ),
                TableInfo(
                    name="evtx_analysis_metadata",
                    database="clickhouse",
                    description="Metadata for EVTX analysis jobs (status, counts, distributions)",
                    columns=[
                        ColumnInfo("org_id", "String", "Organization ID"),
                        ColumnInfo("project_id", "String", "Project ID"),
                        ColumnInfo("analysis_id", "String", "Analysis job ID"),
                        ColumnInfo("status", "String", "Job status: pending, processing, completed, failed"),
                        ColumnInfo("total_events", "UInt64", "Total events parsed"),
                        ColumnInfo("total_alerts", "UInt64", "Total alerts detected"),
                        ColumnInfo("started_at", "DateTime64", "Job start time"),
                        ColumnInfo("completed_at", "DateTime64", "Job completion time"),
                    ],
                    sample_query=(
                        "SELECT analysis_id, status, total_events, total_alerts "
                        "FROM evtx_analysis_metadata "
                        "WHERE org_id = '{org_id}' AND project_id = '{project_id}'"
                    ),
                ),
            ],
        )

        # ── PostgreSQL (Firewall analysis) ──────────────────────────
        postgresql = DatabaseInfo(
            name="postgresql",
            dialect="postgresql",
            description="Relational database for firewall analysis results, alerts, and IOCs",
            tables=[
                TableInfo(
                    name="analyses",
                    database="postgresql",
                    description="Firewall analysis job metadata and summary counts",
                    columns=[
                        ColumnInfo("id", "UUID", "Analysis ID (primary key)"),
                        ColumnInfo("org_id", "TEXT", "Organization ID"),
                        ColumnInfo("project_id", "TEXT", "Project ID"),
                        ColumnInfo("tenant_path", "TEXT", "QuestDB source table path"),
                        ColumnInfo("vendor", "TEXT", "Firewall vendor: fortigate, paloalto, sophos"),
                        ColumnInfo("status", "TEXT", "Job status"),
                        ColumnInfo("total_events", "INTEGER", "Total events analyzed"),
                        ColumnInfo("total_alerts", "INTEGER", "Total alerts triggered"),
                        ColumnInfo("total_iocs", "INTEGER", "Total IOCs extracted"),
                        ColumnInfo("created_at", "TIMESTAMP", "Analysis creation time"),
                    ],
                    sample_query=(
                        "SELECT id, vendor, status, total_alerts, total_iocs "
                        "FROM analyses "
                        "WHERE org_id = '{org_id}' AND project_id = '{project_id}' "
                        "ORDER BY created_at DESC LIMIT 10"
                    ),
                ),
                TableInfo(
                    name="analysis_alerts",
                    database="postgresql",
                    description="Individual firewall alerts from detection rules R001-R026",
                    columns=[
                        ColumnInfo("id", "SERIAL", "Alert ID"),
                        ColumnInfo("analysis_id", "UUID", "Parent analysis ID"),
                        ColumnInfo("rule_id", "TEXT", "Detection rule (R001-R026)"),
                        ColumnInfo("rule_name", "TEXT", "Human-readable rule name"),
                        ColumnInfo("severity", "TEXT", "Alert severity: low, medium, high, critical"),
                        ColumnInfo("source_ip", "INET", "Attacking/source IP address"),
                        ColumnInfo("destination_ip", "INET", "Target/destination IP address"),
                        ColumnInfo("description", "TEXT", "Alert description"),
                        ColumnInfo("timestamp", "TIMESTAMP", "Event timestamp"),
                        ColumnInfo("metadata", "JSONB", "Additional alert context"),
                    ],
                    sample_query=(
                        "SELECT rule_id, severity, source_ip, destination_ip, description "
                        "FROM analysis_alerts aa "
                        "JOIN analyses a ON aa.analysis_id = a.id "
                        "WHERE a.org_id = '{org_id}' AND a.project_id = '{project_id}' "
                        "ORDER BY timestamp DESC LIMIT 20"
                    ),
                ),
                TableInfo(
                    name="analysis_iocs",
                    database="postgresql",
                    description="Extracted Indicators of Compromise with threat intelligence enrichment",
                    columns=[
                        ColumnInfo("id", "SERIAL", "IOC ID"),
                        ColumnInfo("analysis_id", "UUID", "Parent analysis ID"),
                        ColumnInfo("ioc_type", "TEXT", "IOC type: ip, domain, url, hash"),
                        ColumnInfo("ioc_value", "TEXT", "The actual IOC value"),
                        ColumnInfo("is_malicious", "BOOLEAN", "Whether threat intel flagged as malicious"),
                        ColumnInfo("malware_family", "TEXT", "Malware family classification (if known)"),
                        ColumnInfo("source", "TEXT", "Threat intel source: tip, virustotal"),
                        ColumnInfo("confidence", "FLOAT", "Confidence score 0.0-1.0"),
                    ],
                    sample_query=(
                        "SELECT ioc_type, ioc_value, is_malicious, malware_family "
                        "FROM analysis_iocs ai "
                        "JOIN analyses a ON ai.analysis_id = a.id "
                        "WHERE a.org_id = '{org_id}' AND a.project_id = '{project_id}' "
                        "AND is_malicious = true"
                    ),
                ),
            ],
        )

        # Register all databases
        for db in [questdb, clickhouse, postgresql]:
            self.databases[db.name] = db
            for table in db.tables:
                self.tables[table.name] = table

        logger.info(
            "schema_catalog_loaded",
            databases=len(self.databases),
            tables=len(self.tables),
        )

    def get_table(self, name: str) -> TableInfo | None:
        return self.tables.get(name)

    def get_tables_for_db(self, db_name: str) -> list[TableInfo]:
        db = self.databases.get(db_name)
        return db.tables if db else []

    def get_all_schemas_prompt(self) -> str:
        """Generate a full schema description for the LLM system prompt."""
        sections: list[str] = []
        for db in self.databases.values():
            tables_prompt = "\n\n".join(t.get_schema_prompt() for t in db.tables)
            sections.append(
                f"=== Database: {db.name} ({db.dialect}) ===\n"
                f"{db.description}\n\n{tables_prompt}"
            )
        return "\n\n" + "\n\n".join(sections)

    def get_db_for_table(self, table_name: str) -> str | None:
        table = self.tables.get(table_name)
        return table.database if table else None
