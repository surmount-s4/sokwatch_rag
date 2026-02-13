"""
SokWatch RAG System — Configuration

All settings are loaded from environment variables with the RAG_ prefix.
Uses Pydantic BaseSettings for validation, defaults, and .env file support.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


# ──────────────────────────────────────────────────────────────
# LLM (Generation) Settings
# ──────────────────────────────────────────────────────────────
class LLMSettings(BaseSettings):
    """Configuration for the language model used for SQL generation and answer synthesis."""

    model_config = SettingsConfigDict(env_prefix="RAG_LLM_")

    provider: Literal["openai", "anthropic", "ollama", "azure_openai"] = "ollama"
    model: str = "mistral-nemo:12b-instruct-2407-fp16"
    api_key: str | None = None
    base_url: str = "http://172.16.0.144:11434"
    temperature: float = 0.1
    max_tokens: int = 2048
    timeout: int = 300

    @model_validator(mode="after")
    def _set_defaults_for_provider(self) -> "LLMSettings":
        """Auto-set base_url for known providers if not explicitly overridden."""
        if self.provider == "ollama" and self.base_url == "https://api.openai.com/v1":
            self.base_url = "http://172.16.0.144:11434"
        return self

    @model_validator(mode="after")
    def _validate_api_key(self) -> "LLMSettings":
        if self.provider in ("openai", "anthropic", "azure_openai") and not self.api_key:
            raise ValueError(
                f"RAG_LLM_API_KEY is required when RAG_LLM_PROVIDER={self.provider}"
            )
        return self


# ──────────────────────────────────────────────────────────────
# Embedding Model Settings
# ──────────────────────────────────────────────────────────────
class EmbeddingSettings(BaseSettings):
    """Configuration for the embedding model used to vectorize document chunks and queries."""

    model_config = SettingsConfigDict(env_prefix="RAG_EMBEDDING_")

    provider: Literal["local", "openai", "ollama"] = "ollama"
    model: str = "nomic-embed-text:v1.5"
    api_key: str | None = None
    base_url: str | None = None
    dimensions: int = 768
    batch_size: int = 64
    device: Literal["cpu", "cuda", "mps"] = "cuda"

    @model_validator(mode="after")
    def _validate_openai_key(self) -> "EmbeddingSettings":
        if self.provider == "openai" and not self.api_key:
            raise ValueError(
                "RAG_EMBEDDING_API_KEY is required when RAG_EMBEDDING_PROVIDER=openai"
            )
        return self


# ──────────────────────────────────────────────────────────────
# Vector DB (Qdrant) Settings
# ──────────────────────────────────────────────────────────────
class QdrantSettings(BaseSettings):
    """Configuration for the Qdrant vector database."""

    model_config = SettingsConfigDict(env_prefix="RAG_QDRANT_")

    host: str = "localhost"
    port: int = 6333
    grpc_port: int = 6334
    api_key: str | None = None
    collection_prefix: str = "sokwatch_rag"
    hnsw_m: int = 16
    hnsw_ef: int = 100

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"


# ──────────────────────────────────────────────────────────────
# Document Chunking Settings
# ──────────────────────────────────────────────────────────────
class ChunkSettings(BaseSettings):
    """Configuration for document chunking strategy."""

    model_config = SettingsConfigDict(env_prefix="RAG_CHUNK_")

    size: int = 512
    overlap: int = 50
    strategy: Literal["semantic", "recursive", "fixed"] = "semantic"


# ──────────────────────────────────────────────────────────────
# Log Chunking Settings
# ──────────────────────────────────────────────────────────────
class LogChunkSettings(BaseSettings):
    """Configuration for log-aware temporal windowed chunking."""

    model_config = SettingsConfigDict(env_prefix="RAG_LOG_CHUNK_")

    strategy: Literal["temporal", "per_line"] = "temporal"
    window_seconds: int = 60
    max_lines_per_chunk: int = 50
    enrich_metadata: bool = True


# ──────────────────────────────────────────────────────────────
# Content Classification Settings
# ──────────────────────────────────────────────────────────────
class ClassificationSettings(BaseSettings):
    """Configuration for auto-detecting log files vs documents."""

    model_config = SettingsConfigDict(env_prefix="RAG_CLASSIFY_")

    auto_classify: bool = True
    sample_lines: int = 20
    force_type: Literal["log", "document", ""] = ""


# ──────────────────────────────────────────────────────────────
# Retrieval Settings
# ──────────────────────────────────────────────────────────────
class RetrievalSettings(BaseSettings):
    """Configuration for vector search retrieval."""

    model_config = SettingsConfigDict(env_prefix="RAG_")

    top_k: int = 5
    similarity_threshold: float = 0.7
    max_context_chunks: int = 10


# ──────────────────────────────────────────────────────────────
# Structured Query (Text-to-SQL) Safety Settings
# ──────────────────────────────────────────────────────────────
class SQLSafetySettings(BaseSettings):
    """Configuration for Text-to-SQL safety guardrails."""

    model_config = SettingsConfigDict(env_prefix="RAG_SQL_")

    max_rows: int = 1000
    timeout: int = 10
    readonly: bool = True
    validate: bool = True


# ──────────────────────────────────────────────────────────────
# Database Connection Settings
# ──────────────────────────────────────────────────────────────
class QuestDBSettings(BaseSettings):
    """QuestDB connection for time-series log queries."""

    model_config = SettingsConfigDict(env_prefix="RAG_QUESTDB_")

    host: str = "localhost"
    port: int = 9000

    @property
    def http_url(self) -> str:
        return f"http://{self.host}:{self.port}"


class ClickHouseSettings(BaseSettings):
    """ClickHouse connection for EVTX/PCAP analytics queries."""

    model_config = SettingsConfigDict(env_prefix="RAG_CLICKHOUSE_")

    host: str = "localhost"
    port: int = 8123
    database: str = "bb_pcap_analysis"
    user: str = "default"
    password: str = ""

    @property
    def http_url(self) -> str:
        return f"http://{self.host}:{self.port}"


class PostgresSettings(BaseSettings):
    """PostgreSQL connection for firewall analysis queries."""

    model_config = SettingsConfigDict(env_prefix="RAG_POSTGRES_")

    host: str = "localhost"
    port: int = 5432
    database: str = "firewall_analysis"
    user: str = "postgres"
    password: str = ""

    @property
    def dsn(self) -> str:
        return (
            f"postgresql://{self.user}:{self.password}"
            f"@{self.host}:{self.port}/{self.database}"
        )


# ──────────────────────────────────────────────────────────────
# MinIO (Document Source) Settings
# ──────────────────────────────────────────────────────────────
class MinIOSettings(BaseSettings):
    """MinIO connection for unstructured document ingestion."""

    model_config = SettingsConfigDict(env_prefix="RAG_MINIO_")

    endpoint: str = "localhost:9010"
    access_key: str = "sokwatch"
    secret_key: str = "sokwatchpass"
    secure: bool = False
    bucket: str = "miscellaneous"
    auto_index: bool = True


# ──────────────────────────────────────────────────────────────
# Server Settings
# ──────────────────────────────────────────────────────────────
class ServerSettings(BaseSettings):
    """RAG API server settings."""

    model_config = SettingsConfigDict(env_prefix="RAG_SERVER_")

    host: str = "0.0.0.0"
    port: int = 8100
    log_level: str = "INFO"
    cors_origins: list[str] = ["*"]


# ──────────────────────────────────────────────────────────────
# Top-Level RAG Settings (aggregates all sub-settings)
# ──────────────────────────────────────────────────────────────
class RAGSettings(BaseSettings):
    """
    Top-level configuration that aggregates all RAG sub-settings.

    Usage:
        settings = RAGSettings()
        print(settings.llm.model)        # gpt-4o-mini
        print(settings.embedding.model)  # all-MiniLM-L6-v2
        print(settings.qdrant.url)       # http://localhost:6333
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm: LLMSettings = Field(default_factory=LLMSettings)
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    qdrant: QdrantSettings = Field(default_factory=QdrantSettings)
    chunk: ChunkSettings = Field(default_factory=ChunkSettings)
    log_chunk: LogChunkSettings = Field(default_factory=LogChunkSettings)
    classification: ClassificationSettings = Field(default_factory=ClassificationSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    sql: SQLSafetySettings = Field(default_factory=SQLSafetySettings)
    questdb: QuestDBSettings = Field(default_factory=QuestDBSettings)
    clickhouse: ClickHouseSettings = Field(default_factory=ClickHouseSettings)
    postgres: PostgresSettings = Field(default_factory=PostgresSettings)
    minio: MinIOSettings = Field(default_factory=MinIOSettings)
    server: ServerSettings = Field(default_factory=ServerSettings)


# ──────────────────────────────────────────────────────────────
# Singleton access
# ──────────────────────────────────────────────────────────────
_settings: RAGSettings | None = None


def get_settings() -> RAGSettings:
    """Get or create the global RAG settings instance."""
    global _settings
    if _settings is None:
        _settings = RAGSettings()
    return _settings
