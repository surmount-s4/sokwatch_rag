"""
SokWatch RAG — Embedding Service

Generates vector embeddings from text using configurable providers:
- local: sentence-transformers (runs on CPU/GPU, no API calls)
- openai: OpenAI text-embedding API
- ollama: Ollama local inference server
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import structlog

from config import EmbeddingSettings, get_settings

logger = structlog.get_logger(__name__)


class BaseEmbeddingProvider(ABC):
    """Base class for embedding providers."""

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for a batch of texts."""
        ...

    @abstractmethod
    def embed_query(self, query: str) -> list[float]:
        """Generate embedding for a single query."""
        ...

    @property
    @abstractmethod
    def dimensions(self) -> int:
        """Return the embedding vector dimensions."""
        ...


class LocalEmbeddingProvider(BaseEmbeddingProvider):
    """
    Local embedding using sentence-transformers.
    No API calls, runs entirely on CPU or GPU.
    """

    def __init__(self, settings: EmbeddingSettings) -> None:
        self.settings = settings
        self._model = None

    def _get_model(self):
        if self._model is None:
            logger.info(
                "loading_local_embedding_model",
                model=self.settings.model,
                device=self.settings.device,
            )
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(
                self.settings.model,
                device=self.settings.device,
            )
            logger.info("model_loaded", model=self.settings.model)
        return self._model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        model = self._get_model()
        logger.info("embedding_batch", count=len(texts), model=self.settings.model)
        embeddings = model.encode(
            texts,
            batch_size=self.settings.batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return embeddings.tolist()

    def embed_query(self, query: str) -> list[float]:
        model = self._get_model()
        embedding = model.encode(
            query,
            normalize_embeddings=True,
        )
        return embedding.tolist()

    @property
    def dimensions(self) -> int:
        return self.settings.dimensions


class OpenAIEmbeddingProvider(BaseEmbeddingProvider):
    """Embedding via OpenAI API (text-embedding-3-small, text-embedding-3-large, etc.)."""

    def __init__(self, settings: EmbeddingSettings) -> None:
        self.settings = settings
        self._client = None

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(
                api_key=self.settings.api_key,
                base_url=self.settings.base_url,
            )
        return self._client

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        client = self._get_client()
        logger.info("embedding_batch_openai", count=len(texts), model=self.settings.model)

        all_embeddings: list[list[float]] = []
        # Process in batches (OpenAI has a limit)
        for i in range(0, len(texts), self.settings.batch_size):
            batch = texts[i : i + self.settings.batch_size]
            response = client.embeddings.create(
                model=self.settings.model,
                input=batch,
            )
            all_embeddings.extend([item.embedding for item in response.data])

        return all_embeddings

    def embed_query(self, query: str) -> list[float]:
        client = self._get_client()
        response = client.embeddings.create(
            model=self.settings.model,
            input=query,
        )
        return response.data[0].embedding

    @property
    def dimensions(self) -> int:
        return self.settings.dimensions


class OllamaEmbeddingProvider(BaseEmbeddingProvider):
    """Embedding via Ollama local server (e.g., nomic-embed-text, mxbai-embed-large)."""

    def __init__(self, settings: EmbeddingSettings) -> None:
        self.settings = settings
        self._client = None

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI

            base_url = self.settings.base_url or "http://172.16.0.144:11434/v1"
            self._client = OpenAI(
                api_key="ollama",  # Ollama doesn't need a real key
                base_url=base_url,
            )
        return self._client

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        client = self._get_client()
        logger.info("embedding_batch_ollama", count=len(texts), model=self.settings.model)

        all_embeddings: list[list[float]] = []
        for i in range(0, len(texts), self.settings.batch_size):
            batch = texts[i : i + self.settings.batch_size]
            response = client.embeddings.create(
                model=self.settings.model,
                input=batch,
            )
            all_embeddings.extend([item.embedding for item in response.data])

        return all_embeddings

    def embed_query(self, query: str) -> list[float]:
        client = self._get_client()
        response = client.embeddings.create(
            model=self.settings.model,
            input=query,
        )
        return response.data[0].embedding

    @property
    def dimensions(self) -> int:
        return self.settings.dimensions


# ──────────────────────────────────────────────────────────────
# Embedding Service — factory + unified interface
# ──────────────────────────────────────────────────────────────

_PROVIDERS = {
    "local": LocalEmbeddingProvider,
    "openai": OpenAIEmbeddingProvider,
    "ollama": OllamaEmbeddingProvider,
}


class EmbeddingService:
    """
    Unified embedding service that routes to the configured provider.

    Usage:
        service = EmbeddingService()
        vectors = service.embed_texts(["hello world", "foo bar"])
        query_vec = service.embed_query("search query")
    """

    def __init__(self, settings: EmbeddingSettings | None = None) -> None:
        self.settings = settings or get_settings().embedding
        provider_cls = _PROVIDERS.get(self.settings.provider)
        if not provider_cls:
            raise ValueError(
                f"Unknown embedding provider: {self.settings.provider}. "
                f"Supported: {list(_PROVIDERS.keys())}"
            )
        self._provider = provider_cls(self.settings)
        logger.info(
            "embedding_service_initialized",
            provider=self.settings.provider,
            model=self.settings.model,
            dimensions=self.settings.dimensions,
        )

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts."""
        return self._provider.embed_texts(texts)

    def embed_query(self, query: str) -> list[float]:
        """Embed a single query string."""
        return self._provider.embed_query(query)

    @property
    def dimensions(self) -> int:
        """Vector dimensions for the current model."""
        return self._provider.dimensions
