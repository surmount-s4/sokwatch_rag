"""
SokWatch RAG — Unstructured RAG Pipeline

End-to-end pipeline for:
1. Ingesting documents from MinIO → extracting text → chunking → embedding → Qdrant
2. Querying: natural language → embed → search Qdrant → LLM answer synthesis

This module orchestrates the full unstructured RAG workflow.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import structlog

from config import get_settings
from embeddings.embedding_service import EmbeddingService
from ingestion.chunker import ChunkingEngine, TextChunk
from ingestion.extractors import extract_text
from ingestion.minio_loader import MinIODocumentLoader, MinioDocument
from vectordb.qdrant_store import QdrantStore, SearchResult, VectorDocument

logger = structlog.get_logger(__name__)


# ──────────────────────────────────────────────────────────────
# Data models
# ──────────────────────────────────────────────────────────────

@dataclass
class IngestionResult:
    """Result of ingesting a single document."""

    object_key: str
    chunks_created: int
    text_length: int
    success: bool
    error: str | None = None


@dataclass
class RAGQueryResult:
    """Result of querying the unstructured RAG pipeline."""

    query: str
    answer: str
    sources: list[SearchResult] = field(default_factory=list)
    context_used: str = ""


# ──────────────────────────────────────────────────────────────
# Ingestion Pipeline
# ──────────────────────────────────────────────────────────────

class UnstructuredIngestionPipeline:
    """
    Ingests documents from MinIO into the Qdrant vector store.

    Flow: MinIO → Download → Extract text → Chunk → Embed → Upsert to Qdrant
    """

    def __init__(self) -> None:
        settings = get_settings()
        self.loader = MinIODocumentLoader(settings.minio)
        self.chunker = ChunkingEngine(
            settings=settings.chunk,
            log_settings=settings.log_chunk,
            classify_settings=settings.classification,
        )
        self.embedder = EmbeddingService(settings.embedding)
        self.vector_store = QdrantStore(
            dimensions=self.embedder.dimensions,
            settings=settings.qdrant,
        )
        self.vector_store.ensure_collection()

    def ingest_document(
        self,
        doc: MinioDocument,
        org_id: str,
        project_id: str,
    ) -> IngestionResult:
        """
        Ingest a single document: download → extract → chunk → embed → store.

        Args:
            doc: MinIO document descriptor
            org_id: Organization ID for multi-tenant scoping
            project_id: Project ID for multi-tenant scoping

        Returns:
            IngestionResult with chunk count and status
        """
        logger.info(
            "ingesting_document",
            object_key=doc.object_key,
            org_id=org_id,
            project_id=project_id,
        )

        try:
            # 1. Download from MinIO
            local_path = self.loader.download(doc)

            # 2. Extract text
            text = extract_text(local_path)
            if not text.strip():
                return IngestionResult(
                    object_key=doc.object_key,
                    chunks_created=0,
                    text_length=0,
                    success=True,
                    error="Empty document — no text extracted",
                )

            # 3. Chunk (hybrid: auto-classifies log vs document)
            chunks = self.chunker.chunk(
                text,
                file_extension=doc.extension,
                extra_metadata={
                    "source_bucket": doc.bucket,
                    "object_key": doc.object_key,
                    "file_type": doc.extension.lstrip("."),
                    "filename": doc.filename,
                },
            )

            if not chunks:
                return IngestionResult(
                    object_key=doc.object_key,
                    chunks_created=0,
                    text_length=len(text),
                    success=True,
                    error="No chunks generated",
                )

            # 4. Embed all chunks
            chunk_texts = [c.text for c in chunks]
            embeddings = self.embedder.embed_texts(chunk_texts)

            # 5. Build vector documents
            vector_docs = []
            for chunk, embedding in zip(chunks, embeddings):
                vector_docs.append(
                    VectorDocument(
                        text=chunk.text,
                        embedding=embedding,
                        metadata={
                            "chunk_index": chunk.chunk_index,
                            "start_char": chunk.start_char,
                            "end_char": chunk.end_char,
                            **chunk.metadata,
                        },
                    )
                )

            # 6. Delete existing chunks for this source (re-indexing support)
            self.vector_store.delete_by_source(org_id, project_id, doc.object_key)

            # 7. Upsert to Qdrant
            self.vector_store.upsert(vector_docs, org_id, project_id)

            logger.info(
                "ingestion_complete",
                object_key=doc.object_key,
                chunks=len(vector_docs),
                text_length=len(text),
            )

            return IngestionResult(
                object_key=doc.object_key,
                chunks_created=len(vector_docs),
                text_length=len(text),
                success=True,
            )

        except Exception as e:
            logger.error(
                "ingestion_failed",
                object_key=doc.object_key,
                error=str(e),
            )
            return IngestionResult(
                object_key=doc.object_key,
                chunks_created=0,
                text_length=0,
                success=False,
                error=str(e),
            )

    def ingest_bucket(
        self,
        org_id: str,
        project_id: str,
        bucket: str | None = None,
        prefix: str = "",
    ) -> list[IngestionResult]:
        """
        Ingest all supported documents from a MinIO bucket.

        Args:
            org_id: Organization ID
            project_id: Project ID
            bucket: Bucket name (defaults to miscellaneous)
            prefix: Object key prefix filter

        Returns:
            List of IngestionResult for each document processed
        """
        results: list[IngestionResult] = []
        for doc in self.loader.scan(bucket, prefix, org_id, project_id):
            result = self.ingest_document(doc, org_id, project_id)
            results.append(result)

        total_chunks = sum(r.chunks_created for r in results)
        successes = sum(1 for r in results if r.success)
        logger.info(
            "bucket_ingestion_complete",
            total_documents=len(results),
            successful=successes,
            total_chunks=total_chunks,
        )

        return results


# ──────────────────────────────────────────────────────────────
# Query Pipeline
# ──────────────────────────────────────────────────────────────

class UnstructuredQueryPipeline:
    """
    Queries the vector store and generates answers using LLM.

    Flow: Query → Embed → Search Qdrant → Build context → LLM → Answer
    """

    def __init__(self) -> None:
        settings = get_settings()
        self.embedder = EmbeddingService(settings.embedding)
        self.vector_store = QdrantStore(
            dimensions=self.embedder.dimensions,
            settings=settings.qdrant,
        )
        self.retrieval = settings.retrieval
        self._llm_client = None

    def _get_llm_client(self):
        """Lazy-load the LLM client."""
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
            else:
                raise ValueError(f"Unsupported LLM provider: {settings.provider}")
        return self._llm_client

    def query(
        self,
        question: str,
        org_id: str,
        project_id: str,
        top_k: int | None = None,
        file_type: str | None = None,
    ) -> RAGQueryResult:
        """
        Answer a question using the unstructured document corpus.

        Args:
            question: Natural language question
            org_id: Organization ID (mandatory)
            project_id: Project ID (mandatory)
            top_k: Override default number of results
            file_type: Filter by document type

        Returns:
            RAGQueryResult with answer and source citations
        """
        logger.info(
            "rag_query",
            question=question[:100],
            org_id=org_id,
            project_id=project_id,
        )

        # 1. Embed the question
        query_vector = self.embedder.embed_query(question)

        # 2. Search Qdrant (scoped by org/project)
        results = self.vector_store.search(
            query_vector=query_vector,
            org_id=org_id,
            project_id=project_id,
            top_k=top_k or self.retrieval.top_k,
            score_threshold=self.retrieval.similarity_threshold,
            file_type=file_type,
        )

        if not results:
            return RAGQueryResult(
                query=question,
                answer="I couldn't find any relevant documents to answer your question. "
                "Please ensure documents have been indexed for this project.",
                sources=[],
            )

        # 3. Build context from search results
        context = self._build_context(results)

        # 4. Generate answer via LLM
        answer = self._generate_answer(question, context)

        return RAGQueryResult(
            query=question,
            answer=answer,
            sources=results,
            context_used=context,
        )

    def _build_context(self, results: list[SearchResult]) -> str:
        """Build a context string from search results for the LLM."""
        settings = get_settings()
        max_chunks = settings.retrieval.max_context_chunks
        selected = results[:max_chunks]

        context_parts = []
        for i, result in enumerate(selected):
            source = result.metadata.get("filename", result.metadata.get("object_key", "unknown"))
            context_parts.append(
                f"[Source {i + 1}: {source} (score: {result.score:.3f})]\n{result.text}"
            )

        return "\n\n---\n\n".join(context_parts)

    def _generate_answer(self, question: str, context: str) -> str:
        """Generate an answer using the LLM with retrieved context."""
        settings = get_settings().llm

        system_prompt = (
            "You are a security operations assistant for the SokWatch platform. "
            "Answer questions based ONLY on the provided context from internal documents. "
            "If the context doesn't contain enough information to answer, say so clearly. "
            "Always cite which source document(s) your answer comes from."
        )

        user_prompt = (
            f"Context from internal documents:\n\n{context}\n\n"
            f"---\n\n"
            f"Question: {question}\n\n"
            f"Answer based on the context above:"
        )

        try:
            if settings.provider in ("openai", "ollama", "azure_openai"):
                client = self._get_llm_client()
                response = client.chat.completions.create(
                    model=settings.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=settings.temperature,
                    max_tokens=settings.max_tokens,
                )
                return response.choices[0].message.content

            elif settings.provider == "anthropic":
                client = self._get_llm_client()
                response = client.messages.create(
                    model=settings.model,
                    system=system_prompt,
                    messages=[{"role": "user", "content": user_prompt}],
                    temperature=settings.temperature,
                    max_tokens=settings.max_tokens,
                )
                return response.content[0].text

        except Exception as e:
            logger.error("llm_generation_failed", error=str(e))
            return f"Error generating answer: {str(e)}"
