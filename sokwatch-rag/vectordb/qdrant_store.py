"""
SokWatch RAG — Qdrant Vector Store

Manages document chunk storage and semantic search in Qdrant,
with mandatory multi-tenant filtering by org_id and project_id.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any

import structlog
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse

from config import QdrantSettings, get_settings

logger = structlog.get_logger(__name__)


@dataclass
class VectorDocument:
    """A document chunk with its embedding and metadata, ready for Qdrant."""

    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    text: str = ""
    embedding: list[float] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchResult:
    """A single search result from Qdrant."""

    id: str
    text: str
    score: float
    metadata: dict[str, Any]


class QdrantStore:
    """
    Qdrant vector store with multi-tenant isolation.

    Every operation requires org_id and project_id to enforce
    data isolation between tenants.

    Usage:
        store = QdrantStore(dimensions=384)
        store.ensure_collection()
        store.upsert(documents, org_id="org-1", project_id="proj-1")
        results = store.search(query_vector, org_id="org-1", project_id="proj-1")
    """

    def __init__(
        self,
        dimensions: int,
        settings: QdrantSettings | None = None,
    ) -> None:
        self.settings = settings or get_settings().qdrant
        self.dimensions = dimensions
        self.client = QdrantClient(
            host=self.settings.host,
            port=self.settings.port,
            api_key=self.settings.api_key,
            prefer_grpc=True,
            grpc_port=self.settings.grpc_port,
        )
        self.collection_name = f"{self.settings.collection_prefix}_docs"
        logger.info(
            "qdrant_store_initialized",
            collection=self.collection_name,
            dimensions=dimensions,
            host=self.settings.host,
        )

    def ensure_collection(self) -> None:
        """Create the collection if it doesn't exist."""
        try:
            self.client.get_collection(self.collection_name)
            logger.info("collection_exists", collection=self.collection_name)
        except (UnexpectedResponse, Exception):
            logger.info("creating_collection", collection=self.collection_name)
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=self.dimensions,
                    distance=models.Distance.COSINE,
                    on_disk=True,
                ),
                hnsw_config=models.HnswConfigDiff(
                    m=self.settings.hnsw_m,
                    ef_construct=self.settings.hnsw_ef,
                ),
                # Create payload indexes for multi-tenant filtering
                optimizers_config=models.OptimizersConfigDiff(
                    indexing_threshold=10000,
                ),
            )
            # Create indexes for fast filtering
            for field_name in ["org_id", "project_id", "source_bucket", "file_type"]:
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field_name,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )
            logger.info("collection_created", collection=self.collection_name)

    def upsert(
        self,
        documents: list[VectorDocument],
        org_id: str,
        project_id: str,
        batch_size: int = 100,
    ) -> int:
        """
        Upsert document chunks into Qdrant.

        Args:
            documents: List of VectorDocuments with embeddings
            org_id: Organization ID (mandatory for multi-tenancy)
            project_id: Project ID (mandatory for multi-tenancy)
            batch_size: Number of points per upsert batch

        Returns:
            Number of documents upserted
        """
        if not org_id or not project_id:
            raise ValueError("org_id and project_id are required for multi-tenant isolation")

        logger.info(
            "upserting_documents",
            count=len(documents),
            org_id=org_id,
            project_id=project_id,
        )

        points = []
        for doc in documents:
            payload = {
                "text": doc.text,
                "org_id": org_id,
                "project_id": project_id,
                **doc.metadata,
            }
            points.append(
                models.PointStruct(
                    id=doc.id,
                    vector=doc.embedding,
                    payload=payload,
                )
            )

        # Batch upsert
        total = 0
        for i in range(0, len(points), batch_size):
            batch = points[i : i + batch_size]
            self.client.upsert(
                collection_name=self.collection_name,
                points=batch,
            )
            total += len(batch)

        logger.info("upsert_complete", total=total)
        return total

    def search(
        self,
        query_vector: list[float],
        org_id: str,
        project_id: str,
        top_k: int = 5,
        score_threshold: float = 0.0,
        file_type: str | None = None,
        metadata_filters: dict[str, list[str]] | None = None,
    ) -> list[SearchResult]:
        """
        Search for similar document chunks, scoped by org/project.

        Args:
            query_vector: The query embedding vector
            org_id: Organization ID (mandatory filter)
            project_id: Project ID (mandatory filter)
            top_k: Number of results to return
            score_threshold: Minimum similarity score
            file_type: Optional file type filter
            metadata_filters: Optional payload filters as {field: [values]}.
                              Uses MatchAny — works for both scalar and array
                              payload fields (e.g. source_ips, dest_ips).

        Returns:
            List of SearchResult ordered by similarity
        """
        if not org_id or not project_id:
            raise ValueError("org_id and project_id are required for multi-tenant isolation")

        # Build mandatory tenant filter
        must_conditions = [
            models.FieldCondition(
                key="org_id",
                match=models.MatchValue(value=org_id),
            ),
            models.FieldCondition(
                key="project_id",
                match=models.MatchValue(value=project_id),
            ),
        ]

        if file_type:
            must_conditions.append(
                models.FieldCondition(
                    key="file_type",
                    match=models.MatchValue(value=file_type),
                )
            )

        # Apply entity-based metadata filters (for correlation queries)
        should_conditions: list[models.FieldCondition] = []
        if metadata_filters:
            for field, values in metadata_filters.items():
                for val in values:
                    should_conditions.append(
                        models.FieldCondition(
                            key=field,
                            match=models.MatchValue(value=val),
                        )
                    )

        # Build the filter: must (tenant) + should (at least one entity match)
        if should_conditions:
            query_filter = models.Filter(
                must=must_conditions,
                should=should_conditions,
            )
        else:
            query_filter = models.Filter(must=must_conditions)

        logger.info(
            "searching_qdrant",
            org_id=org_id,
            project_id=project_id,
            top_k=top_k,
            file_type=file_type,
            metadata_filter_fields=list(metadata_filters.keys()) if metadata_filters else [],
        )

        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=top_k,
            score_threshold=score_threshold,
            with_payload=True,
        )

        search_results = []
        for point in results.points:
            payload = point.payload or {}
            search_results.append(
                SearchResult(
                    id=str(point.id),
                    text=payload.get("text", ""),
                    score=point.score,
                    metadata={
                        k: v for k, v in payload.items() if k != "text"
                    },
                )
            )

        logger.info("search_complete", results_found=len(search_results))
        return search_results

    def delete_by_source(
        self,
        org_id: str,
        project_id: str,
        object_key: str,
    ) -> None:
        """Delete all chunks for a specific source document (for re-indexing)."""
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="org_id",
                            match=models.MatchValue(value=org_id),
                        ),
                        models.FieldCondition(
                            key="project_id",
                            match=models.MatchValue(value=project_id),
                        ),
                        models.FieldCondition(
                            key="object_key",
                            match=models.MatchValue(value=object_key),
                        ),
                    ]
                )
            ),
        )
        logger.info(
            "deleted_source_chunks",
            org_id=org_id,
            project_id=project_id,
            object_key=object_key,
        )

    def collection_info(self) -> dict:
        """Get collection stats."""
        info = self.client.get_collection(self.collection_name)
        return {
            "name": self.collection_name,
            "vectors_count": info.vectors_count,
            "points_count": info.points_count,
            "status": info.status.value,
        }

    def count(self, org_id: str, project_id: str) -> int:
        """Count chunks for a specific org/project."""
        try:
            result = self.client.count(
                collection_name=self.collection_name,
                count_filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="org_id",
                            match=models.MatchValue(value=org_id),
                        ),
                        models.FieldCondition(
                            key="project_id",
                            match=models.MatchValue(value=project_id),
                        ),
                    ]
                ),
                exact=True,
            )
            return result.count
        except Exception:
            return 0
