"""
SokWatch RAG — FastAPI Application

REST API endpoints for the RAG system:
- POST /api/rag/query      — Ask a question (auto-routes to correct pipeline)
- POST /api/rag/correlate  — Entity-based cross-source correlation
- POST /api/rag/ingest     — Ingest documents from MinIO
- GET  /api/rag/health     — Health check
- GET  /api/rag/status     — Collection stats
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import Any

import structlog
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pathlib import Path
from pydantic import BaseModel, Field

from config import get_settings
from pipelines.entity_extractor import extract_entities
from pipelines.unstructured_rag import UnstructuredIngestionPipeline
from router.query_router import HybridResult, QueryIntent, QueryRouter

logger = structlog.get_logger(__name__)


# ──────────────────────────────────────────────────────────────
# Request/Response models
# ──────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    """Request body for the /query endpoint."""

    question: str = Field(..., description="Natural language question", min_length=3)
    org_id: str = Field(..., description="Organization ID")
    project_id: str = Field(..., description="Project ID")
    intent: str | None = Field(
        None,
        description="Force query intent: 'unstructured', 'structured', 'hybrid', or 'correlation'",
    )
    top_k: int = Field(5, description="Number of vector search results", ge=1, le=50)
    sources: list[str] | None = Field(
        None,
        description="For correlation: data sources to query. "
        "Valid: 'qdrant', 'postgresql', 'questdb', 'clickhouse'. None = all.",
    )


class CorrelateRequest(BaseModel):
    """Request body for the /correlate endpoint."""

    question: str = Field(..., description="Natural language question containing entities", min_length=3)
    org_id: str = Field(..., description="Organization ID")
    project_id: str = Field(..., description="Project ID")
    top_k: int = Field(10, description="Number of Qdrant results", ge=1, le=50)
    sources: list[str] | None = Field(
        None,
        description="Data sources to query. "
        "Valid: 'qdrant', 'postgresql', 'questdb', 'clickhouse'. None = all.",
    )


class QueryResponse(BaseModel):
    """Response body for the /query endpoint."""

    query: str
    intent: str
    answer: str
    sources: list[dict[str, Any]]
    metadata: dict[str, Any] = {}


class IngestRequest(BaseModel):
    """Request body for the /ingest endpoint."""

    org_id: str = Field(..., description="Organization ID")
    project_id: str = Field(..., description="Project ID")
    bucket: str | None = Field(None, description="MinIO bucket (default: miscellaneous)")
    prefix: str = Field("", description="Object key prefix filter")


class IngestResponse(BaseModel):
    """Response body for the /ingest endpoint."""

    total_documents: int
    successful: int
    failed: int
    total_chunks: int
    details: list[dict[str, Any]]


class HealthResponse(BaseModel):
    """Response body for the /health endpoint."""

    status: str
    version: str
    services: dict[str, str]


# ──────────────────────────────────────────────────────────────
# Application
# ──────────────────────────────────────────────────────────────

# Global instances (lazy-initialized)
_router: QueryRouter | None = None
_ingestion: UnstructuredIngestionPipeline | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events."""
    logger.info("rag_server_starting")
    settings = get_settings()
    logger.info(
        "configuration_loaded",
        llm_provider=settings.llm.provider,
        llm_model=settings.llm.model,
        embedding_provider=settings.embedding.provider,
        embedding_model=settings.embedding.model,
        qdrant_host=settings.qdrant.host,
    )
    yield
    logger.info("rag_server_shutdown")


app = FastAPI(
    title="SokWatch RAG API",
    description="Hybrid RAG system for querying unstructured documents and structured databases",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS
settings = get_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.server.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_router() -> QueryRouter:
    global _router
    if _router is None:
        _router = QueryRouter()
    return _router


def get_ingestion() -> UnstructuredIngestionPipeline:
    global _ingestion
    if _ingestion is None:
        _ingestion = UnstructuredIngestionPipeline()
    return _ingestion


# ──────────────────────────────────────────────────────────────
# Endpoints
# ──────────────────────────────────────────────────────────────

@app.get("/api/rag/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        version="0.1.0",
        services={
            "llm": f"{settings.llm.provider}/{settings.llm.model}",
            "embedding": f"{settings.embedding.provider}/{settings.embedding.model}",
            "qdrant": settings.qdrant.url,
        },
    )


@app.get("/api/rag/ingest/status")
async def ingest_status(org_id: str, project_id: str):
    """Check if data has been ingested for this org/project."""
    try:
        pipeline = get_ingestion()
        count = pipeline.vector_store.count(org_id, project_id)
        return {"org_id": org_id, "project_id": project_id, "chunk_count": count, "ingested": count > 0}
    except Exception as e:
        return {"org_id": org_id, "project_id": project_id, "chunk_count": 0, "ingested": False, "error": str(e)}


@app.post("/api/rag/ingest")
async def ingest_with_progress(request: IngestRequest):
    """
    Ingest documents from MinIO with real-time SSE progress updates.

    Streams JSON events:
      - scanning: bucket scan started, file count
      - processing: per-file progress (current/total, chunks, status)
      - error: per-file error
      - complete: final summary
    """
    def _stream():
        try:
            pipeline = get_ingestion()
            loader = pipeline.loader
            bucket = request.bucket or settings.minio.bucket

            # 1. Scan for files first (collect from generator)
            _emit = lambda d: f"data: {json.dumps(d)}\n\n"

            yield _emit({"step": "scanning", "message": f"Scanning bucket '{bucket}'..."})

            docs = list(loader.scan(bucket, request.prefix, request.org_id, request.project_id))
            total = len(docs)

            if total == 0:
                yield _emit({"step": "complete", "total_files": 0, "total_chunks": 0, "successful": 0, "failed": 0, "message": "No supported files found in bucket."})
                return

            yield _emit({"step": "scanning", "message": f"Found {total} file(s)", "total": total})

            # 2. Process each file
            total_chunks = 0
            successful = 0
            failed = 0

            for idx, doc in enumerate(docs, 1):
                yield _emit({
                    "step": "processing",
                    "file": doc.filename,
                    "size": doc.size,
                    "current": idx,
                    "total": total,
                    "status": "started",
                })

                try:
                    result = pipeline.ingest_document(doc, request.org_id, request.project_id)

                    if result.success:
                        successful += 1
                        total_chunks += result.chunks_created
                        yield _emit({
                            "step": "processing",
                            "file": doc.filename,
                            "current": idx,
                            "total": total,
                            "status": "done",
                            "chunks": result.chunks_created,
                            "text_length": result.text_length,
                        })
                    else:
                        failed += 1
                        yield _emit({
                            "step": "error",
                            "file": doc.filename,
                            "current": idx,
                            "total": total,
                            "error": result.error or "Unknown error",
                        })

                except Exception as e:
                    failed += 1
                    yield _emit({
                        "step": "error",
                        "file": doc.filename,
                        "current": idx,
                        "total": total,
                        "error": str(e),
                    })

            # 3. Done
            yield _emit({
                "step": "complete",
                "total_files": total,
                "total_chunks": total_chunks,
                "successful": successful,
                "failed": failed,
            })

        except Exception as e:
            logger.error("ingest_stream_error", error=str(e))
            yield f"data: {json.dumps({'step': 'error', 'message': str(e), 'fatal': True})}\n\n"

    return StreamingResponse(_stream(), media_type="text/event-stream")


@app.post("/api/rag/query", response_model=QueryResponse)
async def query_rag(request: QueryRequest):
    """
    Ask a natural language question.

    The query router will automatically classify intent and route to
    the appropriate pipeline (unstructured RAG, Text-to-SQL, or hybrid).
    """
    logger.info(
        "api_query",
        question=request.question[:100],
        org_id=request.org_id,
        project_id=request.project_id,
        intent=request.intent,
    )

    try:
        router = get_router()

        # Parse forced intent if provided
        force_intent = None
        if request.intent:
            try:
                force_intent = QueryIntent(request.intent)
            except ValueError:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid intent: {request.intent}. "
                    "Use 'unstructured', 'structured', 'hybrid', or 'correlation'.",
                )

        result: HybridResult = router.query(
            question=request.question,
            org_id=request.org_id,
            project_id=request.project_id,
            force_intent=force_intent,
            sources=request.sources,
        )

        # Build metadata based on intent type
        metadata: dict[str, Any] = {
            "has_unstructured": result.unstructured_result is not None,
            "has_structured": result.structured_result is not None,
            "has_correlation": result.correlation_result is not None,
        }
        if result.structured_result:
            metadata["structured_sql"] = result.structured_result.generated_sql
            metadata["structured_row_count"] = result.structured_result.row_count
        if result.correlation_result:
            metadata["entities"] = [
                {"type": e.type.value, "value": e.value}
                for e in result.correlation_result.entities
            ]
            metadata["qdrant_hits"] = len(result.correlation_result.qdrant_results)
            metadata["structured_sources"] = len(result.correlation_result.source_results)

        return QueryResponse(
            query=result.query,
            intent=result.intent.value,
            answer=result.merged_answer,
            sources=result.sources,
            metadata=metadata,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error("query_failed", error=str(e))
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")


@app.post("/api/rag/correlate", response_model=QueryResponse)
async def correlate_entity(request: CorrelateRequest):
    """
    Correlate entities across all data sources.

    Extracts IPs, hashes, domains, CVEs from the question, then fans out
    to Qdrant, PostgreSQL, QuestDB, and ClickHouse for a unified answer.
    """
    logger.info(
        "api_correlate",
        question=request.question[:100],
        org_id=request.org_id,
    )

    try:
        entities = extract_entities(request.question)
        if not entities:
            raise HTTPException(
                status_code=400,
                detail="No correlatable entities found in the question. "
                "Include an IP, hash, domain, or CVE to correlate.",
            )

        router = get_router()
        result = router.correlator.correlate(
            query=request.question,
            org_id=request.org_id,
            project_id=request.project_id,
            entities=entities,
            top_k=request.top_k,
            sources=request.sources,
        )

        # Build sources
        sources: list[dict[str, Any]] = []
        for sr in result.qdrant_results:
            sources.append({
                "type": "log_chunk",
                "source": sr.metadata.get("filename", "unknown"),
                "score": sr.score,
            })
        for sr in result.source_results:
            if sr.row_count > 0:
                sources.append({
                    "type": "database",
                    "source": sr.source_name,
                    "row_count": sr.row_count,
                })

        return QueryResponse(
            query=result.query,
            intent="correlation",
            answer=result.answer,
            sources=sources,
            metadata={
                "entities": [
                    {"type": e.type.value, "value": e.value}
                    for e in result.entities
                ],
                "qdrant_hits": len(result.qdrant_results),
                "structured_sources_queried": len(result.source_results),
                "structured_sources_with_data": sum(
                    1 for sr in result.source_results if sr.row_count > 0
                ),
            },
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error("correlation_failed", error=str(e))
        raise HTTPException(status_code=500, detail=f"Correlation failed: {str(e)}")

@app.post("/api/rag/ingest", response_model=IngestResponse)
async def ingest_documents(request: IngestRequest):
    """
    Ingest documents from MinIO into the vector store.

    Scans the specified bucket/prefix, extracts text, chunks,
    embeds, and stores in Qdrant.
    """
    logger.info(
        "api_ingest",
        org_id=request.org_id,
        project_id=request.project_id,
        bucket=request.bucket,
        prefix=request.prefix,
    )

    try:
        pipeline = get_ingestion()
        results = pipeline.ingest_bucket(
            org_id=request.org_id,
            project_id=request.project_id,
            bucket=request.bucket,
            prefix=request.prefix,
        )

        successes = [r for r in results if r.success]
        failures = [r for r in results if not r.success]

        return IngestResponse(
            total_documents=len(results),
            successful=len(successes),
            failed=len(failures),
            total_chunks=sum(r.chunks_created for r in results),
            details=[
                {
                    "object_key": r.object_key,
                    "success": r.success,
                    "chunks_created": r.chunks_created,
                    "text_length": r.text_length,
                    "error": r.error,
                }
                for r in results
            ],
        )

    except Exception as e:
        logger.error("ingestion_failed", error=str(e))
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")


@app.get("/api/rag/status")
async def rag_status():
    """Get RAG system status and vector collection stats."""
    try:
        router = get_router()
        store = router.unstructured.vector_store
        info = store.collection_info()
        return {
            "status": "operational",
            "collection": info,
            "config": {
                "llm": f"{settings.llm.provider}/{settings.llm.model}",
                "embedding": f"{settings.embedding.provider}/{settings.embedding.model}",
                "chunk_strategy": settings.chunk.strategy,
                "chunk_size": settings.chunk.size,
            },
        }
    except Exception as e:
        return {
            "status": "degraded",
            "error": str(e),
        }


# ──────────────────────────────────────────────────────────────
# Frontend static files
# ──────────────────────────────────────────────────────────────

_FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

if _FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(_FRONTEND_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def serve_frontend():
        """Serve the SokWatch RAG frontend."""
        return FileResponse(str(_FRONTEND_DIR / "index.html"))
else:
    logger.warning("frontend_dir_missing", path=str(_FRONTEND_DIR))


# ──────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    settings = get_settings()
    uvicorn.run(
        "api.main:app",
        host=settings.server.host,
        port=settings.server.port,
        log_level=settings.server.log_level.lower(),
        reload=True,
    )
