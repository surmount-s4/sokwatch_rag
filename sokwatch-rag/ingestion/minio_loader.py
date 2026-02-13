"""
SokWatch RAG — MinIO Document Loader

Discovers and downloads documents from the MinIO miscellaneous bucket
for embedding and indexing into the vector database.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Generator

import structlog
from minio import Minio
from minio.datatypes import Object as MinioObject

from config import MinIOSettings, get_settings

logger = structlog.get_logger(__name__)

# File types we can extract text from
SUPPORTED_EXTENSIONS = {
    ".pdf", ".docx", ".doc", ".pptx", ".ppt",
    ".txt", ".md", ".markdown", ".rst",
    ".csv", ".json", ".jsonl",
    ".yaml", ".yml", ".toml", ".ini", ".xml",
    ".log", ".conf", ".cfg",
    ".html", ".htm",
}


@dataclass
class MinioDocument:
    """Represents a document discovered in MinIO."""

    bucket: str
    object_key: str
    size: int
    content_type: str | None = None
    etag: str | None = None
    org_id: str | None = None
    project_id: str | None = None
    local_path: Path | None = None
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def filename(self) -> str:
        return Path(self.object_key).name

    @property
    def extension(self) -> str:
        return Path(self.object_key).suffix.lower()

    @property
    def is_supported(self) -> bool:
        return self.extension in SUPPORTED_EXTENSIONS


class MinIODocumentLoader:
    """
    Loads documents from MinIO for RAG ingestion.

    Supports two modes:
    - scan(): List and yield all supported documents in a bucket
    - download(): Download a specific document to a temp path for processing
    """

    def __init__(self, settings: MinIOSettings | None = None) -> None:
        self.settings = settings or get_settings().minio
        self.client = Minio(
            endpoint=self.settings.endpoint,
            access_key=self.settings.access_key,
            secret_key=self.settings.secret_key,
            secure=self.settings.secure,
        )
        self._temp_dir = tempfile.mkdtemp(prefix="sokwatch_rag_")

    def scan(
        self,
        bucket: str | None = None,
        prefix: str = "",
        org_id: str | None = None,
        project_id: str | None = None,
    ) -> Generator[MinioDocument, None, None]:
        """
        Scan a MinIO bucket for supported documents.

        Args:
            bucket: Bucket name (defaults to configured miscellaneous bucket)
            prefix: Object key prefix to filter by
            org_id: Organization ID for multi-tenant scoping
            project_id: Project ID for multi-tenant scoping

        Yields:
            MinioDocument for each supported file found
        """
        target_bucket = bucket or self.settings.bucket
        logger.info(
            "scanning_minio_bucket",
            bucket=target_bucket,
            prefix=prefix,
            org_id=org_id,
            project_id=project_id,
        )

        try:
            objects = self.client.list_objects(
                target_bucket,
                prefix=prefix,
                recursive=True,
            )

            count = 0
            for obj in objects:
                doc = self._object_to_document(
                    obj, target_bucket, org_id, project_id
                )
                if doc and doc.is_supported:
                    count += 1
                    yield doc

            logger.info("scan_complete", bucket=target_bucket, documents_found=count)

        except Exception as e:
            logger.error("scan_failed", bucket=target_bucket, error=str(e))
            raise

    def download(self, doc: MinioDocument) -> Path:
        """
        Download a MinIO document to a local temporary path.

        Args:
            doc: The MinioDocument to download

        Returns:
            Path to the downloaded local file
        """
        local_path = Path(self._temp_dir) / doc.filename
        logger.info(
            "downloading_document",
            bucket=doc.bucket,
            object_key=doc.object_key,
            local_path=str(local_path),
        )

        try:
            self.client.fget_object(
                doc.bucket,
                doc.object_key,
                str(local_path),
            )
            doc.local_path = local_path
            logger.info(
                "download_complete",
                object_key=doc.object_key,
                size_bytes=doc.size,
            )
            return local_path

        except Exception as e:
            logger.error(
                "download_failed",
                object_key=doc.object_key,
                error=str(e),
            )
            raise

    def get_document_metadata(self, bucket: str, object_key: str) -> dict:
        """Get metadata for a specific MinIO object."""
        stat = self.client.stat_object(bucket, object_key)
        return {
            "size": stat.size,
            "content_type": stat.content_type,
            "etag": stat.etag,
            "last_modified": str(stat.last_modified),
            "metadata": dict(stat.metadata) if stat.metadata else {},
        }

    def _object_to_document(
        self,
        obj: MinioObject,
        bucket: str,
        org_id: str | None,
        project_id: str | None,
    ) -> MinioDocument | None:
        """Convert a MinIO object listing to a MinioDocument."""
        if obj.is_dir or obj.size == 0:
            return None

        return MinioDocument(
            bucket=bucket,
            object_key=obj.object_name,
            size=obj.size,
            content_type=obj.content_type,
            etag=obj.etag,
            org_id=org_id,
            project_id=project_id,
        )

    def cleanup(self) -> None:
        """Remove temporary downloaded files."""
        import shutil

        if Path(self._temp_dir).exists():
            shutil.rmtree(self._temp_dir)
            logger.info("temp_dir_cleaned", path=self._temp_dir)
