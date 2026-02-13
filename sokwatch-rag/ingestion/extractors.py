"""
SokWatch RAG — Text Extractors

Extracts text from various document formats for downstream chunking
and embedding. Uses Docling as the primary extractor for rich documents
(PDF, DOCX, PPTX, XLSX) with layout/table/structure preservation.
Falls back to legacy extractors (PyMuPDF, python-docx, markitdown) if
Docling is not installed.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import structlog

logger = structlog.get_logger(__name__)


class BaseExtractor(ABC):
    """Base class for text extractors."""

    supported_extensions: set[str] = set()

    @abstractmethod
    def extract(self, file_path: Path) -> str:
        """Extract text content from a file."""
        ...

    def can_handle(self, file_path: Path) -> bool:
        return file_path.suffix.lower() in self.supported_extensions


# ──────────────────────────────────────────────────────────────
# Docling Extractor (primary — rich structure preservation)
# ──────────────────────────────────────────────────────────────

class DoclingExtractor(BaseExtractor):
    """
    Extract text from rich documents using IBM Docling.

    Advantages over legacy extractors:
        - PDF: preserves tables, reading order, page layout, code blocks
        - DOCX: full structure with headings and tables
        - PPTX: slide-by-slide extraction with structure
        - XLSX: spreadsheet content as structured markdown
        - HTML: clean conversion preserving semantic elements

    Output is Markdown, which preserves document structure while
    remaining suitable for chunking and embedding.
    """

    supported_extensions = {
        ".pdf", ".docx", ".doc", ".pptx", ".ppt",
        ".xlsx", ".xls", ".html", ".htm",
    }

    def __init__(self) -> None:
        self._converter = None

    def _get_converter(self):
        """Lazy-load the Docling converter (heavy import)."""
        if self._converter is None:
            from docling.document_converter import DocumentConverter
            self._converter = DocumentConverter()
        return self._converter

    def extract(self, file_path: Path) -> str:
        logger.info("extracting_with_docling", file=file_path.name)
        try:
            converter = self._get_converter()
            result = converter.convert(str(file_path))
            text = result.document.export_to_markdown()
            logger.info(
                "docling_extraction_complete",
                file=file_path.name,
                text_length=len(text),
            )
            return text
        except ImportError:
            logger.warning(
                "docling_not_installed",
                file=file_path.name,
                fallback="legacy extractors",
            )
            raise  # let the router try legacy extractors
        except Exception as e:
            logger.error(
                "docling_extraction_failed",
                file=file_path.name,
                error=str(e),
            )
            raise


# ──────────────────────────────────────────────────────────────
# Plain Text Extractor (unchanged — handles logs, configs, etc.)
# ──────────────────────────────────────────────────────────────

class PlainTextExtractor(BaseExtractor):
    """Extract text from plain text files (TXT, MD, LOG, CONF, etc.)."""

    supported_extensions = {
        ".txt", ".md", ".markdown", ".rst",
        ".log", ".conf", ".cfg", ".ini",
        ".yaml", ".yml", ".toml",
        ".json", ".jsonl", ".xml",
        ".csv",
    }

    def extract(self, file_path: Path) -> str:
        logger.info("extracting_plain_text", file=file_path.name)
        encodings = ["utf-8", "utf-8-sig", "latin-1", "cp1252"]
        for encoding in encodings:
            try:
                return file_path.read_text(encoding=encoding)
            except (UnicodeDecodeError, ValueError):
                continue
        # Last resort: read as bytes and decode with errors replaced
        return file_path.read_bytes().decode("utf-8", errors="replace")


# ──────────────────────────────────────────────────────────────
# Legacy Extractors (fallback if Docling is not installed)
# ──────────────────────────────────────────────────────────────

class PDFExtractor(BaseExtractor):
    """Extract text from PDF files using PyMuPDF (legacy fallback)."""

    supported_extensions = {".pdf"}

    def extract(self, file_path: Path) -> str:
        logger.info("extracting_pdf_legacy", file=file_path.name)
        try:
            import pymupdf

            doc = pymupdf.open(str(file_path))
            pages = []
            for page_num, page in enumerate(doc):
                text = page.get_text()
                if text.strip():
                    pages.append(f"[Page {page_num + 1}]\n{text}")
            doc.close()
            return "\n\n".join(pages)
        except ImportError:
            logger.warning("pymupdf_not_installed, falling back to unstructured")
            return self._fallback_extract(file_path)

    def _fallback_extract(self, file_path: Path) -> str:
        """Fallback to unstructured library if PyMuPDF is not available."""
        try:
            from unstructured.partition.pdf import partition_pdf

            elements = partition_pdf(str(file_path))
            return "\n\n".join(str(el) for el in elements)
        except ImportError:
            raise RuntimeError(
                "Neither docling, pymupdf, nor unstructured are installed. "
                "Install one: pip install docling OR pip install pymupdf"
            )


class DOCXExtractor(BaseExtractor):
    """Extract text from Word documents (legacy fallback)."""

    supported_extensions = {".docx", ".doc"}

    def extract(self, file_path: Path) -> str:
        logger.info("extracting_docx_legacy", file=file_path.name)
        if file_path.suffix.lower() == ".doc":
            return self._extract_legacy_doc(file_path)

        try:
            from docx import Document

            doc = Document(str(file_path))
            paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
            return "\n\n".join(paragraphs)
        except ImportError:
            raise RuntimeError("python-docx is not installed. pip install python-docx")

    def _extract_legacy_doc(self, file_path: Path) -> str:
        """Handle legacy .doc files via markitdown or unstructured."""
        try:
            from markitdown import MarkItDown

            md = MarkItDown()
            result = md.convert(str(file_path))
            return result.text_content
        except ImportError:
            logger.warning("markitdown_not_installed", file=file_path.name)
            return f"[Unable to extract .doc file: {file_path.name}]"


class PPTXExtractor(BaseExtractor):
    """Extract text from PowerPoint presentations (legacy fallback)."""

    supported_extensions = {".pptx", ".ppt"}

    def extract(self, file_path: Path) -> str:
        logger.info("extracting_pptx_legacy", file=file_path.name)
        try:
            from markitdown import MarkItDown

            md = MarkItDown()
            result = md.convert(str(file_path))
            return result.text_content
        except ImportError:
            raise RuntimeError("markitdown is not installed. pip install markitdown")


# ──────────────────────────────────────────────────────────────
# Unified Extractor — routes to the correct handler
# ──────────────────────────────────────────────────────────────

# Docling first for rich docs, then legacy fallbacks, then plain text
_EXTRACTORS: list[BaseExtractor] = [
    DoclingExtractor(),   # primary: PDF, DOCX, PPTX, XLSX, HTML
    PDFExtractor(),       # fallback if docling not installed
    DOCXExtractor(),      # fallback if docling not installed
    PPTXExtractor(),      # fallback if docling not installed
    PlainTextExtractor(), # must be last (broadest match)
]


def extract_text(file_path: Path) -> str:
    """
    Extract text from a file using the appropriate extractor.

    Tries Docling first for rich documents (PDF, DOCX, PPTX).
    If Docling is not installed, falls through to legacy extractors.

    Args:
        file_path: Path to the file to extract text from

    Returns:
        Extracted text content as a string

    Raises:
        ValueError: If no extractor supports the file type
    """
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    for extractor in _EXTRACTORS:
        if extractor.can_handle(file_path):
            try:
                text = extractor.extract(file_path)
                logger.info(
                    "extraction_complete",
                    file=file_path.name,
                    extractor=extractor.__class__.__name__,
                    text_length=len(text),
                )
                return text
            except ImportError:
                # Docling or legacy dep not installed — try next extractor
                logger.debug(
                    "extractor_unavailable",
                    extractor=extractor.__class__.__name__,
                    file=file_path.name,
                )
                continue

    raise ValueError(
        f"No extractor supports file type: {file_path.suffix} "
        f"(supported: {', '.join(sorted(ext for e in _EXTRACTORS for ext in e.supported_extensions))})"
    )

