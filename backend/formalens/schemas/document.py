"""Document, page, text and region records produced by ingestion."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from formalens.schemas import SCHEMA_VERSION
from formalens.schemas.common import AnnotationSource, NormBBox, RegionType


class FileKind(StrEnum):
    PDF = "pdf"
    PNG = "png"
    JPEG = "jpeg"
    TIFF = "tiff"


class ProcessingStatus(StrEnum):
    PENDING = "pending"
    PROCESSING = "processing"
    RENDERED = "rendered"  # pages rendered and embedded text extracted; not yet OCR'd / indexed
    INDEXED = "indexed"
    PARTIAL = "partial"  # some pages failed; retryable per page
    FAILED = "failed"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TextSpan(_Model):
    """A run of text with its location. ``confidence`` is None for embedded PDF text (not an OCR estimate)."""

    text: str
    bbox: NormBBox
    source: AnnotationSource
    confidence: float | None = Field(None, ge=0.0, le=1.0)
    low_confidence: bool = False  # OCR score below the configured threshold: not reliable evidence


class PageImage(_Model):
    path: str  # relative to the document directory
    width_px: int = Field(gt=0)
    height_px: int = Field(gt=0)
    dpi: float | None = None


class PageRecord(_Model):
    page_number: int = Field(ge=1)
    width_pt: float | None = None  # displayed (rotation-applied) size in PDF points; None for raster input
    height_pt: float | None = None
    rotation: int = Field(0, description="PDF /Rotate in degrees clockwise, applied before normalisation")
    images: dict[str, PageImage] = Field(default_factory=dict)  # keys: preview | retrieval | detail
    has_embedded_text: bool = False
    text_char_count: int = 0
    needs_ocr: bool = False
    ocr_engine: str | None = None  # set when OCR ran on this page
    ocr_mean_confidence: float | None = None
    region_count: int = 0
    status: ProcessingStatus = ProcessingStatus.PENDING
    error: str | None = None


class Region(_Model):
    region_id: str
    document_id: str
    page_number: int = Field(ge=1)
    type: RegionType
    bbox: NormBBox
    text: str | None = None
    source: AnnotationSource
    confidence: float | None = Field(None, ge=0.0, le=1.0)
    parent_region_id: str | None = None


class DocumentRecord(_Model):
    schema_version: str = SCHEMA_VERSION
    document_id: str
    workspace_id: str
    filename: str
    file_kind: FileKind
    sha256: str
    size_bytes: int
    page_count: int
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    status: ProcessingStatus = ProcessingStatus.PENDING
    metadata: dict[str, str] = Field(default_factory=dict)
    pages: list[PageRecord] = Field(default_factory=list)
