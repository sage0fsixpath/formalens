"""Synchronous ingestion pipeline.

validation → hashing → dedup → storage → rendering → embedded text → OCR (only when needed) → heuristic layout.
Embeddings, graph building and indexing are later stages that consume the artifacts written here.
Async job execution will wrap :func:`ingest_bytes` (Phase 13).
"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass
from pathlib import Path

from formalens.core.config import Settings
from formalens.core.errors import ValidationFailed
from formalens.core.hashing import sha256_bytes
from formalens.ingestion.storage import DocumentStore
from formalens.layout.heuristic import detect_regions
from formalens.ocr.engine import OCREngine
from formalens.rendering.pdf import RenderedPage, iter_pdf_pages, iter_raster_pages
from formalens.schemas.document import (
    DocumentRecord,
    FileKind,
    PageImage,
    PageRecord,
    ProcessingStatus,
)
from formalens.security.files import check_safe_id, sanitize_filename, validate_upload
from formalens.security.pdf_audit import audit_pdf

log = logging.getLogger(__name__)

# Pages with fewer embedded characters than this are flagged for OCR (scans, image-only pages).
MIN_EMBEDDED_CHARS = 20


@dataclass
class IngestResult:
    record: DocumentRecord
    duplicate: bool


def ingest_bytes(
    data: bytes,
    filename: str,
    workspace_id: str,
    store: DocumentStore,
    settings: Settings,
    ocr: OCREngine | None = None,
) -> IngestResult:
    """Ingest one file. Without ``ocr``, pages that need OCR are flagged (``needs_ocr``) but not recognised."""
    check_safe_id(workspace_id)
    kind = validate_upload(data, filename, settings.max_upload_bytes)
    digest = sha256_bytes(data)

    existing = store.find_by_hash(workspace_id, digest)
    if existing:
        return IngestResult(store.load_manifest(workspace_id, existing), duplicate=True)

    metadata: dict[str, str] = {}
    if kind == FileKind.PDF:
        audit = audit_pdf(data)
        metadata["active_content"] = ",".join(sorted(audit.findings)) or "none"
        metadata["encrypted"] = str(audit.encrypted).lower()
        if settings.reject_active_pdf and audit.has_active_content:
            raise ValidationFailed(f"PDF declares active content: {metadata['active_content']}")

    document_id = uuid.uuid4().hex
    ddir = store.document_dir(workspace_id, document_id)
    ddir.mkdir(parents=True, exist_ok=False)
    ext = {FileKind.PDF: "pdf", FileKind.PNG: "png", FileKind.JPEG: "jpg", FileKind.TIFF: "tif"}[kind]
    (ddir / f"original.{ext}").write_bytes(data)

    record = DocumentRecord(
        document_id=document_id,
        workspace_id=workspace_id,
        filename=sanitize_filename(filename),
        file_kind=kind,
        sha256=digest,
        size_bytes=len(data),
        page_count=0,
        status=ProcessingStatus.PROCESSING,
        metadata=metadata,
    )
    store.save_manifest(record)
    try:
        _process_pages(data, kind, ddir, record, settings, pages=None, ocr=ocr)
    except Exception:
        record.status = ProcessingStatus.FAILED
        store.save_manifest(record)
        raise
    store.save_manifest(record)
    store.register_hash(workspace_id, digest, document_id)
    return IngestResult(record, duplicate=False)


def retry_failed_pages(
    workspace_id: str, document_id: str, store: DocumentStore, settings: Settings, ocr: OCREngine | None = None
) -> DocumentRecord:
    """Re-process only pages whose status is FAILED."""
    record = store.load_manifest(workspace_id, document_id)
    failed = {p.page_number for p in record.pages if p.status == ProcessingStatus.FAILED}
    if not failed:
        return record
    ddir = store.document_dir(workspace_id, document_id)
    original = next(ddir.glob("original.*"))
    _process_pages(original.read_bytes(), record.file_kind, ddir, record, settings, pages=failed, ocr=ocr)
    store.save_manifest(record)
    return record


def _process_pages(
    data: bytes,
    kind: FileKind,
    ddir: Path,
    record: DocumentRecord,
    s: Settings,
    pages: set[int] | None,
    ocr: OCREngine | None = None,
) -> None:
    if kind == FileKind.PDF:
        dpis = {"preview": s.render_dpi_preview, "retrieval": s.render_dpi_retrieval, "detail": s.render_dpi_detail}
        it = iter_pdf_pages(data, dpis, s.max_pages, s.max_image_pixels, pages)
    else:
        # Raster: longest side ≈ letter-size page at the configured DPI.
        it = iter_raster_pages(
            data,
            kind,
            round(11 * s.render_dpi_preview),
            round(11 * s.render_dpi_retrieval),
            s.max_pages,
            s.max_image_pixels,
        )
    by_number = {p.page_number: p for p in record.pages}
    for rp in it:
        by_number[rp.page_number] = _write_page(rp, ddir, kind, record.document_id, ocr)
    record.pages = [by_number[k] for k in sorted(by_number)]
    record.page_count = len(record.pages)
    failed = sum(p.status == ProcessingStatus.FAILED for p in record.pages)
    if failed == record.page_count:
        record.status = ProcessingStatus.FAILED
    elif failed:
        record.status = ProcessingStatus.PARTIAL
    else:
        record.status = ProcessingStatus.RENDERED


def _write_page(rp: RenderedPage, ddir: Path, kind: FileKind, document_id: str, ocr: OCREngine | None) -> PageRecord:
    if rp.error:
        log.warning("page %d failed: %s", rp.page_number, rp.error)
        return PageRecord(page_number=rp.page_number, status=ProcessingStatus.FAILED, error=rp.error)
    pdir = ddir / "pages"
    pdir.mkdir(exist_ok=True)
    images: dict[str, PageImage] = {}
    for name, img in rp.images.items():
        rel = f"pages/{rp.page_number:04d}_{name}.png"
        img.save(ddir / rel, format="PNG", optimize=False)
        images[name] = PageImage(path=rel, width_px=img.width, height_px=img.height, dpi=rp.dpis.get(name))
    embedded_chars = sum(len(sp.text) for sp in rp.spans)
    needs_ocr = (kind != FileKind.PDF) or embedded_chars < MIN_EMBEDDED_CHARS
    spans = rp.spans
    ocr_name, ocr_conf = None, None
    if needs_ocr and ocr is not None:
        # OCR on the highest-resolution render; embedded text (if any) is kept, OCR spans are added.
        ocr_spans = ocr.recognize(rp.images["detail"])
        spans = rp.spans + ocr_spans
        ocr_name = ocr.name
        if ocr_spans:
            ocr_conf = round(sum(s.confidence or 0.0 for s in ocr_spans) / len(ocr_spans), 4)
    tdir = ddir / "text"
    tdir.mkdir(exist_ok=True)
    (tdir / f"{rp.page_number:04d}.json").write_text(
        json.dumps([sp.model_dump(mode="json") for sp in spans], ensure_ascii=False), "utf-8"
    )
    regions = detect_regions(spans, document_id, rp.page_number)
    rdir = ddir / "regions"
    rdir.mkdir(exist_ok=True)
    (rdir / f"{rp.page_number:04d}.json").write_text(
        json.dumps([r.model_dump(mode="json") for r in regions], ensure_ascii=False), "utf-8"
    )
    w_pt, h_pt = rp.geometry.display_size if rp.geometry else (None, None)
    return PageRecord(
        page_number=rp.page_number,
        width_pt=w_pt,
        height_pt=h_pt,
        rotation=rp.geometry.rotation if rp.geometry else 0,
        images=images,
        has_embedded_text=embedded_chars > 0,
        text_char_count=sum(len(sp.text) for sp in spans),
        needs_ocr=needs_ocr and ocr is None,  # still pending only if no engine ran
        ocr_engine=ocr_name,
        ocr_mean_confidence=ocr_conf,
        region_count=len(regions),
        status=ProcessingStatus.RENDERED,  # embeddings / indexing are later stages
    )
