import io
import json

import pytest
from PIL import Image

from formalens.core.errors import ValidationFailed
from formalens.ingestion.pipeline import ingest_bytes, retry_failed_pages
from formalens.schemas.document import FileKind, ProcessingStatus
from pdf_factory import make_pdf

WS = "ws1"


def _invoice_pdf() -> bytes:
    return make_pdf(
        [
            [
                (72, 720, "INVOICE INV-2025-0042"),
                (72, 690, "Total due 1,250.00 USD"),
                (72, 660, "Payment terms Net 30"),
            ],
            [(72, 720, "Purchase order PO-77 quantity 40 units")],
        ]
    )


def test_pdf_ingestion_writes_artifacts(store, settings):
    res = ingest_bytes(_invoice_pdf(), "invoice.pdf", WS, store, settings)
    rec = res.record
    assert not res.duplicate
    assert rec.file_kind == FileKind.PDF and rec.page_count == 2
    assert rec.status == ProcessingStatus.RENDERED
    ddir = store.document_dir(WS, rec.document_id)
    assert (ddir / "original.pdf").read_bytes() == _invoice_pdf()
    for p in rec.pages:
        assert set(p.images) == {"preview", "retrieval", "detail"}
        for im in p.images.values():
            assert (ddir / im.path).exists()
        assert p.has_embedded_text and not p.needs_ocr
    spans = json.loads((ddir / "text" / "0001.json").read_text("utf-8"))
    assert any("INV-2025-0042" in s["text"] for s in spans)
    assert store.load_manifest(WS, rec.document_id) == rec


def test_duplicate_upload_detected(store, settings):
    a = ingest_bytes(_invoice_pdf(), "a.pdf", WS, store, settings)
    b = ingest_bytes(_invoice_pdf(), "b.pdf", WS, store, settings)
    assert b.duplicate and b.record.document_id == a.record.document_id
    # Different workspace: not shared (workspace isolation).
    c = ingest_bytes(_invoice_pdf(), "a.pdf", "ws2", store, settings)
    assert not c.duplicate and c.record.document_id != a.record.document_id
    assert [d.document_id for d in store.list_documents("ws2")] == [c.record.document_id]


def test_image_ingestion_flags_ocr(store, settings):
    buf = io.BytesIO()
    Image.new("RGB", (1600, 1200), "white").save(buf, "JPEG")
    rec = ingest_bytes(buf.getvalue(), "scan.jpg", WS, store, settings).record
    assert rec.file_kind == FileKind.JPEG and rec.page_count == 1
    assert rec.pages[0].needs_ocr and not rec.pages[0].has_embedded_text
    assert max(rec.pages[0].images["detail"].width_px, rec.pages[0].images["detail"].height_px) == 1600


def test_multipage_tiff(store, settings):
    frames = [Image.new("RGB", (300, 400), c) for c in ("white", "gray", "black")]
    buf = io.BytesIO()
    frames[0].save(buf, "TIFF", save_all=True, append_images=frames[1:])
    rec = ingest_bytes(buf.getvalue(), "fax.tiff", WS, store, settings).record
    assert rec.page_count == 3


def test_image_pixel_bomb_rejected(store, settings):
    settings.max_image_pixels = 1_000_000
    buf = io.BytesIO()
    Image.new("1", (3000, 3000)).save(buf, "PNG")  # tiny file, 9 MP when decoded
    with pytest.raises(ValidationFailed):
        ingest_bytes(buf.getvalue(), "bomb.png", WS, store, settings)


def test_delete_removes_everything(store, settings):
    rec = ingest_bytes(_invoice_pdf(), "a.pdf", WS, store, settings).record
    ddir = store.document_dir(WS, rec.document_id)
    store.delete_document(WS, rec.document_id)
    assert not ddir.exists()
    assert store.find_by_hash(WS, rec.sha256) is None
    again = ingest_bytes(_invoice_pdf(), "a.pdf", WS, store, settings)
    assert not again.duplicate


def test_retry_only_failed_pages(store, settings):
    rec = ingest_bytes(_invoice_pdf(), "a.pdf", WS, store, settings).record
    rec.pages[1].status = ProcessingStatus.FAILED
    rec.pages[1].images = {}
    rec.status = ProcessingStatus.PARTIAL
    store.save_manifest(rec)
    fixed = retry_failed_pages(WS, rec.document_id, store, settings)
    assert fixed.status == ProcessingStatus.RENDERED
    assert fixed.pages[1].images and fixed.pages[0] == rec.pages[0]


def test_bad_workspace_id_rejected(store, settings):
    with pytest.raises(ValidationFailed):
        ingest_bytes(_invoice_pdf(), "a.pdf", "../escape", store, settings)
