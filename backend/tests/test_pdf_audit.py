import zlib

import pytest

from formalens.core.errors import ValidationFailed
from formalens.ingestion.pipeline import ingest_bytes
from formalens.security.pdf_audit import audit_pdf
from pdf_factory import make_pdf


def _with_js(plain: bool) -> bytes:
    base = make_pdf([[(72, 700, "hello")]])
    payload = b"<< /Type /Action /S /JavaScript /JS (app.alert(1)) >>"
    if plain:
        extra = b"9 0 obj\n" + payload + b"\nendobj\n"
    else:
        comp = zlib.compress(payload)
        extra = (
            b"9 0 obj\n<< /Length %d /Filter /FlateDecode >>\nstream\n" % len(comp) + comp + b"\nendstream\nendobj\n"
        )
    i = base.rindex(b"xref")
    return base[:i] + extra + base[i:]  # appended object (xref offsets stale; PDFium tolerates it)


def test_clean_pdf_has_no_findings():
    a = audit_pdf(make_pdf([[(72, 700, "Invoice")]]))
    assert a.findings == {} and not a.has_active_content and not a.encrypted


@pytest.mark.parametrize("plain", [True, False])
def test_javascript_detected_plain_and_in_flate_stream(plain):
    a = audit_pdf(_with_js(plain))
    assert a.findings.get("javascript", 0) >= 1 and a.has_active_content
    if not plain:
        assert a.inspected_streams >= 1


def test_name_prefix_is_not_a_false_positive():
    a = audit_pdf(make_pdf([[(72, 700, "x")]]) + b"/JSONData /AAPL")
    assert "javascript" not in a.findings and "additional_actions" not in a.findings


def test_inflate_budget_bounds_bombs(monkeypatch):
    import formalens.security.pdf_audit as mod

    monkeypatch.setattr(mod, "MAX_INFLATE", 1000)
    bomb = zlib.compress(b"\0" * 5_000_000)
    data = b"%PDF-1.4\n1 0 obj\n<< /Filter /FlateDecode >>\nstream\n" + bomb + b"\nendstream\nendobj\n"
    data += data  # two streams: the second is skipped once the budget is spent
    a = audit_pdf(data)
    assert a.inspected_streams == 1 and a.skipped_streams == 1


def test_ingestion_records_and_optionally_rejects(store, settings):
    rec = ingest_bytes(_with_js(True), "a.pdf", "ws", store, settings).record
    assert rec.metadata["active_content"] == "javascript"
    settings.reject_active_pdf = True
    with pytest.raises(ValidationFailed):
        ingest_bytes(_with_js(False), "b.pdf", "ws", store, settings)
