import io
from pathlib import Path

import pytest
from PIL import Image

from formalens.core.errors import FileTooLarge, UnsupportedFileType, ValidationFailed
from formalens.schemas.document import FileKind
from formalens.security.files import (
    check_safe_id,
    detect_file_kind,
    safe_join,
    sanitize_filename,
    validate_upload,
)
from pdf_factory import make_pdf


def _png() -> bytes:
    b = io.BytesIO()
    Image.new("RGB", (4, 4)).save(b, "PNG")
    return b.getvalue()


def test_detects_by_signature_not_extension():
    assert detect_file_kind(make_pdf([[(10, 10, "x")]])) == FileKind.PDF
    assert detect_file_kind(_png()) == FileKind.PNG
    with pytest.raises(UnsupportedFileType):
        detect_file_kind(b"<html><script>alert(1)</script>")


def test_extension_mismatch_rejected():
    with pytest.raises(UnsupportedFileType):
        validate_upload(_png(), "invoice.pdf", 10_000)


def test_disguised_executable_rejected():
    with pytest.raises(UnsupportedFileType):
        validate_upload(b"MZ\x90\x00" + b"\x00" * 100, "report.pdf", 10_000)


def test_size_limits():
    with pytest.raises(FileTooLarge):
        validate_upload(_png(), "a.png", 10)
    with pytest.raises(ValidationFailed):
        validate_upload(b"", "a.png", 10)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("../../etc/passwd", "passwd"),
        ("C:\\Windows\\system32\\evil.pdf", "evil.pdf"),
        ("rep<ort>|2025.pdf", "rep_ort__2025.pdf"),
        ("\x00\x1b.pdf", "pdf"),
        ("", "document"),
    ],
)
def test_sanitize_filename(raw, expected):
    assert sanitize_filename(raw) == expected


@pytest.mark.parametrize("bad", ["..", "../x", "a/b", "a\\b", "", "x" * 200, "-leading"])
def test_unsafe_ids_rejected(bad):
    with pytest.raises(ValidationFailed):
        check_safe_id(bad)


def test_safe_join_blocks_traversal(tmp_path: Path):
    assert safe_join(tmp_path, "a", "b") == (tmp_path / "a" / "b").resolve()
    with pytest.raises(ValidationFailed):
        safe_join(tmp_path, "..", "outside")
