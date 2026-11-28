"""Untrusted-file validation: signatures (not extensions), size limits, safe identifiers and paths."""

from __future__ import annotations

import re
from pathlib import Path

from formalens.core.errors import FileTooLarge, UnsupportedFileType, ValidationFailed
from formalens.schemas.document import FileKind

_SIGNATURES: list[tuple[bytes, FileKind]] = [
    (b"\x89PNG\r\n\x1a\n", FileKind.PNG),
    (b"\xff\xd8\xff", FileKind.JPEG),
    (b"II*\x00", FileKind.TIFF),
    (b"MM\x00*", FileKind.TIFF),
]

_EXTENSIONS: dict[FileKind, set[str]] = {
    FileKind.PDF: {".pdf"},
    FileKind.PNG: {".png"},
    FileKind.JPEG: {".jpg", ".jpeg"},
    FileKind.TIFF: {".tif", ".tiff"},
}

_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")


def detect_file_kind(data: bytes) -> FileKind:
    """Detect file type from magic bytes. PDF headers may appear within the first 1024 bytes (spec allowance)."""
    for sig, kind in _SIGNATURES:
        if data.startswith(sig):
            return kind
    if b"%PDF-" in data[:1024]:
        return FileKind.PDF
    raise UnsupportedFileType("file signature is not PDF, PNG, JPEG or TIFF")


def validate_upload(data: bytes, filename: str, max_bytes: int) -> FileKind:
    if len(data) == 0:
        raise ValidationFailed("empty file")
    if len(data) > max_bytes:
        raise FileTooLarge(f"file is {len(data)} bytes; limit is {max_bytes}", size=len(data), limit=max_bytes)
    kind = detect_file_kind(data)
    ext = Path(sanitize_filename(filename)).suffix.lower()
    if ext and ext not in _EXTENSIONS[kind]:
        raise UnsupportedFileType(f"extension {ext!r} does not match detected type {kind.value}")
    return kind


def sanitize_filename(filename: str) -> str:
    """Return a display-safe basename (path components, control characters and odd characters removed)."""
    name = filename.replace("\\", "/").rsplit("/", 1)[-1]
    name = "".join(ch for ch in name if ch.isprintable())
    name = re.sub(r"[^\w.\- ()]", "_", name).strip(" .")
    return name[:200] or "document"


def check_safe_id(value: str) -> str:
    if not _SAFE_ID.fullmatch(value):
        raise ValidationFailed(f"invalid identifier {value!r}")
    return value


def safe_join(root: Path, *parts: str) -> Path:
    """Join ``parts`` under ``root`` and refuse any result that escapes it (path traversal guard)."""
    root_r = root.resolve()
    target = root_r.joinpath(*parts).resolve()
    if target != root_r and root_r not in target.parents:
        raise ValidationFailed("path escapes storage root")
    return target
