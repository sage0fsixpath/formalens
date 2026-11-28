"""Static audit of PDF active content. FormaLens never executes document code; this only *reports* it.

Rendering already runs with forms disabled (``may_draw_forms=False``) and PDFium executes no JavaScript without a
form environment, which FormaLens never creates. This audit records which active features a file declares, so a
policy can reject them (``FORMALENS_REJECT_ACTIVE_PDF=true``) and the UI can warn.

Method: scan raw bytes for PDF name tokens, also inside FlateDecode streams (decompressed with a size cap, so
object streams cannot hide names and a compression bomb cannot exhaust memory).
Limitation: names inside encrypted files or other filters (LZW, etc.) are not inspected; ``inspected_streams`` and
``skipped_streams`` record coverage.
"""

from __future__ import annotations

import re
import zlib
from dataclasses import dataclass, field

ACTIVE_NAMES = {
    b"/JavaScript": "javascript",
    b"/JS": "javascript",
    b"/Launch": "launch_action",
    b"/EmbeddedFile": "embedded_file",
    b"/OpenAction": "open_action",
    b"/AA": "additional_actions",
    b"/RichMedia": "rich_media",
    b"/XFA": "xfa_form",
    b"/SubmitForm": "submit_form",
    b"/ImportData": "import_data",
    b"/URI": "uri_action",
}
_NAME_RE = re.compile(
    rb"/(JavaScript|JS|Launch|EmbeddedFile|OpenAction|AA|RichMedia|XFA|SubmitForm|ImportData|URI)(?![A-Za-z0-9])"
)
_STREAM_RE = re.compile(rb"<<(?:(?!>>).){0,2000}?/FlateDecode(?:(?!>>).){0,2000}?>>\s*stream\r?\n", re.S)
MAX_INFLATE = 20 * 1024 * 1024  # total decompressed bytes inspected per file


@dataclass
class PdfAudit:
    findings: dict[str, int] = field(default_factory=dict)
    encrypted: bool = False
    inspected_streams: int = 0
    skipped_streams: int = 0

    @property
    def has_active_content(self) -> bool:
        risky = {"javascript", "launch_action", "embedded_file", "rich_media", "xfa_form", "submit_form", "import_data"}
        return bool(risky & set(self.findings))


def _scan(buf: bytes, out: dict[str, int]) -> None:
    for m in _NAME_RE.finditer(buf):
        key = ACTIVE_NAMES[b"/" + m.group(1)]
        out[key] = out.get(key, 0) + 1


def audit_pdf(data: bytes) -> PdfAudit:
    res = PdfAudit(encrypted=b"/Encrypt" in data)
    _scan(data, res.findings)
    budget = MAX_INFLATE
    for m in _STREAM_RE.finditer(data):
        start = m.end()
        end = data.find(b"endstream", start)
        if end < 0:
            continue
        if budget <= 0:
            res.skipped_streams += 1
            continue
        d = zlib.decompressobj()
        try:
            chunk = d.decompress(data[start:end], budget)
        except zlib.error:
            res.skipped_streams += 1
            continue
        budget -= len(chunk)
        res.inspected_streams += 1
        _scan(chunk, res.findings)
    return res
