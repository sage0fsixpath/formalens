"""FormaLens must stay permissively licensed: no AGPL PyMuPDF imports anywhere in shipped code."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FORBIDDEN = re.compile(r"^\s*(import|from)\s+(fitz|pymupdf)\b", re.M)


def test_no_pymupdf_imports():
    offenders = [
        str(p.relative_to(ROOT))
        for d in ("backend/formalens", "training", "datasets")
        if (ROOT / d).exists()
        for p in (ROOT / d).rglob("*.py")
        if FORBIDDEN.search(p.read_text("utf-8", errors="ignore"))
    ]
    assert offenders == []
