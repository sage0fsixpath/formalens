"""Schema-driven field extraction by label proximity.

For each requested field, find text spans that contain one of its labels ("Invoice number", "Invoice no", …).
The value is looked for, in order: after the label in the same span ("Total: 1,234.00"), in the next span to the
right on the same row, then in the span directly below. The first candidate that matches the field's type wins.

Values are verbatim substrings of stored text, never generated. Confidence is a heuristic (position prior × OCR
score), not calibrated. Fields that are not found are returned with ``value=None`` rather than guessed.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from formalens.answering.layout import below, right_of
from formalens.schemas.document import TextSpan

METHOD = "rule:label-proximity"


class FieldType(StrEnum):
    TEXT = "text"
    DATE = "date"
    MONEY = "money"
    NUMBER = "number"
    ID = "id"


_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"
_PATTERNS = {
    FieldType.DATE: re.compile(
        rf"\b(?:\d{{4}}-\d{{1,2}}-\d{{1,2}}|\d{{1,2}}[/.\-]\d{{1,2}}[/.\-]\d{{2,4}}|\d{{1,2}}\s+{_MONTH}\s+\d{{4}}"
        rf"|{_MONTH}\s+\d{{1,2}},?\s+\d{{4}})\b",
        re.I,
    ),
    FieldType.MONEY: re.compile(
        # stands alone: never a piece cut out of a longer code ("ASDF23486DD" has no amount in it)
        r"(?<![\w.,/-])(?:(?:[A-Z]{3}|[$€£¥])\s?)?\(?-?(?:\d{1,3}(?:[,.\s]\d{3})+|\d+)(?:[.,]\d{1,2})?\)?"
        r"(?:\s?(?:[A-Z]{3}|[$€£¥]))?(?![\w])"
    ),
    FieldType.NUMBER: re.compile(r"-?\d[\d,]*(?:\.\d+)?"),
    FieldType.ID: re.compile(r"\b(?=[A-Z0-9\-/_.]*\d)[A-Z0-9][A-Z0-9\-/_.]{2,}\b", re.I),
}
_PRIOR = {"same_span": 0.9, "right": 0.85, "below": 0.65}
_STRIP = " \t:#-–—=|"


@dataclass(frozen=True)
class FieldSpec:
    name: str
    type: FieldType = FieldType.TEXT
    labels: tuple[str, ...] = ()

    def all_labels(self) -> tuple[str, ...]:
        return self.labels or (self.name.replace("_", " "),)


@dataclass(frozen=True)
class FieldValue:
    name: str
    value: str | None
    page_number: int | None = None
    bbox: tuple[float, float, float, float] | None = None
    label_text: str | None = None
    label_bbox: tuple[float, float, float, float] | None = None
    position: str | None = None  # same_span | right | below
    source: str | None = None
    confidence: float = 0.0
    method: str = METHOD


def _label_pattern(label: str) -> re.Pattern[str]:
    words = [re.escape(w) for w in unicodedata.normalize("NFKC", label).split()]
    return re.compile(r"(?<!\w)" + r"[\s.]*".join(words) + r"\.?(?!\w)", re.I)


def _match(text: str, ftype: FieldType) -> str | None:
    t = text.strip(_STRIP)
    if not t:
        return None
    if ftype == FieldType.TEXT:
        return t
    for m in _PATTERNS[ftype].finditer(t):
        value = m.group(0).strip()
        if not any(ch.isdigit() for ch in value):
            continue
        # a percentage is a rate, not an amount ("VAT 20%" → look further for the amount)
        if ftype in (FieldType.MONEY, FieldType.NUMBER) and t[m.end() :].lstrip().startswith("%"):
            continue
        return value
    return None


def _dominant(value: str, text: str) -> bool:
    """The value makes up at least half of the neighbouring span (ignoring spaces)."""
    return len(value.replace(" ", "")) >= 0.5 * len(text.replace(" ", ""))


def _conf(prior: float, *spans: TextSpan) -> float:
    ocr = [s.confidence for s in spans if s.confidence is not None]
    c = prior * (min(ocr) if ocr else 1.0)
    if any(s.low_confidence for s in spans):
        c *= 0.5
    return round(c, 4)


def extract_field(spec: FieldSpec, pages: Sequence[tuple[int, Sequence[TextSpan]]]) -> FieldValue:
    """``pages`` is ``[(page_number, spans), …]`` in reading order; returns the best-supported value."""
    pats = [_label_pattern(lab) for lab in spec.all_labels()]
    best: FieldValue | None = None
    for page_number, spans in pages:
        for span in spans:
            text = unicodedata.normalize("NFKC", span.text)
            m = next((m for p in pats if (m := p.search(text))), None)
            if m is None:
                continue
            rest = text[m.end() :].strip(_STRIP)
            cands: list[tuple[str, TextSpan]] = [("same_span", span)] if rest else []
            cands += [("right", s) for s in right_of(span, spans)[:1]]
            if (b := below(span, spans)) is not None:
                cands.append(("below", b))
            for pos, cand in cands:
                value = _match(rest if pos == "same_span" else cand.text, spec.type)
                if value is None:
                    continue
                if pos != "same_span" and spec.type != FieldType.TEXT and not _dominant(value, cand.text):
                    continue  # a number buried in a neighbouring address or sentence is not this field's value
                fv = FieldValue(
                    spec.name,
                    value,
                    page_number,
                    cand.bbox,
                    span.text,
                    span.bbox,
                    pos,
                    cand.source.value,
                    _conf(_PRIOR[pos], span, cand),
                )
                if best is None or fv.confidence > best.confidence:
                    best = fv
                break
    return best or FieldValue(spec.name, None)


def extract(specs: Sequence[FieldSpec], pages: Sequence[tuple[int, Sequence[TextSpan]]]) -> list[FieldValue]:
    return [extract_field(s, pages) for s in specs]
