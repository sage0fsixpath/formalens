"""Row and column neighbours of text spans (normalised boxes, origin top-left, y down)."""

from __future__ import annotations

from collections.abc import Sequence

from formalens.schemas.document import TextSpan


def _h_overlap(a: TextSpan, b: TextSpan) -> float:
    left, right = max(a.bbox[0], b.bbox[0]), min(a.bbox[2], b.bbox[2])
    w = min(a.bbox[2] - a.bbox[0], b.bbox[2] - b.bbox[0])
    return max(0.0, right - left) / w if w > 0 else 0.0


def _cy(s: TextSpan) -> float:
    return (s.bbox[1] + s.bbox[3]) / 2


def right_of(span: TextSpan, spans: Sequence[TextSpan], skew: float = 0.03) -> list[TextSpan]:
    """Spans on the same row and to the right of ``span``, nearest first.

    A span counts as on the row if its vertical centre is within half a line height of ``span``'s, plus
    ``skew`` × horizontal distance (scanned pages are rotated by a degree or two, so far-right columns drift).
    When several spans in one column qualify, only the one vertically closest to ``span`` is kept.
    """
    h = span.bbox[3] - span.bbox[1]
    cands = []
    for s in spans:
        if s is span or s.bbox[0] < span.bbox[2] - 1e-6:
            continue
        dx = s.bbox[0] - span.bbox[2]
        tol = 0.5 * max(h, s.bbox[3] - s.bbox[1]) + skew * dx
        if abs(_cy(s) - _cy(span)) <= tol:
            cands.append(s)
    dy = {id(s): abs(_cy(s) - _cy(span)) for s in cands}
    row = [s for s in cands if not any(o is not s and _h_overlap(s, o) > 0 and dy[id(o)] < dy[id(s)] for o in cands)]
    return sorted(row, key=lambda s: s.bbox[0])


def below(span: TextSpan, spans: Sequence[TextSpan], max_gap: float = 0.05) -> TextSpan | None:
    """The nearest span directly underneath ``span`` (horizontal overlap, gap ≤ ``max_gap`` of page height)."""
    cands = [
        s
        for s in spans
        if s is not span
        and s.bbox[1] >= span.bbox[3] - 1e-6
        and s.bbox[1] - span.bbox[3] <= max_gap
        and (_h_overlap(span, s) > 0 or abs(s.bbox[0] - span.bbox[0]) < 0.02)
    ]
    return min(cands, key=lambda s: s.bbox[1], default=None)


def union(boxes: Sequence[tuple[float, float, float, float]]) -> tuple[float, float, float, float]:
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))
