"""Deterministic layout baseline: group line spans into heading / paragraph / table-candidate regions.

This is a transparent fallback that works on CPU with no model. It is labelled ``AnnotationSource.HEURISTIC``
and carries no confidence score. A learned layout detector (DocLayNet-trained) is a later, separate stage
and must be benchmarked against this baseline.

Rules (all thresholds relative to the page's median line height ``h``):
- rows: spans whose vertical centres differ by < 0.5·h belong to one row;
- a run of ≥ 2 consecutive rows that each have ≥ 3 horizontally separated spans → ``table`` candidate;
- other rows merge into a block while the vertical gap is < 1.0·h and left edges align within 2·h (in x units);
- a single-row block whose line height is ≥ 1.3·h → ``heading``; otherwise ``paragraph``.
"""

from __future__ import annotations

from statistics import median

from formalens.schemas.common import AnnotationSource, RegionType
from formalens.schemas.document import Region, TextSpan

Box = tuple[float, float, float, float]


def _union(boxes: list[Box]) -> Box:
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def _rows(spans: list[TextSpan], h: float) -> list[list[TextSpan]]:
    rows: list[list[TextSpan]] = []
    for s in sorted(spans, key=lambda s: ((s.bbox[1] + s.bbox[3]) / 2, s.bbox[0])):
        cy = (s.bbox[1] + s.bbox[3]) / 2
        if rows:
            last = rows[-1]
            lcy = median((t.bbox[1] + t.bbox[3]) / 2 for t in last)
            if abs(cy - lcy) < 0.5 * h:
                last.append(s)
                continue
        rows.append([s])
    for r in rows:
        r.sort(key=lambda s: s.bbox[0])
    return rows


def _is_table_row(row: list[TextSpan], h: float) -> bool:
    if len(row) < 3:
        return False
    gaps = [b.bbox[0] - a.bbox[2] for a, b in zip(row, row[1:], strict=False)]
    return all(g > 0.5 * h for g in gaps)


def detect_regions(spans: list[TextSpan], document_id: str, page_number: int) -> list[Region]:
    usable = [s for s in spans if not s.low_confidence]
    if not usable:
        return []
    h = median(s.bbox[3] - s.bbox[1] for s in usable) or 1e-3
    rows = _rows(usable, h)

    # 1) group rows into (kind, rows) blocks
    blocks: list[tuple[str, list[list[TextSpan]]]] = []
    i = 0
    while i < len(rows):
        j = i
        while j < len(rows) and _is_table_row(rows[j], h):
            j += 1
        if j - i >= 2:
            blocks.append(("table", rows[i:j]))
            i = j
            continue
        row = rows[i]
        rbox = _union([s.bbox for s in row])
        if blocks and blocks[-1][0] == "text":
            prev = _union([s.bbox for r in blocks[-1][1] for s in r])
            gap = rbox[1] - prev[3]
            if gap < 1.0 * h and abs(rbox[0] - prev[0]) < 2 * h:
                blocks[-1][1].append(row)
                i += 1
                continue
        blocks.append(("text", [row]))
        i += 1

    # 2) classify and emit
    regions: list[Region] = []
    for k, (kind, brows) in enumerate(blocks):
        spans_b = [s for r in brows for s in r]
        box = _union([s.bbox for s in spans_b])
        if kind == "table":
            rtype = RegionType.TABLE
            text = "\n".join(" | ".join(s.text for s in r) for r in brows)
        else:
            line_h = max(s.bbox[3] - s.bbox[1] for s in spans_b)
            rtype = RegionType.HEADING if len(brows) == 1 and line_h >= 1.3 * h else RegionType.PARAGRAPH
            text = "\n".join(" ".join(s.text for s in r) for r in brows)
        regions.append(
            Region(
                region_id=f"{document_id}_p{page_number}_r{k}",
                document_id=document_id,
                page_number=page_number,
                type=rtype,
                bbox=box,
                text=text,
                source=AnnotationSource.HEURISTIC,
            )
        )
    return regions
