r"""Layout-aware evidence graph (baseline; prior work such as LMEG-Doc / MAGE-RAG covers this idea).

Nodes: ``doc:<id>``, ``page:<id>#<n>``, and region ids. Edges carry
``relation``, ``provenance``, ``explicit`` (True only when read directly from structure or an exact textual
reference) and ``weight`` — a *documented heuristic score in [0, 1]*, not a probability:

- contains (explicit, 1.0): document → page → region.
- next_in_reading (inferred, 0.6): consecutive regions in (y, x) order on a page.
- adjacent (inferred, 1 − g/0.04): vertical gap g < 0.04 and horizontal overlap > 0.
- caption_describes (inferred, 1 − d/0.08): caption matching ``^(Table|Figure|Fig.|Chart|Diagram) N`` and
  the nearest table/figure/chart on its page within vertical distance d < 0.08.
- references (explicit, 1.0): text mentions "Table N" / "Figure N" and a caption with that label exists (any page).
- same_period (inferred, Jaccard of period sets): regions share a reporting-period token
  (FY2025, Q4 2025, 2025-Q4, H1 2024).

Inferred edges are hypotheses for retrieval expansion, never verified facts.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

import networkx as nx

from formalens.schemas.common import RegionType
from formalens.schemas.document import Region

_CAPTION = re.compile(r"^\s*(table|figure|fig\.|chart|diagram)\s+(\d+[a-z]?)\b", re.I)
_REF = re.compile(r"\b(table|figure|fig\.|chart|diagram)\s+(\d+[a-z]?)\b", re.I)
_PERIOD = re.compile(r"\b(fy\s?\d{4}|q[1-4]\s?\d{4}|\d{4}\s?-?q[1-4]|h[12]\s?\d{4})\b", re.I)
_VISUAL = {RegionType.TABLE, RegionType.FIGURE, RegionType.CHART, RegionType.DIAGRAM}


def _label(kind: str, num: str) -> str:
    kind = kind.lower().rstrip(".")
    return f"{'figure' if kind == 'fig' else kind} {num.lower()}"


def _periods(text: str) -> set[str]:
    return {re.sub(r"[\s-]", "", m.group(1).lower()) for m in _PERIOD.finditer(text or "")}


def page_node(document_id: str, page: int) -> str:
    return f"page:{document_id}#{page}"


def build_graph(document_id: str, regions: Iterable[Region]) -> nx.MultiDiGraph:
    g = nx.MultiDiGraph()
    doc = f"doc:{document_id}"
    g.add_node(doc, kind="document")
    regs = sorted(regions, key=lambda r: (r.page_number, r.bbox[1], r.bbox[0]))

    def edge(u: str, v: str, relation: str, explicit: bool, weight: float, provenance: str) -> None:
        g.add_edge(
            u, v, key=relation, relation=relation, explicit=explicit, weight=round(weight, 4), provenance=provenance
        )

    by_page: dict[int, list[Region]] = {}
    for r in regs:
        by_page.setdefault(r.page_number, []).append(r)
        g.add_node(
            r.region_id,
            kind="region",
            type=r.type.value,
            page=r.page_number,
            bbox=list(r.bbox),
            text=(r.text or "")[:500],
            source=r.source.value,
        )
    for p, rs in by_page.items():
        pn = page_node(document_id, p)
        g.add_node(pn, kind="page", page=p)
        edge(doc, pn, "contains", True, 1.0, "structure")
        for a, b in zip(rs, rs[1:], strict=False):
            edge(a.region_id, b.region_id, "next_in_reading", False, 0.6, "heuristic:reading_order")
        for r in rs:
            edge(pn, r.region_id, "contains", True, 1.0, "structure")
        for i, a in enumerate(rs):
            for b in rs[i + 1 :]:
                gap = b.bbox[1] - a.bbox[3]
                overlap = min(a.bbox[2], b.bbox[2]) - max(a.bbox[0], b.bbox[0])
                if 0 <= gap < 0.04 and overlap > 0:
                    edge(a.region_id, b.region_id, "adjacent", False, 1 - gap / 0.04, "heuristic:spatial")
                    edge(b.region_id, a.region_id, "adjacent", False, 1 - gap / 0.04, "heuristic:spatial")

    captions: dict[str, Region] = {}
    for r in regs:
        m = _CAPTION.match(r.text or "")
        if not m:
            continue
        captions[_label(*m.groups())] = r
        targets = [t for t in by_page[r.page_number] if t.type in _VISUAL]
        if targets:

            def vdist(t: Region, c: Region = r) -> float:
                return min(abs(c.bbox[1] - t.bbox[3]), abs(t.bbox[1] - c.bbox[3]))

            best = min(targets, key=vdist)
            d = vdist(best)
            if d < 0.08:
                edge(
                    r.region_id, best.region_id, "caption_describes", False, 1 - d / 0.08, "heuristic:caption_proximity"
                )

    for r in regs:
        if _CAPTION.match(r.text or ""):
            continue
        for m in _REF.finditer(r.text or ""):
            cap = captions.get(_label(*m.groups()))
            if cap is not None and cap.region_id != r.region_id:
                edge(r.region_id, cap.region_id, "references", True, 1.0, f"text_reference:{_label(*m.groups())}")

    periods = {r.region_id: _periods(r.text or "") for r in regs}
    ids = [i for i, p in periods.items() if p]
    for i, ra in enumerate(ids):
        for rb in ids[i + 1 :]:
            inter = periods[ra] & periods[rb]
            if inter:
                j = len(inter) / len(periods[ra] | periods[rb])
                prov = f"heuristic:period_tokens:{','.join(sorted(inter))}"
                edge(ra, rb, "same_period", False, j, prov)
                edge(rb, ra, "same_period", False, j, prov)
    return g


def expand(
    g: nx.MultiDiGraph,
    seeds: dict[str, float],
    hops: int = 1,
    min_weight: float = 0.3,
    max_new: int = 5,
    relations: set[str] | None = None,
) -> list[tuple[str, float, str]]:
    """Bounded expansion from seed regions. Score of a new node = max over paths of seed_score · Π edge weights.

    Returns ``[(node, score, via_relation)]`` for new region nodes only, best first, at most ``max_new``.
    Weak edges (< ``min_weight``) and structural ``contains`` edges are not followed.
    """
    best: dict[str, tuple[float, str]] = {}
    frontier = dict(seeds)
    for _ in range(hops):
        nxt: dict[str, float] = {}
        for u, su in frontier.items():
            if u not in g:
                continue
            for _, v, data in g.out_edges(u, data=True):
                rel = data["relation"]
                if rel == "contains" or data["weight"] < min_weight or (relations and rel not in relations):
                    continue
                if g.nodes[v].get("kind") != "region" or v in seeds:
                    continue
                s = su * data["weight"]
                if s > best.get(v, (0.0, ""))[0]:
                    best[v] = (s, rel)
                    nxt[v] = max(nxt.get(v, 0.0), s)
        frontier = nxt
    ranked = sorted(best.items(), key=lambda kv: (-kv[1][0], kv[0]))[:max_new]
    return [(n, round(s, 4), rel) for n, (s, rel) in ranked]


def personalized_pagerank(g: nx.MultiDiGraph, seeds: dict[str, float], alpha: float = 0.85) -> dict[str, float]:
    """PPR over region nodes with edge weights; ``contains`` edges excluded so pages/documents do not dominate."""
    h = nx.DiGraph()
    for u, v, d in g.edges(data=True):
        if d["relation"] == "contains":
            continue
        w = h[u][v]["weight"] + d["weight"] if h.has_edge(u, v) else d["weight"]
        h.add_edge(u, v, weight=w)
    h.add_nodes_from(n for n in seeds if n in g)
    pers = {n: s for n, s in seeds.items() if n in h}
    if not pers:
        return {}
    return _pagerank(h, alpha, pers)


def _pagerank(h: nx.DiGraph, alpha: float, pers: dict[str, float], tol: float = 1e-10, max_iter: int = 200) -> dict:
    """Weighted personalized PageRank by power iteration (same definition as ``nx.pagerank``; no SciPy needed).

    x ← α·(Wᵀx + dangling mass · p) + (1 − α)·p, with W row-normalised edge weights and p the normalised seeds.
    """
    nodes = list(h)
    total = sum(pers.values())
    p = {n: pers.get(n, 0.0) / total for n in nodes}
    out_w = {u: sum(d["weight"] for _, _, d in h.out_edges(u, data=True)) for u in nodes}
    x = dict(p)
    for _ in range(max_iter):
        dangling = alpha * sum(x[u] for u in nodes if out_w[u] == 0)
        nxt = {n: dangling * p[n] + (1 - alpha) * p[n] for n in nodes}
        for u, v, d in h.edges(data=True):
            nxt[v] += alpha * x[u] * d["weight"] / out_w[u]
        if sum(abs(nxt[n] - x[n]) for n in nodes) < len(nodes) * tol:
            return nxt
        x = nxt
    return x


def to_json(g: nx.MultiDiGraph) -> dict:
    return nx.node_link_data(g, edges="edges")
