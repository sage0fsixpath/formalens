import pytest

from formalens.evidence_graph.builder import build_graph, expand, personalized_pagerank, to_json
from formalens.schemas.common import AnnotationSource
from formalens.schemas.document import Region


def R(rid, page, typ, bbox, text=""):
    return Region(
        region_id=rid,
        document_id="d",
        page_number=page,
        type=typ,
        bbox=bbox,
        text=text,
        source=AnnotationSource.HEURISTIC,
    )


REGIONS = [
    R("p1_chart", 1, "chart", (0.1, 0.10, 0.9, 0.40), ""),
    R("p1_cap", 1, "caption", (0.1, 0.42, 0.9, 0.45), "Figure 2: Revenue by division, FY2025"),
    R("p1_para", 1, "paragraph", (0.1, 0.60, 0.9, 0.70), "Unrelated introduction text."),
    R(
        "p3_mgmt",
        3,
        "paragraph",
        (0.1, 0.20, 0.9, 0.35),
        "As shown in Figure 2, Industrial revenue declined in FY2025 because of lower volumes.",
    ),
    R("p4_other", 4, "paragraph", (0.1, 0.20, 0.9, 0.30), "Outlook for FY2027 remains uncertain."),
]


def _edges(g, rel):
    return {(u, v): d for u, v, d in g.edges(data=True) if d["relation"] == rel}


def test_edges_and_provenance():
    g = build_graph("d", REGIONS)
    assert ("p1_cap", "p1_chart") in _edges(g, "caption_describes")
    ref = _edges(g, "references")[("p3_mgmt", "p1_cap")]
    assert ref["explicit"] is True and ref["provenance"] == "text_reference:figure 2"
    sp = _edges(g, "same_period")
    assert ("p3_mgmt", "p1_cap") in sp and sp[("p3_mgmt", "p1_cap")]["explicit"] is False
    assert ("p4_other", "p3_mgmt") not in sp  # different period
    adj = _edges(g, "adjacent")
    assert ("p1_chart", "p1_cap") in adj and adj[("p1_chart", "p1_cap")]["weight"] == pytest.approx(0.5)
    assert all(0 <= d["weight"] <= 1 for _, _, d in g.edges(data=True))
    assert ("page:d#1", "p1_chart") in _edges(g, "contains")


def test_cross_page_expansion_connects_chart_to_commentary():
    """Chart → (caption) → commentary on page 3 through an explicit reference."""
    g = build_graph("d", REGIONS)
    one = dict((n, s) for n, s, _ in expand(g, {"p3_mgmt": 1.0}, hops=1))
    assert "p1_cap" in one and "p1_chart" not in one
    two = {n: (s, rel) for n, s, rel in expand(g, {"p3_mgmt": 1.0}, hops=2)}
    assert "p1_chart" in two and two["p1_chart"][1] == "caption_describes"
    assert "p4_other" not in two
    # A reading-order neighbour can be pulled in, but it ranks below the real evidence, and a stricter
    # min_weight removes it.
    assert two["p1_para"][0] < two["p1_chart"][0] < two["p1_cap"][0]
    strict = {n for n, _, _ in expand(g, {"p3_mgmt": 1.0}, hops=2, min_weight=0.7)}
    assert strict == {"p1_cap", "p1_chart"}
    assert len(expand(g, {"p3_mgmt": 1.0}, hops=3, max_new=1)) == 1
    only_explicit = expand(g, {"p3_mgmt": 1.0}, hops=2, relations={"references"})
    assert [n for n, _, _ in only_explicit] == ["p1_cap"]


def test_ppr_and_json():
    g = build_graph("d", REGIONS)
    pr = personalized_pagerank(g, {"p3_mgmt": 1.0})
    assert pr["p1_cap"] > pr.get("p4_other", 0.0)
    data = to_json(g)
    assert {"nodes", "edges"} <= set(data) and any(e["relation"] == "references" for e in data["edges"])
    assert personalized_pagerank(g, {"missing": 1.0}) == {}
    assert sum(pr.values()) == pytest.approx(1.0)


def test_ppr_matches_networkx_when_scipy_available():
    pytest.importorskip("scipy")
    import networkx as nx

    from formalens.evidence_graph.builder import _pagerank

    h = nx.DiGraph()
    h.add_weighted_edges_from([("a", "b", 1.0), ("b", "c", 0.5), ("c", "a", 0.2), ("b", "a", 0.3), ("d", "c", 1.0)])
    h.add_node("e")  # dangling
    pers = {"a": 1.0, "e": 0.5}
    ref = nx.pagerank(h, alpha=0.85, personalization=pers, weight="weight", tol=1e-12)
    got = _pagerank(h, 0.85, pers)
    for n in h:
        assert got[n] == pytest.approx(ref[n], abs=1e-6)
