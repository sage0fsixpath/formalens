import pytest

from formalens.fusion.hybrid import check_weights, normalise, reciprocal_rank_fusion, weighted_fusion

BM25 = [("a", 12.0), ("b", 3.0), ("c", 1.0)]
VIS = [("c", 21.0), ("a", 20.0), ("d", 5.0)]


def test_normalise():
    assert normalise({"x": 2, "y": 4}) == {"x": 0.0, "y": 1.0}
    assert normalise({"x": 3, "y": 3}) == {"x": 1.0, "y": 1.0}
    z = normalise({"x": 1, "y": 3}, "zscore")
    assert z == pytest.approx({"x": -1.0, "y": 1.0})
    with pytest.raises(ValueError):
        normalise({"x": 1}, "softmax")


def test_rrf_hand_values():
    fused = dict(reciprocal_rank_fusion({"bm25": BM25, "vis": VIS}, k=60))
    assert fused["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert fused["d"] == pytest.approx(1 / 63)
    assert next(iter(fused)) == "a"


def test_weighted_fusion_and_weight_constraints():
    out = weighted_fusion({"bm25": BM25, "vis": VIS}, {"bm25": 0.5, "vis": 0.5})
    scores = dict(out)
    # a: 0.5*1 + 0.5*(15/16); c: 0.5*0 + 0.5*1
    assert scores["a"] == pytest.approx(0.5 + 0.5 * 15 / 16)
    assert scores["c"] == pytest.approx(0.5)
    assert out[0][0] == "a"
    only_vis = weighted_fusion({"bm25": BM25, "vis": VIS}, {"bm25": 0.0, "vis": 1.0})
    assert only_vis[0][0] == "c"
    for bad in ({"bm25": 0.7, "vis": 0.7}, {"bm25": -0.2, "vis": 1.2}):
        with pytest.raises(ValueError):
            check_weights(bad)
    with pytest.raises(ValueError):
        weighted_fusion({"bm25": BM25}, {"bm25": 0.5, "vis": 0.5})
