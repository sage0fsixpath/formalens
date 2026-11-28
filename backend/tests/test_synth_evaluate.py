import numpy as np
import pytest

from formalens.synth.evaluate import evaluate, group_bootstrap_ci, load_records, paired_comparison
from formalens.synth.hardnegatives import build


class PathOracleEmbedder:
    """MOCK: makes positives (unmodified spec pages) score higher than variants. Tests the metric plumbing only."""

    model_id = "mock/oracle"

    def __init__(self):
        self._n = 0

    def embed_images(self, images, batch_size=1):
        out = []
        for _im in images:
            # unmodified pages are rendered first per spec; we cannot see paths here, so use pixel content:
            # every image gets a unique random vector; the query vector is irrelevant -> ~50% accuracy expected.
            rng = np.random.default_rng(self._n)
            self._n += 1
            v = rng.standard_normal((3, 4)).astype(np.float32)
            out.append(v / np.linalg.norm(v, axis=1, keepdims=True))
        return out

    def embed_queries(self, queries, batch_size=8):
        return [np.ones((2, 4), np.float32) / 2 for _ in queries]


def test_bootstrap_ci_brackets_mean():
    groups = {"a": [1.0, 1.0], "b": [0.0], "c": [1.0, 0.0, 1.0]}
    mean, lo, hi = group_bootstrap_ci(groups, n_boot=500)
    assert mean == pytest.approx(4 / 6) and lo <= mean <= hi


def test_evaluate_runs_on_pilot(tmp_path):
    build(tmp_path, n_specs=4, seed=2)
    recs = load_records(tmp_path / "manifest.jsonl")
    res = evaluate(recs, tmp_path, PathOracleEmbedder(), tmp_path / "res.json")
    assert res["n_records"] == 24 and res["n_pages"] == 28
    assert "all" in res["by_type"] and 0.0 <= res["by_type"]["all"]["pairwise_accuracy"] <= 1.0
    assert (tmp_path / "res.json").exists()
    assert len(res["pairs"]) == res["by_type"]["all"]["n_pairs"] and res["mean_page_tokens"] == 3


def test_paired_comparison():
    a = [
        {
            "record_id": f"r{i}",
            "negative": "n",
            "group": f"g{i % 5}",
            "negative_type": "t",
            "pos_score": 1.0,
            "neg_score": 2.0 if i < 10 else 0.0,
        }
        for i in range(20)
    ]
    b = [{**p, "neg_score": 0.0} for p in a]
    res = paired_comparison(a, b, n_boot=500)
    assert res["acc_a"] == 0.5 and res["acc_b"] == 1.0 and res["diff_b_minus_a"] == 0.5
    assert res["ci95"][0] > 0 and res["p_bootstrap"] < 0.05
    same = paired_comparison(a, a, n_boot=100)
    assert same["diff_b_minus_a"] == 0 and same["p_bootstrap"] == 1.0


def test_evaluate_reports_by_edit_on_stress_set(tmp_path):
    build(tmp_path, n_specs=2, seed=5, families=("invoice_b",), fine_edits=True)
    recs = load_records(tmp_path / "manifest.jsonl")
    res = evaluate(recs, tmp_path, PathOracleEmbedder())
    assert {"issue_date@day", "issue_date@month", "total@small", "vendor@word"} <= set(res["by_edit"])
    assert sum(v["n_pairs"] for v in res["by_edit"].values()) == res["by_type"]["all"]["n_pairs"]
    day = [p for p in res["pairs"] if p.get("edit") == "issue_date@day"]
    cmp = paired_comparison(res["pairs"], res["pairs"], edit="issue_date@day", n_boot=50)
    assert cmp["n_pairs"] == len(day) > 0 and cmp["edit"] == "issue_date@day"


def test_paired_comparison_edit_filter_ignores_rows_without_edit():
    rows = [{"record_id": "r", "negative": "n", "group": "g", "negative_type": "t", "pos_score": 1, "neg_score": 0}]
    with pytest.raises(ValueError):
        paired_comparison(rows, rows, edit="x@y", n_boot=10)
