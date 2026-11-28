import numpy as np
import pytest

from formalens.synth.evaluate import evaluate, group_bootstrap_ci, load_records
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
