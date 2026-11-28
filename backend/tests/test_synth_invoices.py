import json
import random

import pytest
from PIL import Image

from formalens.schemas.training import RetrievalRecord, Split, ValidationStatus
from formalens.synth.hardnegatives import assign_split, build
from formalens.synth.invoices import (
    ATTRIBUTES,
    CONFLICTING,
    EDIT_KINDS,
    IRRELEVANT,
    STILL_RELEVANT,
    TEMPLATES,
    counterfactual,
    random_spec,
    relevance,
    render,
)


@pytest.mark.parametrize("attr", ATTRIBUTES)
def test_counterfactual_changes_exactly_one_rendered_field(attr):
    rng = random.Random(3)
    s = random_spec(rng, "x")
    v = counterfactual(s, attr, rng)
    a, b = s.field_text(), v.field_text()
    changed = {k for k in a if a[k] != b[k]}
    # Changing the total (via a quantity) only changes the total field.
    assert changed == {attr}
    assert s.customer == v.customer


def test_relevance_three_way_labels():
    rng = random.Random(5)
    s = random_spec(rng, "x")
    # Query "total due on invoice X": changing vendor keeps the answer; changing the total conflicts.
    assert relevance(s, "invoice_id", counterfactual(s, "vendor", rng)) == STILL_RELEVANT
    assert relevance(s, "invoice_id", counterfactual(s, "total", rng)) == CONFLICTING
    assert relevance(s, "invoice_id", counterfactual(s, "invoice_id", rng)) == IRRELEVANT
    # Query "invoice with total T C": changing currency makes it irrelevant.
    assert relevance(s, "total", counterfactual(s, "currency", rng)) == IRRELEVANT


def test_render_boxes_cover_ink():
    import numpy as np

    s = random_spec(random.Random(1), "x")
    r = render(s, TEMPLATES["inv_classic"])
    a = np.asarray(r.image.convert("L")) < 128
    for key in ("invoice_id", "total", "currency", "vendor"):
        x0, y0, x1, y1 = r.field_boxes[key]
        H, W = a.shape
        assert a[int(y0 * H) : int(y1 * H) + 1, int(x0 * W) : int(x1 * W) + 1].sum() > 20, key


def test_render_is_deterministic():
    s = random_spec(random.Random(9), "x")
    a = render(s, TEMPLATES["inv_modern"]).image.tobytes()
    b = render(s, TEMPLATES["inv_modern"]).image.tobytes()
    assert a == b


def test_split_assignment_holds_out_template_family():
    assert assign_split("anything", "invoice_b", 1) == Split.TEST
    assert assign_split("inv00001", "invoice_a", 1) != Split.TEST


def test_build_pilot(tmp_path):
    stats = build(tmp_path, n_specs=4, seed=7)
    assert stats.images == 4 * 7 and stats.records == 4 * 6
    recs = [
        RetrievalRecord.model_validate_json(line)
        for line in (tmp_path / "manifest.jsonl").read_text("utf-8").splitlines()
    ]
    by_group: dict[str, set] = {}
    for r in recs:
        by_group.setdefault(r.document_group_id, set()).add(r.split)
        assert all(n.validation_status == ValidationStatus.VERIFIED for n in r.negatives)
        assert r.negatives, r.query
        for p in [*r.positives, *r.negatives, *r.also_relevant, *r.conflicting]:
            assert (tmp_path / p.image_path).exists()
        # no page appears in two label sets
        ids = [p.document_id for p in [*r.positives, *r.negatives, *r.also_relevant, *r.conflicting]]
        assert len(ids) == len(set(ids)) == 7
    assert all(len(s) == 1 for s in by_group.values())  # every group in exactly one split
    assert {r.split for r in recs if r.generation.template_family == "invoice_b"} == {Split.TEST}
    meta = json.loads((tmp_path / "stats.json").read_text("utf-8"))
    assert meta["records"] == 24
    with Image.open(tmp_path / recs[0].positives[0].image_path) as im:
        assert im.size == (1240, 1754)


FINE_EDITS = [(a, k) for a, ks in EDIT_KINDS.items() for k in ks]


@pytest.mark.parametrize(("attr", "kind"), FINE_EDITS)
def test_fine_edits_change_one_field_slightly(attr, kind):
    for seed in range(30):
        rng = random.Random(seed)
        s = random_spec(rng, "x")
        v = counterfactual(s, attr, rng, kind)
        a, b = s.field_text(), v.field_text()
        assert {k for k in a if a[k] != b[k]} == {attr}
        assert v.spec_id == f"x__{attr}@{kind}"
        if attr == "issue_date":
            (ya, ma, da), (yb, mb, db) = (x.split("-") for x in (a[attr], b[attr]))
            assert ya == yb and ((ma != mb) == (kind == "month")) and ((da != db) == (kind == "day"))
            assert abs(int(ma) - int(mb)) + abs(int(da) - int(db)) == 1
        elif attr == "invoice_id":
            assert a[attr][:-1] == b[attr][:-1]
        elif attr == "total":
            assert 0 < abs(s.total - v.total) < 1
        elif attr == "vendor":
            wa, wb = a[attr].split(), b[attr].split()
            assert wa[0] == wb[0] and wa[2] == wb[2] and wa[1] != wb[1]


def test_unknown_fine_edit_rejected():
    s = random_spec(random.Random(0), "x")
    with pytest.raises(ValueError):
        counterfactual(s, "currency", random.Random(0), "digit")


def test_scan_degrade_is_deterministic_and_keeps_boxes_on_ink():
    import numpy as np

    from formalens.synth.degrade import scan_degrade

    s = random_spec(random.Random(4), "x")
    r = render(s, TEMPLATES["inv_modern"])
    a_img, a_boxes = scan_degrade(r.image, r.field_boxes, random.Random("k"))
    b_img, _ = scan_degrade(r.image, r.field_boxes, random.Random("k"))
    assert a_img.tobytes() == b_img.tobytes() and a_img.size == r.image.size
    assert a_img.tobytes() != r.image.tobytes()
    g = np.asarray(a_img.convert("L"))
    H, W = g.shape
    background = np.median(g)
    for key in ("invoice_id", "issue_date", "total", "vendor"):
        x0, y0, x1, y1 = a_boxes[key]
        patch = g[int(y0 * H) : int(y1 * H) + 1, int(x0 * W) : int(x1 * W) + 1]
        assert (patch < background - 60).sum() > 20, key


def test_build_stress_set(tmp_path):
    stats = build(tmp_path, n_specs=2, seed=11, families=("invoice_b",), fine_edits=True, degrade=True)
    n_pages = 1 + len(ATTRIBUTES) + len(FINE_EDITS)
    assert stats.images == 2 * n_pages and stats.records == 2 * len(ATTRIBUTES)
    text = (tmp_path / "manifest.jsonl").read_text("utf-8")
    recs = [RetrievalRecord.model_validate_json(line) for line in text.splitlines()]
    assert {r.split for r in recs} == {Split.TEST}
    assert {r.generation.template_family for r in recs} == {"invoice_b"}
    date_q = next(r for r in recs if r.id.endswith("_issue_date"))
    edits = {n.edit for n in date_q.negatives}
    assert {"issue_date", "issue_date@month", "issue_date@day"} <= edits
    assert all(n.validation_status == ValidationStatus.VERIFIED for r in recs for n in r.negatives)
    meta = json.loads((tmp_path / "stats.json").read_text("utf-8"))
    assert meta["scan_degraded"] is True and meta["families"] == ["invoice_b"]


def test_pilot_manifest_has_no_edit_key(tmp_path):
    build(tmp_path, n_specs=2, seed=3)
    assert '"edit"' not in (tmp_path / "manifest.jsonl").read_text("utf-8")
