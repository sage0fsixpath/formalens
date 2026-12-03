"""Income-statement generator (second synthetic document type)."""

import json
import random

import pytest

from formalens.synth import statements as st
from formalens.synth.evaluate import load_records
from formalens.synth.hardnegatives import build


def _consistent(s: st.StatementSpec) -> bool:
    rows = dict((label, v) for label, v, _ in s.rows())
    return (
        rows["Gross profit"] == rows["Revenue"] + rows["Cost of sales"]
        and rows["Operating profit"] == rows["Gross profit"] + rows["Operating expenses"]
        and rows["Net income"] == rows["Operating profit"] + rows["Income tax"]
        and s.cost_of_sales > 0
        and s.income_tax > 0
        and s.net_income > 0
    )


@pytest.mark.parametrize("seed", range(40))
def test_counterfactuals_change_exactly_one_field_and_stay_consistent(seed):
    rng = random.Random(seed)
    spec = st.random_spec(rng, f"fs{seed}")
    assert _consistent(spec)
    for attr in st.ATTRIBUTES:
        cf = st.counterfactual(spec, attr, rng)
        changed = [k for k, v in spec.field_text().items() if cf.field_text()[k] != v]
        assert changed == [attr], (attr, changed)
        assert _consistent(cf) and cf.spec_id == f"{spec.spec_id}__{attr}"
    unit_cf = st.counterfactual(spec, "unit", rng)
    assert [r[1] for r in unit_cf.rows()] == [r[1] for r in spec.rows()]  # every number unchanged
    with pytest.raises(ValueError):
        st.counterfactual(spec, "unit", rng, kind="scale")


def test_relevance_labels():
    spec = st.random_spec(random.Random(1), "fs1")
    rng = random.Random(2)
    unit = st.counterfactual(spec, "unit", rng)
    assert st.relevance(spec, "revenue", unit) == st.IRRELEVANT  # same number, different unit
    assert st.relevance(spec, "company", unit) == st.CONFLICTING  # same company, answer (unit) differs
    assert st.relevance(spec, "net_income", st.counterfactual(spec, "revenue", rng)) == st.STILL_RELEVANT
    assert st.make_query(spec, "period") == f"What was the net income of {spec.company} in {spec.period}?"


def test_render_boxes_cover_fields():
    spec = st.random_spec(random.Random(4), "fs4")
    for tpl in st.TEMPLATES.values():
        r = st.render(spec, tpl)
        assert set(r.field_boxes) == set(st.ATTRIBUTES)
        assert all(0 <= a < c <= 1 and 0 <= b < d <= 1 for a, b, c, d in r.field_boxes.values())


def test_build_statement_dataset(tmp_path):
    stats = build(tmp_path, n_specs=6, seed=5, doc_type="statement")
    assert stats.images == 6 * 6 and stats.records == 6 * 5
    meta = json.loads((tmp_path / "stats.json").read_text("utf-8"))
    assert meta["doc_type"] == "statement"
    recs = load_records(tmp_path / "manifest.jsonl")
    assert all(r.domain.value == "financial" and r.document_group_id.startswith("fs") for r in recs)
    fams = {r.generation.template_family: r.split.value for r in recs}
    assert fams["statement_b"] == "test"
    for r in recs:
        assert r.negatives and all(n.validation_status.value == "verified" and n.edit for n in r.negatives)
        assert all(n.image_path.startswith(f"images/{r.document_group_id}__") for n in r.negatives)
