import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from formalens.schemas.training import ValidationStatus  # noqa: E402
from formalens.synth.evaluate import load_records  # noqa: E402
from formalens.synth.hardnegatives import build  # noqa: E402
from negatives import (  # noqa: E402
    DATE_EDITS,
    FOLDS,
    HELD_OUT,
    allowed_negatives,
    choose_negative,
    other_groups,
    resolve_edits,
    top_k_mined,
)


@pytest.fixture(scope="module")
def fine_records(tmp_path_factory):
    d = tmp_path_factory.mktemp("fine")
    build(d, n_specs=4, seed=21, fine_edits=True)
    return load_records(d / "manifest.jsonl")


@pytest.fixture(scope="module")
def pilot_records(tmp_path_factory):
    d = tmp_path_factory.mktemp("pilot")
    build(d, n_specs=4, seed=21)
    return load_records(d / "manifest.jsonl")


def _pool(records):
    return sorted({p.image_path for r in records for p in r.positives})


def test_folds_hold_out_exactly_one_date_edit():
    for fold, allowed in FOLDS.items():
        used = set(DATE_EDITS) & allowed
        assert len(used) == 2 and HELD_OUT[fold] not in allowed and set(DATE_EDITS) - used == {HELD_OUT[fold]}
        # Non-date attributes keep only their default edit, as in EXP-0003.
        assert not {e for e in allowed if "@" in e and not e.startswith("issue_date")}


def test_fold_filter_on_date_query(fine_records):
    r = next(r for r in fine_records if r.id.endswith("_issue_date"))
    assert {n.edit for n in allowed_negatives(r, None)} == set(DATE_EDITS)
    for fold, held in HELD_OUT.items():
        got = {n.edit for n in allowed_negatives(r, FOLDS[fold])}
        assert got == set(DATE_EDITS) - {held}
    rng = random.Random(0)
    picks = {choose_negative(r, "counterfactual", rng, _pool(fine_records), FOLDS["holdout_day"]) for _ in range(50)}
    assert picks and not any(p.endswith("issue_date@day.png") for p in picks)


def test_other_queries_only_default_edits_under_fold(fine_records):
    r = next(r for r in fine_records if r.id.endswith("_invoice_id"))
    assert {n.edit for n in allowed_negatives(r, FOLDS["holdout_year"])} == {"invoice_id"}
    assert "invoice_id@digit" in {n.edit for n in allowed_negatives(r, None)}


def test_unrestricted_matches_original_sampling(pilot_records):
    """Same random-number use as the inline code that trained EXP-0003/0004."""
    pool = _pool(pilot_records)
    for mode in ("counterfactual", "random"):
        a, b = random.Random(5), random.Random(5)
        for r in pilot_records:
            got = choose_negative(r, mode, a, pool)
            if mode == "counterfactual":
                ver = [n for n in r.negatives if n.validation_status == ValidationStatus.VERIFIED]
                want = b.choice(ver).image_path
            else:
                want = b.choice([p for p in pool if not p.startswith(f"images/{r.document_group_id}")])
            assert got == want


def test_mixed_and_none(fine_records):
    pool = _pool(fine_records)
    r = fine_records[0]
    rng = random.Random(1)
    picks = [choose_negative(r, "mixed", rng, pool, FOLDS["holdout_day"], 0.5) for _ in range(200)]
    random_picks = sum(p in pool for p in picks)
    assert 60 < random_picks < 140  # roughly half random originals, half counterfactual variants
    assert all(not p.startswith(f"images/{r.document_group_id}.") for p in picks)
    assert choose_negative(r, "none", rng, pool) is None
    assert all(choose_negative(r, "mixed", random.Random(i), pool, None, 1.0) in pool for i in range(20))


def test_allow_list_requires_fine_manifest(pilot_records):
    with pytest.raises(ValueError):
        allowed_negatives(pilot_records[0], FOLDS["holdout_day"])


def test_resolve_edits():
    assert resolve_edits("") is None and resolve_edits(None) is None
    assert resolve_edits("holdout_month") == FOLDS["holdout_month"]
    assert resolve_edits("issue_date, total") == {"issue_date", "total"}


def test_top_k_mined_excludes_own_group_and_ranks(pilot_records):
    pool = _pool(pilot_records)
    r = pilot_records[0]
    own = f"images/{r.document_group_id}"
    scores = [10.0 if p.startswith(own) else float(i) for i, p in enumerate(pool)]
    got = top_k_mined(r, scores, pool, 2)
    others = other_groups(r, pool)
    assert got == sorted(others, key=lambda p: -pool.index(p))[:2]
    assert not any(p.startswith(own) for p in got)
    # Ties resolved by pool order.
    assert top_k_mined(r, [0.0] * len(pool), pool, 1) == others[:1]


def test_mined_mode(pilot_records):
    pool = _pool(pilot_records)
    r = pilot_records[0]
    mined = {r.id: ["images/a.png", "images/b.png"]}
    picks = {choose_negative(r, "mined", random.Random(i), pool, mined=mined) for i in range(30)}
    assert picks == {"images/a.png", "images/b.png"}
    with pytest.raises(ValueError):
        choose_negative(r, "mined", random.Random(0), pool)
