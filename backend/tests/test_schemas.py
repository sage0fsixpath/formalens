import pytest
from pydantic import ValidationError

from formalens.schemas.common import iou
from formalens.schemas.document import Region
from formalens.schemas.training import RetrievalRecord

BASE = {
    "id": "formalens_000001",
    "source_dataset": "formalens_hardnegatives",
    "source_document_id": "report_2025",
    "document_group_id": "acme_reports",
    "split": "train",
    "domain": "financial",
    "query": "What was the revenue in Q4 2025?",
    "positives": [
        {
            "document_id": "report_2025",
            "page_number": 8,
            "image_path": "pages/report_2025_008.png",
            "regions": [{"region_id": "chart_01", "type": "chart", "bbox": [0.10, 0.20, 0.85, 0.70]}],
        }
    ],
    "negatives": [
        {
            "document_id": "report_2024",
            "page_number": 8,
            "image_path": "pages/report_2024_008.png",
            "negative_type": "reporting_period_mismatch",
            "validation_status": "verified",
        }
    ],
    "answer": {"text": "The revenue was 12.5 million USD.", "annotation_source": "verified_reference"},
    "is_synthetic": True,
    "generation": {
        "template_id": "revenue_bar_v1",
        "template_family": "revenue_chart",
        "seed": 7,
        "transformation": "year_swap",
        "original_values": {"year": "2025"},
        "modified_values": {"year": "2024"},
        "expected_relevance": "irrelevant",
    },
    "provenance": "datasets/generators/revenue_chart.py@v1",
}


def test_valid_record_round_trips():
    r = RetrievalRecord.model_validate(BASE)
    assert RetrievalRecord.model_validate_json(r.model_dump_json()) == r


@pytest.mark.parametrize("bbox", [[0.5, 0.2, 0.4, 0.7], [0, 0, 1.2, 1], [0.1, 0.1, 0.1, 0.5]])
def test_invalid_bbox_rejected(bbox):
    with pytest.raises(ValidationError):
        Region(region_id="r", document_id="d", page_number=1, type="table", bbox=bbox, source="heuristic")


def test_synthetic_without_generation_rejected():
    bad = {**BASE, "generation": None}
    with pytest.raises(ValidationError):
        RetrievalRecord.model_validate(bad)


def test_synthetic_cannot_claim_human_annotation():
    bad = {**BASE, "answer": {"text": "x", "annotation_source": "human_dataset"}}
    with pytest.raises(ValidationError):
        RetrievalRecord.model_validate(bad)


def test_page_cannot_be_positive_and_negative():
    neg = {**BASE["negatives"][0], "document_id": "report_2025"}
    with pytest.raises(ValidationError):
        RetrievalRecord.model_validate({**BASE, "negatives": [neg]})


def test_extra_fields_forbidden():
    with pytest.raises(ValidationError):
        RetrievalRecord.model_validate({**BASE, "confidence": 0.99})


def test_iou():
    assert iou((0, 0, 1, 1), (0, 0, 1, 1)) == 1.0
    assert iou((0, 0, 0.5, 0.5), (0.5, 0.5, 1, 1)) == 0.0
    assert iou((0, 0, 0.5, 1), (0.25, 0, 0.75, 1)) == pytest.approx(1 / 3)
