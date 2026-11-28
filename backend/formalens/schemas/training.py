"""Unified retrieval / QA training-record schema (JSONL manifests, images referenced by path)."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, SerializerFunctionWrapHandler, model_serializer, model_validator

from formalens.schemas import SCHEMA_VERSION
from formalens.schemas.common import AnnotationSource, Domain, NormBBox, RegionType


class Split(StrEnum):
    TRAIN = "train"
    VALIDATION = "validation"
    CONTROLLER = "controller"  # dedicated partition for training routing / granularity controllers
    TEST = "test"
    EXTERNAL = "external"  # external benchmark, never used for training or tuning


class NegativeType(StrEnum):
    RANDOM = "random"
    MINED = "retrieval_mined"
    REPORTING_PERIOD_MISMATCH = "reporting_period_mismatch"
    NUMERIC_VALUE_CHANGE = "numeric_value_change"
    ENTITY_SUBSTITUTION = "entity_substitution"
    INVOICE_ID_CHANGE = "invoice_id_change"
    UNIT_CHANGE = "unit_change"
    LEGEND_CHANGE = "legend_change"
    COMPONENT_LABEL_CHANGE = "component_label_change"
    FORM_VALUE_CHANGE = "form_value_change"
    SETTING_CHANGE = "setting_change"
    EQUIPMENT_MODEL_CHANGE = "equipment_model_change"


class ValidationStatus(StrEnum):
    UNVALIDATED = "unvalidated"
    VERIFIED = "verified"  # relevance relationship confirmed (by construction + automated check, or human)
    REJECTED = "rejected"  # e.g. modified page still answers the query → not a valid negative


class RegionRef(BaseModel):
    model_config = ConfigDict(extra="forbid")
    region_id: str
    type: RegionType
    bbox: NormBBox


class PageRef(BaseModel):
    model_config = ConfigDict(extra="forbid")
    document_id: str
    page_number: int = Field(ge=1)
    image_path: str
    regions: list[RegionRef] = Field(default_factory=list)


class NegativeRef(PageRef):
    negative_type: NegativeType
    validation_status: ValidationStatus = ValidationStatus.UNVALIDATED
    edit: str | None = None  # fine-grained edit name, e.g. "issue_date@day" (stress sets only)

    @model_serializer(mode="wrap")
    def _omit_empty_edit(self, handler: SerializerFunctionWrapHandler) -> Any:
        # Keeps manifests written before ``edit`` existed byte-identical when rebuilt.
        data = handler(self)
        if isinstance(data, dict) and data.get("edit") is None:
            data.pop("edit", None)
        return data


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str
    annotation_source: AnnotationSource


class GenerationInfo(BaseModel):
    """Required for synthetic records (FormaLens-HardNegatives)."""

    model_config = ConfigDict(extra="forbid")
    template_id: str
    template_family: str
    seed: int
    transformation: str
    original_values: dict[str, str] = Field(default_factory=dict)
    modified_values: dict[str, str] = Field(default_factory=dict)
    expected_relevance: str  # e.g. "positive", "irrelevant", "still_relevant"


class RetrievalRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = SCHEMA_VERSION
    id: str
    source_dataset: str
    source_document_id: str
    document_group_id: str  # leakage unit: all records of a group share a split
    split: Split
    domain: Domain
    query: str = Field(min_length=1)
    positives: list[PageRef] = Field(min_length=1)
    negatives: list[NegativeRef] = Field(default_factory=list)
    # Modified pages that still answer the query identically: never use as negatives (false-negative control).
    also_relevant: list[PageRef] = Field(default_factory=list)
    # Modified pages that match the query but give a different answer: excluded from training and pair evaluation.
    conflicting: list[PageRef] = Field(default_factory=list)
    answer: Answer | None = None
    is_synthetic: bool = False
    generation: GenerationInfo | None = None
    provenance: str = Field(min_length=1, description="free-text source / licence / script reference")

    @model_validator(mode="after")
    def _synthetic_has_generation(self) -> RetrievalRecord:
        if self.is_synthetic and self.generation is None:
            raise ValueError("synthetic records must include generation info")
        if (
            self.is_synthetic
            and self.answer is not None
            and self.answer.annotation_source == AnnotationSource.HUMAN_DATASET
        ):
            raise ValueError("synthetic records cannot carry human annotations")
        pos = {(p.document_id, p.page_number) for p in [*self.positives, *self.also_relevant, *self.conflicting]}
        for n in self.negatives:
            if (n.document_id, n.page_number) in pos:
                raise ValueError(f"page {n.document_id}#{n.page_number} is both positive and negative")
        return self
