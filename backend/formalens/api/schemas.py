"""API request/response models (separate from internal storage schemas)."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field

from formalens.answering.fields import FieldType
from formalens.schemas.common import NormBBox


class WorkspaceCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)


class WorkspaceOut(BaseModel):
    id: str
    name: str
    created_at: datetime


class JobOut(BaseModel):
    id: str
    kind: str
    status: str
    document_id: str | None
    error: str | None
    created_at: datetime
    finished_at: datetime | None


class UploadOut(BaseModel):
    document_id: str
    duplicate: bool
    job: JobOut


class SearchMode(StrEnum):
    TEXT = "text"
    VISUAL = "visual"
    HYBRID = "hybrid"


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    mode: SearchMode = SearchMode.TEXT
    top_k: int = Field(10, ge=1, le=100)
    document_ids: list[str] | None = None


class EvidenceOut(BaseModel):
    text: str
    bbox: NormBBox
    source: str
    confidence: float | None


class SearchHitOut(BaseModel):
    unit_id: str
    document_id: str
    page_number: int
    rank: int
    score: float
    modality_scores: dict[str, float]
    evidence: list[EvidenceOut]


class SearchOut(BaseModel):
    query: str
    mode: SearchMode
    modalities_used: list[str]
    hits: list[SearchHitOut]
    latency_ms: float


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    mode: SearchMode = SearchMode.TEXT  # how pages are retrieved; answers always come from stored text
    top_k: int = Field(5, ge=1, le=20, description="number of retrieved pages to read")
    min_coverage: float = Field(0.5, ge=0.0, le=1.0, description="abstain below this query-term coverage")
    document_ids: list[str] | None = None


class CitationOut(BaseModel):
    document_id: str
    page_number: int
    text: str
    bbox: NormBBox
    source: str
    coverage: float
    confidence: float


class QueryOut(BaseModel):
    query: str
    answer: str | None
    abstained: bool
    confidence: float
    method: str
    generated: bool = False  # answers are verbatim document text; no language model writes them
    citations: list[CitationOut]
    pages_considered: list[str]
    latency_ms: float


class FieldRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_ .\-]+$")
    type: FieldType = FieldType.TEXT
    labels: list[str] = Field(default_factory=list, max_length=20)


class ExtractRequest(BaseModel):
    fields: list[FieldRequest] = Field(min_length=1, max_length=50)


class FieldValueOut(BaseModel):
    name: str
    value: str | None
    page_number: int | None
    bbox: NormBBox | None
    label_text: str | None
    label_bbox: NormBBox | None
    position: str | None
    source: str | None
    confidence: float


class ExtractOut(BaseModel):
    document_id: str
    method: str
    fields: list[FieldValueOut]
    latency_ms: float


class ErrorOut(BaseModel):
    code: str
    message: str
    request_id: str | None
    details: dict = Field(default_factory=dict)
