"""API request/response models (separate from internal storage schemas)."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field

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


class ErrorOut(BaseModel):
    code: str
    message: str
    request_id: str | None
    details: dict = Field(default_factory=dict)
