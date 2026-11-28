"""Runtime settings, loaded from environment variables prefixed ``FORMALENS_`` (and an optional .env)."""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class InferenceMode(StrEnum):
    RETRIEVAL_ONLY = "retrieval_only"
    LOCAL_SEQUENTIAL = "local_sequential"
    LOCAL_FULL = "local_full"
    REMOTE = "remote"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="FORMALENS_", env_file=".env", extra="ignore")

    env: str = "development"
    storage_dir: Path = Path("./storage")
    database_url: str = "sqlite:///./storage/formalens.db"

    max_upload_mb: int = Field(50, ge=1, le=2048)
    max_pages: int = Field(500, ge=1, le=10000)
    # Guard against decompression bombs (raster images and rendered pages).
    max_image_pixels: int = Field(80_000_000, ge=1_000_000)
    reject_active_pdf: bool = False  # reject PDFs declaring JavaScript / launch actions / embedded files / XFA

    render_dpi_preview: int = Field(48, ge=24, le=150)
    render_dpi_retrieval: int = Field(110, ge=48, le=300)
    render_dpi_detail: int = Field(200, ge=72, le=600)

    # API
    api_key: str | None = None  # when set, every /api/v1 request except health must send X-API-Key
    rate_limit_per_minute: int = Field(120, ge=1)
    visual_retrieval: bool = False  # load ColQwen2 in the API process for visual / hybrid search
    ocr_enabled: bool = True

    inference_mode: InferenceMode = InferenceMode.RETRIEVAL_ONLY
    remote_inference_url: str | None = None
    remote_inference_allowed_hosts: str = "localhost,127.0.0.1"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()
