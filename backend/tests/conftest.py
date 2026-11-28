from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from formalens.core.config import Settings  # noqa: E402
from formalens.ingestion.storage import DocumentStore  # noqa: E402


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--run-real-models", action="store_true", help="run tests that load real ML models")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--run-real-models"):
        return
    skip = pytest.mark.skip(reason="real model test: pass --run-real-models")
    for item in items:
        if "real_model" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        storage_dir=tmp_path / "storage",
        max_upload_mb=5,
        max_pages=20,
        render_dpi_preview=36,
        render_dpi_retrieval=72,
        render_dpi_detail=100,
    )


@pytest.fixture
def store(settings: Settings) -> DocumentStore:
    return DocumentStore(settings.storage_dir)
