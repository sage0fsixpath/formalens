# FormaLens — Multimodal Document Intelligence Infrastructure

> Understand documents beyond text.

**Status: early development (v0.1.0.dev0).** Only what is listed as TESTED in
[PROJECT_STATUS.md](PROJECT_STATUS.md) works today. No models have been fine-tuned yet and there are
**no benchmark results yet**. This README will only report results traceable to experiment artifacts.

## The problem
Text-only RAG flattens visually rich documents (financial statements, invoices, equipment diagrams,
flowcharts, dashboards, scanned forms) into plain text, which loses tables, chart values, spatial layout
and the relationships between page elements. FormaLens keeps page images, regions and layout, retrieves
evidence at page and region level across modalities, and answers with citations that point to real
bounding boxes on real pages.

## Target use cases
Financial reports, industrial manuals, invoices and purchase orders, operational policies and flowcharts,
software documentation and screenshots, logistics and supply-chain records.
Scientific-paper analysis is explicitly out of scope.

## Planned architecture (summary)
Ingestion (validate → hash → render → text/OCR → layout → regions) → separate indexes (text dense+sparse,
visual page multi-vector, visual region, structured values, evidence graph) → adaptive retrieval
(modality routing, granularity selection, graph expansion, budget-constrained evidence selection) →
grounded generation with validated citations. See [ARCHITECTURE.md](ARCHITECTURE.md).

## What works now
- Secure PDF/PNG/JPEG/TIFF intake: magic-byte checks, size and page limits, decompression-bomb guard, content hashing.
- PDF rendering with pypdfium2 at three resolutions, with rotation-aware coordinate transforms.
- Embedded-text extraction with character-level boxes.
- Versioned Pydantic schemas for documents, regions, evidence and retrieval training records.
- BM25 baseline retrieval and the standard IR metrics (Recall@k, MRR, nDCG, MAP).
- A local GPU environment check (`training/scripts/env_check.py`).

## Quick start (development)
```powershell
python -m venv --system-site-packages .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest
```

## Training
All GPU work runs locally (RTX 3050 6 GB, 4-bit QLoRA, one model at a time). See [docs/LOCAL_TRAINING.md](docs/LOCAL_TRAINING.md).

## License
Apache-2.0 for FormaLens code. Model checkpoints and datasets keep their own licenses (see `research/LICENSES.md` once complete).
