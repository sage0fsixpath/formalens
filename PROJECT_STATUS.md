# Project status

Last updated: 2026-11-28. Status labels: NOT STARTED / IN PROGRESS / IMPLEMENTED / TESTED / EXPERIMENTALLY VALIDATED / BLOCKED.
Software tests do **not** imply scientific validation. **No experiments have run yet.**

## Test summary (local, Windows 11, Python 3.14.6)
`pytest`: 67 passed. `ruff check .`: clean. `mypy backend/formalens training/scripts`: clean.
No test loads a real ML model. All tests are deterministic and use generated PDFs and images.

## Modules

| Module | Status | Implemented | Limitations / next |
|---|---|---|---|
| Environment report | TESTED (manual) | `docs/ENVIRONMENT_REPORT.md` | refresh after installing ML extras |
| Repo / tooling | TESTED | pyproject, ruff, mypy, pytest, `.venv` | CI workflows not yet written |
| Schemas (`formalens.schemas`) | TESTED | documents, pages, spans, regions, retrieval training records; bbox validation; synthetic/human provenance guard | evidence graph and answer schemas pending |
| Security (`formalens.security.files`) | TESTED | magic-byte detection, extension mismatch, size limits, filename sanitising, safe IDs, path-traversal guard | PDF active-content audit, sandboxed parsing, rate limits pending |
| Rendering (`formalens.rendering`) | TESTED | pypdfium2 3-resolution rendering, pixel budget, rotation-aware coordinate transforms (verified against rendered glyphs for 0/90/180/270), raster + multi-frame TIFF, EXIF orientation | adaptive DPI by content type pending |
| Ingestion (`formalens.ingestion`) | TESTED | hashing, per-workspace dedup, storage, per-page failure + retry, deletion | synchronous only; async jobs, OCR, layout, DOCX/PPTX/XLSX pending |
| BM25 + metrics (`formalens.retrieval`) | TESTED | BM25 (identifier-aware tokenizer), Recall/Precision/HitRate@k, MRR, MAP, nDCG@k; page-level text baseline with real evidence boxes | dense (BGE-M3) and visual (ColQwen2) retrieval pending |
| Local GPU check (`training/scripts/env_check.py`) | TESTED (hardware stage run) | GPU/VRAM/bf16/RAM/libraries + optional real ColQwen2 smoke test with independent MaxSim check | `--model-smoke` not run yet (needs ML packages + ~9 GB weights) |
| VLM 7B fine-tuning | BLOCKED | | 6 GB VRAM; no Kaggle (user decision). Alternative: 2B locally, 7B via remote endpoint |
| Research review | IN PROGRESS | verification plan, model license check, draft hypotheses | literature not verified yet; no novelty claims |
| OCR, layout, tables | NOT STARTED | | Tesseract not installed (needs approval) |
| Dense / visual retrieval, Qdrant | NOT STARTED | | |
| AGR, LACEG, MAHR, VHNL | NOT STARTED | | |
| Datasets / FormaLens-HardNegatives | NOT STARTED | schema only | |
| API, frontend, SDK, CLI, Docker, CI | NOT STARTED | | Docker not installed |

## Findings that change the brief
- **Qwen2.5-VL-3B-Instruct is under the Qwen Research License (non-commercial)**, and ColQwen2.5 is built on it.
  Proposed: ColQwen2-v1.0 (Apache-2.0 chain) as the primary retriever, Qwen2-VL-2B-Instruct (Apache-2.0) as the
  permissive local generator fallback. See `research/MODEL_COMPATIBILITY.md`.
- PyMuPDF is installed on this machine but is AGPL. It is banned from the codebase, and a test enforces this.

## Required user actions
1. Approve (or decline) installing Tesseract (~80 MB), the `[ml]` extras (~500 MB) and the ColQwen2 weights (~9 GB, on E:) so the local model smoke test can run.
2. Close other large apps before model runs: only 1.73 GB RAM was free when measured.
3. Confirm the license-driven model changes above.

## Decisions
- 2026-11-28: **Kaggle dropped (user decision).** All GPU work is local. See docs/LOCAL_TRAINING.md.

## Experiment registry
None yet. (`experiments/env/env_report.json` is a hardware measurement, not an experiment.)
