# Project status

Last updated: 2026-11-28. Status labels: NOT STARTED / IN PROGRESS / IMPLEMENTED / TESTED / EXPERIMENTALLY VALIDATED / BLOCKED.
Software tests do **not** imply scientific validation. **No experiments have run yet.**

## Test summary (local, Windows 11, Python 3.14.6)
- `pytest`: 75 passed, 2 skipped (real-model tests, opt-in via `--run-real-models`).
- With `--run-real-models`: the RapidOCR test passes (real CPU model). The ColQwen2 test waits on the model download.
- `ruff check .` clean; `mypy backend/formalens training/scripts` clean.
- Unit tests use generated PDFs/images and labelled MOCK engines (FakeOCR, FakeEmbedder) for wiring only.

## Modules

| Module | Status | Implemented | Limitations / next |
|---|---|---|---|
| Environment report + local GPU check | TESTED | `docs/ENVIRONMENT_REPORT.md`, `training/scripts/env_check.py` (RTX 3050, sm_8.6, bf16, 5.0 GB free VRAM, 1.7 GB free RAM) | ColQwen2 smoke run in progress |
| Schemas | TESTED | documents, pages, spans (+ OCR low-confidence flag), regions, retrieval training records | evidence-graph and answer schemas pending |
| Security (files) | TESTED | signatures, size/page/pixel limits, filename sanitising, safe IDs, traversal guard | PDF active-content audit, sandboxing, rate limits pending |
| Rendering | TESTED | pypdfium2 3-resolution, pixel budget, rotation-correct coordinates, raster + TIFF | adaptive DPI pending |
| Ingestion | TESTED | hashing, per-workspace dedup, OCR only when needed, heuristic layout, per-page retry, deletion | synchronous; DOCX/PPTX/XLSX pending |
| OCR (`formalens.ocr`) | TESTED | RapidOCR (Apache-2.0, PP-OCR ONNX, CPU), engine scores kept, low-confidence flag | Tesseract not installed (admin prompt cancelled); OCR accuracy not benchmarked |
| Layout (`formalens.layout`) | TESTED | deterministic heading / paragraph / table-candidate regions | learned DocLayNet detector not yet evaluated; heuristic accuracy unmeasured |
| BM25 + metrics | TESTED | BM25, Recall/Precision/HitRate@k, MRR, MAP, nDCG@k, page-level text baseline | dense text (BGE-M3) pending |
| Multi-vector index | TESTED | exact NumPy MaxSim (equal to the loop reference), persistence, removal by document | Qdrant multivector not yet integrated |
| ColQwen2 embedder + visual page retrieval | IMPLEMENTED | lazy load/unload, bf16 on Ampere, padding removed, per-model embedding cache | real-model test pending the download |
| Research review | IN PROGRESS (round 1 done) | literature review (40 works, abstract/snippet level), novelty matrix, gaps, revised hypotheses | round 2: full-text reads, licenses |
| Datasets / FormaLens-HardNegatives | NOT STARTED | schema only | now the primary research artifact |
| Fine-tuning (ColQwen2 QLoRA) | NOT STARTED | | needs measured VRAM first |
| VLM 7B fine-tuning | BLOCKED | | 6 GB VRAM; alternative: 2B locally, 7B via remote endpoint |
| AGR, LACEG, MAHR | NOT STARTED | | **not novel** (see research/NOVELTY_MATRIX.md); built as baselines |
| API, frontend, SDK, CLI, Docker, CI | NOT STARTED | | Docker not installed |

## Research direction change (2026-11-28)
Literature round 1 found that region-level retrieval (RegionRAG, multi-granularity frameworks), layout evidence graphs with
cross-page edges (LMEG-Doc, MAGE-RAG), learned modality routing (HC-RAG) and budgeted evidence selection (hypergraph evidence
selection, AdaGReS) are already published. The primary contribution is now **controlled counterfactual robustness**:
template-preserving, verified edits of period, value, unit, entity and ID, used as a sensitivity benchmark and for hard-negative fine-tuning.
See `research/RESEARCH_GAPS.md` and `research/HYPOTHESES.md`.

## Decisions
- 2026-11-28: Kaggle dropped (user decision); all GPU work is local (docs/LOCAL_TRAINING.md).
- 2026-11-28: OCR = RapidOCR instead of Tesseract (no admin rights needed).
- 2026-11-28: model weights cached on E:\hf-cache (`HF_HOME`).

## Known user-side items
- Close other large apps before model runs (only 1.7 GB RAM was free when measured).
- Tesseract stays optional; installing it needs a Windows admin prompt.

## Experiment registry
None yet. (`experiments/env/*.json` are hardware measurements, not experiments.)
