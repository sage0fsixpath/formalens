# CLAUDE.md — FormaLens project conventions

FormaLens: multimodal document intelligence infrastructure ("Understand documents beyond text").
Enterprise / financial / industrial / operational documents. **Scientific-paper analysis is out of scope** as a product feature, training objective or target market.

## Hard rules
- Never fabricate results, training logs, citations, novelty claims, model outputs or deployments. Unverified items are labelled `UNVERIFIED`.
- **No Kaggle** (user decision 2026-11-28). All GPU work runs locally on the RTX 3050 (6 GB VRAM, sm_8.6, bf16 OK) with 7.9 GB RAM.
  One model in GPU memory at a time, 4-bit QLoRA for training, resumable checkpoints. See docs/LOCAL_TRAINING.md.
- No paid APIs, paid OCR, commercial vector DBs or paid GPUs. Ask before any paid service.
- Permissive licenses only in shipped code. **Do not import PyMuPDF (`fitz`) — AGPL.** Use `pypdfium2`.
- Never commit secrets, private documents, model weights or restricted datasets.
- Mocked tests are labelled as such; they never count as model validation.
- Status labels in PROJECT_STATUS.md: NOT STARTED / IN PROGRESS / IMPLEMENTED / TESTED / EXPERIMENTALLY VALIDATED / BLOCKED.

## Layout
- `backend/formalens/` — Python package (modular monolith). Tests in `backend/tests/`.
- `training/` — local training scripts, losses, configs (`scripts/env_check.py` measures the GPU).
- `datasets/` — schemas, generators, manifests (no large files).
- `research/` — literature review, methodology, paper.
- `docs/` — user/dev docs.

## Conventions
- Python ≥ 3.11, Pydantic v2, FastAPI, SQLAlchemy 2. Ruff for lint/format, pytest for tests.
- **Bounding boxes**: normalized `[x0, y0, x1, y1]` in `[0,1]`, origin top-left of the *rendered, rotation-corrected* page, x right, y down. PDF user space (origin bottom-left, points) is converted in `formalens.rendering.coords`.
- Page numbers are **1-based** everywhere in schemas and the API.
- IDs: documents are content-addressed (`sha256` of bytes) plus a workspace-scoped UUID.
- Every inferred relationship / annotation carries `provenance` and `confidence`; synthetic annotations are never labelled human.

## Commands
```powershell
.\.venv\Scripts\python.exe -m pytest backend/tests -q
.\.venv\Scripts\python.exe -m pytest backend/tests --run-real-models   # also loads RapidOCR / ColQwen2 (set HF_HOME=E:\hf-cache)
.\.venv\Scripts\ruff.exe check backend training datasets
```

## Decisions log
- 2026-11-28: Literature round 1 shows region retrieval, layout evidence graphs, modality routing and budgeted selection are already published (2025–2026). Primary research claim moved to controlled counterfactual robustness (research/RESEARCH_GAPS.md). Do not present AGR/LACEG/MAHR as novel.
- 2026-11-28: OCR = RapidOCR (Tesseract install was cancelled at the admin prompt; RapidOCR needs no admin).
- 2026-11-28: pypdfium2 chosen as PDF renderer (license). BM25 implemented in-house (no extra dep). `.venv` reuses system CUDA torch via `--system-site-packages`.
