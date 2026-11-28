# Implementation Roadmap

Ordered phases (from the project brief). Each phase finishes with tests and a PROJECT_STATUS.md update.
**All work, including GPU training, runs on this PC** (RTX 3050 6 GB; no Kaggle, user decision 2026-11-28).
GPU jobs are resumable scripts in `training/scripts/`, sized for 6 GB VRAM and 7.9 GB RAM (see docs/LOCAL_TRAINING.md).

| # | Phase | Exit criterion |
|---|---|---|
| 1 | Environment & repo setup | env report, tooling, tests running ✅ |
| 2 | Research verification | literature review with verified citations; refined hypotheses; novelty matrix |
| 3 | Basic ingestion | PDF/image intake, rendering, text, OCR, layout, storage + tests |
| 4 | Baseline retrieval | BM25, BGE-M3, original ColQwen2 page retrieval; baseline numbers on a small real set |
| 5 | Dataset infrastructure | unified schema, loaders for approved datasets, leakage-safe splits, FormaLens-HardNegatives pilot (500–1,000) |
| 6 | Retriever fine-tuning (local QLoRA) | memory-profiled pilot → standard FT → hard-negative FT, resumable checkpoints |
| 7 | Region retrieval & AGR | region index, hierarchical retrieval, budgeted selection, evaluated under budgets |
| 8 | Evidence graph (LACEG) | spatial + semantic edges with provenance, graph retrieval, ablation |
| 9 | Modality fusion (MAHR) | controller trained on measured outcomes, vs RRF / fixed |
| 10 | VLM reasoning | grounded generation with Qwen2-VL-2B locally (7B via remote endpoint), citation validation; small-VLM QLoRA only if profiling allows |
| 11 | Benchmarking | ablations and statistics from artifacts; scaled to what one 6 GB GPU can run, limits documented |
| 12 | Model export | adapters + cards, re-evaluated after export |
| 13 | Backend API | all /api/v1 endpoints, jobs, workspaces, security |
| 14 | Frontend | Next.js app against real backend |
| 15 | SDK, CLI, CI | packages + GitHub Actions |
| 16 | Testing & optimisation | e2e, security tests, profiling |
| 17 | Deployment | Docker compose works locally |
| 18 | Publication | only after user approval |

## Scope changes from dropping Kaggle
- Qwen2.5-VL-7B fine-tuning: **BLOCKED** (does not fit 6 GB VRAM). The functional alternative is the pretrained 7B through a remote endpoint, or Qwen2-VL-2B locally.
- Retriever fine-tuning needs 4-bit QLoRA with a reduced image token budget. If even that doesn't fit, the fallback is the smaller ColSmol-256M retriever, documented as a reduced configuration.
- Benchmarks and ablations use smaller evaluation sets and fewer seeds; this is reported explicitly.

## Immediate next steps
1. Phase 2: online literature sweep (`research/RESEARCH_VERIFICATION_PLAN.md`).
2. After approval of the ~500 MB packages and ~9 GB of weights: `python training/scripts/env_check.py --model-smoke` to measure ColQwen2 VRAM and RAM.
3. Phase 3: OCR (Tesseract, after approval), layout detection, async job system.
