# Project status

Last updated: 2026-12-04. Status labels: NOT STARTED / IN PROGRESS / IMPLEMENTED / TESTED / EXPERIMENTALLY VALIDATED / BLOCKED.
Software tests do **not** imply scientific validation. Experiments so far are synthetic only (see `experiments/EXPERIMENTS.md`).

## Test summary (local, Windows 11, Python 3.14.6)
- `pytest`: 212 passed, 2 skipped (real-model tests, opt-in via `--run-real-models`).
- With `--run-real-models`: RapidOCR and ColQwen2 tests both pass (real models, local GPU).
- `ruff check .` clean; `mypy backend/formalens training/scripts` clean.
- Unit tests use generated PDFs/images and labelled MOCK engines (FakeOCR, FakeEmbedder) for wiring only.

## Modules

| Module | Status | Implemented | Limitations / next |
|---|---|---|---|
| Environment report + local GPU check | TESTED | `docs/ENVIRONMENT_REPORT.md`, `training/scripts/env_check.py` (RTX 3050, sm_8.6, bf16, 5.0 GB free VRAM, 1.7 GB free RAM) | ColQwen2 inference and QLoRA measured (docs/LOCAL_TRAINING.md) |
| Schemas | TESTED | documents, pages, spans (+ OCR low-confidence flag), regions, retrieval training records | evidence-graph and answer schemas pending |
| Security (files) | TESTED | signatures, size/page/pixel limits, filename sanitising, safe IDs, traversal guard | PDF active-content audit, sandboxing, rate limits pending |
| Rendering | TESTED | pypdfium2 3-resolution, pixel budget, rotation-correct coordinates, raster + TIFF | adaptive DPI pending |
| Ingestion | TESTED | hashing, per-workspace dedup, OCR only when needed, heuristic layout, per-page retry, deletion; optional background job (one in-process worker) | queue not durable, no cancel; DOCX/PPTX/XLSX pending |
| OCR (`formalens.ocr`) | TESTED | RapidOCR (Apache-2.0, PP-OCR ONNX, CPU), engine scores kept, low-confidence flag | Tesseract not installed (admin prompt cancelled); OCR accuracy not benchmarked |
| Layout (`formalens.layout`) | TESTED | deterministic heading / paragraph / table-candidate regions | learned DocLayNet detector not yet evaluated; heuristic accuracy unmeasured |
| BM25 + metrics | TESTED | BM25, Recall/Precision/HitRate@k, MRR, MAP, nDCG@k, page-level text baseline | dense text (BGE-M3) pending |
| Multi-vector index | TESTED | exact NumPy MaxSim (equal to the loop reference), persistence, removal by document | Qdrant multivector not yet integrated |
| ColQwen2 embedder + visual page retrieval | TESTED (real model) | lazy load/unload, bf16 on Ampere, padding removed, per-model embedding cache; real test ranks the right page first for 2/2 queries | measured peak 4.60 GB VRAM |
| Hybrid fusion (`formalens.fusion`) | TESTED | min–max / z-score normalisation, RRF, weighted fusion with non-negative, sum-to-one weights | learned routing not started (baseline only, not novel) |
| FormaLens-HardNegatives generator (`formalens.synth`) | TESTED | invoices (2 templates, 6 single-attribute counterfactuals) and income statements (2 templates, 5 counterfactuals incl. unit/scale change with identical numbers), three-way labels (irrelevant / still_relevant / conflicting), verified negatives, field boxes, template-family hold-out | synthetic only; statements not yet used in training or experiments; see docs/DATASET_GUIDE.md |
| Sensitivity evaluation (`formalens.synth.evaluate`) | TESTED | pairwise accuracy per attribute, document-group bootstrap CI, paired bootstrap comparison | used in EXP-0001 to EXP-0004 |
| Retrieval losses (`training/losses`) | TESTED | masked MaxSim, InfoNCE with false-negative masking, hard-negative margin; gradient and optimisation tests | region loss not implemented |
| QLoRA training script | TESTED (real runs) | 4-bit NF4 + released ColQwen2 adapter, explicit negatives (counterfactual / random / none), resumable checkpoints, profiling mode; 3.34 GB peak VRAM, ~77 s per step (8 queries) | micro-batch 1 saturates the loss early; mined-negative arm not implemented |
| Research review | IN PROGRESS (round 1 done) | literature review (40 works, abstract/snippet level), novelty matrix, gaps, revised hypotheses | round 2: full-text reads, licenses |
| VLM 7B fine-tuning | BLOCKED | | 6 GB VRAM; alternative: 2B locally, 7B via remote endpoint |
| Evidence graph (`formalens.evidence_graph`) | TESTED | NetworkX graph: contains, reading order, adjacency, caption→figure, explicit "Figure N" references (cross-page), same reporting period; provenance + explicit flag + heuristic weight; bounded expansion, personalized PageRank; `GET /api/v1/graphs/{id}` | baseline (not novel); not yet evaluated on real documents |
| AGR, learned MAHR | NOT STARTED | | **not novel** (see research/NOVELTY_MATRIX.md); planned as baselines |
| REST API (`formalens.api`) | TESTED | workspaces, upload (streamed size limit), documents, pages, page images, regions, jobs, history, text/visual/hybrid search, API key, rate limit, request IDs, structured errors, workspace isolation, background upload (`?wait=false`), extractive `/query` and rule-based `/documents/{id}/extract`; checked live with uvicorn | in-process job queue only; no generated answers; compare not built; see docs/API_REFERENCE.md |
| Extractive QA + field extraction (`formalens.answering`) | TESTED | `/query` returns a verbatim row with page/box citations or abstains; `/extract` finds typed values by label proximity (same span, right, below; scan-skew tolerant); live-checked with uvicorn; synthetic OCR check: 0.975–1.00 on invoices, 0.75–1.00 on statements (errors are OCR misreads) | no language model; confidence not calibrated; no real-document evaluation yet |
| Live end-to-end benchmark (`training/scripts/bench_live_api.py`) | TESTED | 2026-12-04, RTX 3050, server with OCR + ColQwen2, driven through the SDK (`experiments/BENCH_live_api.json`): 251 pages (40 synthetic, 211 ViDoRe hr). Ingest p50 1.9 s/page synthetic, 5.9 s/page real (CPU OCR dominates); first visual search 366 s (embeds every page once, cached after). ViDoRe hr, 40 queries over the 211 pages judged relevant for them (no extra distractors, easier than the full corpus): nDCG@5 text 0.679, visual 0.765, hybrid 0.734; search p50 0.5 s text, 0.9 s visual. `/query` on synthetic docs: right document 1.00, correct value 1.00 invoices, 0.85 statements (0.70 scanned); p50 0.54 s. `/extract`: 0.95–1.00 per field, p50 0.04 s | single run; locator/target query split was added after a smoke run on the same generators showed 0 % correct |
| Web UI (`formalens/web`, served at `/ui/`) | TESTED | upload by drag-and-drop (background jobs with progress), document list, page viewer with switchable text-line / region / field / evidence overlays, overview (text source, OCR confidence, regions), automatic + custom field extraction, ask with quoted answers and highlighted evidence, per-line text with OCR confidence; checked in a browser on a scanned PNG and a 3-page PDF; no console errors | no build step, plain JS; tested in one browser (Chromium); no automated UI tests beyond route/CSP checks |
| Extractive summary (`formalens.answering.summary`, `GET /documents/{id}/summary`) | TESTED | document-type guess from keywords, default business facts by label proximity, central sentences (TF-IDF centroid + MMR, prose only), quality notes; the UI shows it in Overview and answers "summary / overview / what is this about" questions with it; checked in a browser on a low-resolution scanned tax invoice (client, invoice number, date and tax id correct; no total, because OCR misread "Grand Total") | no language model, so no free-text summary; English function-word filter; doc-type guess is a keyword heuristic; no evaluation set |
| Database (`formalens.database`) | TESTED | SQLAlchemy: workspaces, jobs, query history (SQLite) | no migrations yet |
| Python SDK (`formalens.client`) | TESTED | sync + async clients, typed responses, retries with backoff, structured errors | wraps only existing endpoints |
| CLI (`formalens`) | TESTED | serve, workspace-create, workspaces, upload (batch), documents, search, models, doctor; JSON output; exit codes | `query` and `extract` added; `compare`/`benchmark`/`export` pending |
| CI | TESTED | GitHub Actions: ruff, mypy, pytest (CPU torch), pip-audit, build | real-model tests run locally only |
| Frontend, Docker | NOT STARTED | | Docker not installed |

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
Full records: `experiments/EXPERIMENTS.md`. All synthetic (FormaLens-HardNegatives 0.1.0-pilot, invoices only).

| ID | What | Headline |
|---|---|---|
| EXP-0001 | pretrained ColQwen2, 40-invoice pilot | all 0.989; reporting period drops to 0.850 at 256 tokens |
| EXP-0002 | pretrained ColQwen2, held-out template family, 512 tokens | all 0.982; reporting period 0.885 |
| EXP-0003 | QLoRA, counterfactual negatives | all 1.000 (ceiling) |
| EXP-0004 | QLoRA, random negatives (control) | all 0.986; reporting period 0.870 |
| EXP-0005/0006 | stress sets (finer edits, scan, 256 tokens) + training seeds 43, 44 | year-shift gain replicates; counterfactual arm is worse than random on untrained day/month edits |
| EXP-0007 | H2b: edit-diverse date counterfactuals, held-out date edit (3 folds) | pre-registered criteria all fail; worse than random negatives except at clean 512 |
| EXP-0008 | H2b: as EXP-0007 with 50 % random negatives | P1, P2 fail, P3 holds; still below random negatives on held-out date edits |
| EXP-0009 | real documents: ViDoRe V3 finance_en + hr, all H2 adapters, 512 tokens | no harm shown only for counterfactual on finance_en; counterfactual −0.012 nDCG@5 on hr (CI −0.024 to −0.001); 512 tokens costs 0.04–0.06 vs default |
| EXP-0010 | H2 control (c): mined hard negatives, 3 seeds | cf beats mined on original test (period +0.053, CI +0.033 to +0.075); mined ≈ random on stress sets and on ViDoRe (inconclusive no-harm) |
| EXP-0011 | invoice-trained adapters on income statements | no transfer in the pre-registered sense: both arms ≈ 0.998 on fiscal-year edits (pretrained 0.875) |

**H2: not supported as stated; narrower finding supported (synthetic, 3 seeds).** Counterfactual negatives fix the
edit used in training (year shift: +0.08 to +0.27 over random negatives across the original test and all four stress
conditions). On untrained edits of the same field (day or month ±1) they are worse than random negatives
(−0.03 to −0.30), and on scanned or 256-token pages worse than the pretrained model. Overall stress accuracy:
counterfactual ≈ random at clean 512, lower elsewhere. **H2b (edit-diverse date counterfactuals, held-out date edit): not supported for counterfactual-only negatives
(EXP-0007, pre-registered P1–P3 all fail; pooled −0.127 vs random, CI −0.151 to −0.103).** Mixed negatives
(EXP-0008): also not supported (P1, P2 fail; P3 holds; pooled −0.114 vs random, CI −0.138 to −0.091). **Control (c), mined negatives (EXP-0010):** counterfactual beats mined on the original test (pre-registered primary). **Transfer to income statements (EXP-0011):** not shown; both fine-tuned arms reach ceiling. **Real-document side condition (EXP-0009, ViDoRe V3):** met only for counterfactual adapters on finance_en; on hr they cost 1.2 nDCG@5 points; random-negative adapters inconclusive. (`experiments/env/*.json` are hardware measurements, not experiments.)
