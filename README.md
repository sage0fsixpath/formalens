# FormaLens — Multimodal Document Intelligence Infrastructure

> Understand documents beyond text.

**Status: early development (0.1.0.dev0).** See [PROJECT_STATUS.md](PROJECT_STATUS.md) for what is tested versus
planned. Only results traceable to files in [`experiments/`](experiments/EXPERIMENTS.md) are reported here.

## Problem
Text-only RAG flattens visually rich business documents (invoices, financial statements, manuals, flowcharts,
dashboards, scans) into plain text and loses tables, layout and small but decisive values. FormaLens keeps page
images, regions and layout, retrieves at page level (region level is planned) with text and visual retrievers, and
returns evidence with real bounding boxes.

Scientific-paper analysis is out of scope.

## Research focus
Literature review round 1 ([research/](research/LITERATURE_REVIEW.md)) found that region-level retrieval, layout
evidence graphs, learned modality routing and budgeted evidence selection are already published. FormaLens therefore
focuses on **controlled counterfactual robustness**: can a visual retriever tell an enterprise page from a
template-identical copy that differs in one decisive value (reporting period, amount, currency, company, invoice ID)?
It also asks whether training on such verified counterfactuals helps. See [research/HYPOTHESES.md](research/HYPOTHESES.md).

### First measured result (EXP-0001, synthetic pilot, 40 invoices)
Pretrained `vidore/colqwen2-v1.0`, pairwise accuracy S(q, original) > S(q, counterfactual), 95% document-group bootstrap CIs:

| Visual tokens per page | All | Reporting period | Amount | Company name |
|---|---|---|---|---|
| processor default | 0.989 (0.978–0.997) | 0.975 (0.925–1.0) | 0.950 (0.875–1.0) | 1.000 |
| 256 | 0.961 (0.942–0.978) | 0.850 (0.725–0.95) | 0.950 (0.875–1.0) | 1.000 |

This is a small synthetic pilot. It does not demonstrate real-world behaviour. Details and limitations are in
[experiments/EXPERIMENTS.md](experiments/EXPERIMENTS.md).

### Counterfactual fine-tuning (EXP-0002 to EXP-0004, synthetic, held-out template family)
4-bit QLoRA of ColQwen2 on the RTX 3050, 100 steps (800 training queries) per arm, tested on 1,800 pairs from an unseen
invoice template, 512 visual tokens:

| Model | All | Reporting period |
|---|---|---|
| pretrained | 0.982 | 0.885 |
| fine-tuned, random negatives | 0.986 | 0.870 |
| fine-tuned, counterfactual negatives | **1.000** | **1.000** |

This gain replicates over 3 training seeds (+0.080 over random negatives, 95% CI +0.052 to +0.110). However, a
harder stress set (EXP-0005/0006: new invoices, finer edits never used in training, scanned pages, 256 tokens)
shows the effect is **edit-specific**. Year shifts stay almost perfectly separable, but day and month changes
become *harder* than with random negatives (for example 0.68 vs 0.98 on day ±1 for scanned pages at 256 tokens).
Overall, counterfactual negatives do not beat random negatives there. A pre-registered follow-up (EXP-0007) trained
on two of three date edits and tested on the third: edit diversity did not help (held-out accuracy below random
negatives by 0.13 to 0.22 on scanned or 256-token pages), and mixing in 50 % random negatives (EXP-0008) did not
close the gap. On real enterprise pages (ViDoRe V3 finance and HR, EXP-0009) the adapters change nDCG@5 by about
one point either way: no harm shown on finance, a small drop (−0.012) on HR for counterfactual training. Counterfactual negatives also beat model-mined hard
negatives on the year-shift edit (EXP-0010, +0.053), so the gain is not just negative hardness. On income statements
(EXP-0011) both fine-tuned arms reach ceiling on fiscal-year edits, so no difference between them can be shown. See
[experiments/EXPERIMENTS.md](experiments/EXPERIMENTS.md#exp-0005--exp-0006--stress-test-and-seed-replication).

## What works now (tested)
- **Ingestion:** signature-checked PDF/PNG/JPEG/TIFF intake with size, page and pixel limits; PDF active-content audit;
  per-workspace dedup; pypdfium2 rendering at 3 resolutions with rotation-correct coordinates; embedded text; RapidOCR
  only when needed (with low-confidence flags); heuristic layout regions; per-page retry; full deletion.
- **Retrieval:** BM25 with identifier-aware tokens; ColQwen2 multi-vector page retrieval with exact MaxSim and an
  embedding cache; RRF and weighted fusion; IR metrics.
- **Evidence graph:** NetworkX graph with explicit and inferred edges, provenance and bounded expansion.
- **Data:** FormaLens-HardNegatives generator (fictitious invoices, single-attribute counterfactuals, three-way relevance labels).
- **Training:** masked MaxSim losses with false-negative masking and a hard-negative margin; resumable 4-bit QLoRA
  script for ColQwen2 (3.34 GB peak VRAM on an RTX 3050), run end to end in EXP-0003 and EXP-0004.
- **API, SDK, CLI:** FastAPI `/api/v1` (workspaces, upload, documents, pages, regions, graphs, search, jobs, history),
  Python SDK (sync and async), `formalens` CLI.

**Web UI:** start the server and open http://localhost:8000/ (redirects to `/ui/`). Drop in a PDF, PNG, JPEG or TIFF;
FormaLens renders and reads each page (PDF text or OCR), marks text lines, layout regions and common business fields
(invoice number, dates, totals, tax, revenue, net income, …) on the page image, and answers questions by quoting the
line it found, highlighted on the page. The Overview tab opens with an extractive summary (document type, key
facts, central sentences, each linked to its place on the page); asking for a "summary" shows the same. Custom fields can be added in the Fields tab. The UI loads nothing from the
internet (strict Content-Security-Policy).

```powershell
.\.venv\Scripts\python.exe -m uvicorn formalens.api.app:create_app --factory --port 8000
```

Set `FORMALENS_VISUAL_RETRIEVAL=true` to also find pages by image (ColQwen2, needs the GPU).

**Not built yet:** generated answers (the `/query` endpoint is extractive: verbatim text with citations, or it abstains), compare, region-level retrieval, Docker.

## Quick start (Windows, PowerShell)
```powershell
python -m venv --system-site-packages .venv
```
```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev,ocr]"
```
```powershell
.\.venv\Scripts\python.exe -m pytest
```
```powershell
.\.venv\Scripts\formalens.exe serve --port 8000
```
Then open http://127.0.0.1:8000/docs. Visual search needs `.[ml]`, the ColQwen2 weights (about 8 GB; set `HF_HOME`)
and `FORMALENS_VISUAL_RETRIEVAL=true`. See [docs/LOCAL_TRAINING.md](docs/LOCAL_TRAINING.md) and [docs/SDK_GUIDE.md](docs/SDK_GUIDE.md).

## Documentation
[Architecture](ARCHITECTURE.md) · [API](docs/API_REFERENCE.md) · [SDK and CLI](docs/SDK_GUIDE.md) ·
[Dataset](docs/DATASET_GUIDE.md) · [Local training](docs/LOCAL_TRAINING.md) · [Security](docs/SECURITY.md) ·
[Environment](docs/ENVIRONMENT_REPORT.md)

## License
Apache-2.0 for FormaLens code. Model checkpoints keep their own licenses: ColQwen2 and Qwen2-VL-2B are Apache-2.0;
Qwen2.5-VL-3B is under the Qwen Research License and is not a shipped default (see
[research/MODEL_COMPATIBILITY.md](research/MODEL_COMPATIBILITY.md)).
