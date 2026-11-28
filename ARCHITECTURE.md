# FormaLens Architecture

Modular monolith. One Python package (`formalens`) with clear internal boundaries; inference sits behind an
adapter interface so local, sequential, remote and retrieval-only modes can be swapped by configuration.

```
            ┌──────────── API (FastAPI, /api/v1) ────────────┐
upload ───► │ security ► ingestion ► rendering ► ocr/layout  │
            │                 │                               │
            │                 ▼                               │
            │   indexing: text(BM25 + dense) │ visual page    │
            │             visual region │ structured │ graph  │
            │                 │                               │
query ────► │ routing(MAHR) ► retrieval ► fusion ► graph exp. │
            │      ► granularity(AGR) ► budget selection      │
            │                 │                               │
            │ generation ► citations validation ► response    │
            └─────────────────────────────────────────────────┘
                 inference adapters: none | local | sequential | remote
```

## Module map (`backend/formalens/`)
| Module | Responsibility | Status |
|---|---|---|
| `core` | settings, logging, errors, hashing | IMPLEMENTED |
| `schemas` | versioned Pydantic models (documents, regions, evidence, training records) | IMPLEMENTED |
| `security` | file signature checks, limits, safe paths | IMPLEMENTED |
| `rendering` | pypdfium2 rendering, multi-resolution images, coordinate transforms | IMPLEMENTED |
| `ingestion` | pipeline orchestration, text extraction, OCR when needed, layout | TESTED (sync; async jobs pending) |
| `ocr` | RapidOCR engine (PP-OCR via onnxruntime, CPU), confidence + low-confidence flag | TESTED (real-model test opt-in) |
| `layout` | deterministic heuristic regions (heading / paragraph / table candidate) | TESTED |
| `embeddings` | ColQwen2 multi-vector embedder, lazy load/unload, padding removed | IMPLEMENTED (real-model test opt-in) |
| `indexing` | exact NumPy MaxSim multi-vector index with persistence | TESTED |
| `retrieval` | BM25 baseline, metrics, visual page retrieval with embedding cache | TESTED |
| `tables`, `routing`, `granularity`, `evidence_graph`, `fusion`, `generation`, `citations`, `inference`, `api`, `database` | see roadmap | NOT STARTED |

Modules are created when they receive real code — no empty placeholders.

## Coordinate convention
- **Normalized bbox** `[x0, y0, x1, y1]`, floats in `[0, 1]`, top-left origin of the page *as displayed*
  (after applying `/Rotate`), x to the right, y downward. `x0 < x1`, `y0 < y1`.
- **PDF user space**: points, origin bottom-left of the *unrotated* MediaBox/CropBox.
- **Rendered pixels**: `(px, py)` of an image rendered at `scale = dpi / 72`, already rotated.
- Conversions live in `formalens.rendering.coords` and are round-trip tested for rotations 0/90/180/270.
- Frontend viewers multiply normalized boxes by the displayed image width/height.

## Storage layout (`FORMALENS_STORAGE_DIR`)
```
storage/
  workspaces/<workspace_id>/documents/<document_id>/
     original.<ext>          # original bytes, never executed
     manifest.json           # DocumentRecord
     pages/<n>_{preview,retrieval,detail}.png
     text/<n>.json           # TextSpan list with normalized boxes (embedded text and/or OCR)
     regions/<n>.json        # Region list (heuristic layout)
     embeddings/<model>/<n>.npy  # multi-vector page embeddings (float16), keyed by model id
```
Workspace and document IDs are validated as UUID/hex before being joined to paths (path-traversal guard).

## Retrieval indexing plan
- Visual page index: ColQwen multi-vector embeddings. Qdrant multivector (MaxSim comparator) for candidates,
  exact MaxSim rerank in-process when needed. A local exact-search NumPy index is provided for dev/bench.
- Text: BM25 (in-house) + BGE-M3 dense.
- Graph: NetworkX, persisted as node-link JSON per document.
