# API reference (v1, partial)

Start: `.\.venv\Scripts\python.exe -m uvicorn formalens.api.app:create_app --factory --port 8000`, then open `/docs` for OpenAPI.

Every `/api/v1` call except `health` and `readiness` needs the header `X-Workspace-ID` (where scoped) and, if
`FORMALENS_API_KEY` is set, `X-API-Key`. Errors look like `{"code", "message", "request_id", "details"}`; every response
carries `X-Request-ID`.

| Method | Path | Status | Notes |
|---|---|---|---|
| GET | `/api/v1/health`, `/api/v1/readiness` | implemented | readiness checks the database |
| GET | `/api/v1/models` | implemented | reports what is actually enabled and loaded; generation is `null` |
| POST/GET | `/api/v1/workspaces` | implemented | |
| POST | `/api/v1/documents/upload` | implemented | multipart `file`; size limit enforced while streaming; ingestion runs in the request by default (201 + document); `?wait=false` queues it on one in-process worker and returns 202 + job (poll `GET /jobs/{id}`). The queue is not durable: unfinished jobs are marked failed at the next start |
| GET | `/api/v1/documents` | implemented | `offset`, `limit` pagination |
| GET/DELETE | `/api/v1/documents/{id}` | implemented | delete removes original, page images, text, regions, embeddings, dedup entry |
| GET | `/api/v1/documents/{id}/status`, `/pages`, `/regions` | implemented | |
| GET | `/api/v1/documents/{id}/pages/{n}/image?size=preview\|retrieval\|detail` | implemented | PNG |
| GET | `/api/v1/documents/{id}/pages/{n}/text` | implemented | stored text lines of the page: `[{text, bbox, source, confidence, low_confidence}]` |
| GET | `/api/v1/documents/{id}/summary` | implemented | extractive summary: `kind` (keyword document-type guess) + `kind_evidence`, `title`, `facts` (default business fields found by label, each with page, box and confidence), `key_sentences` (TF-IDF centrality + MMR over prose regions, with page and box), `stats`, `notes` (low resolution, low OCR confidence), `generated: false`. Nothing is generated |
| GET | `/` → `/ui/` | implemented | web UI (static files in `formalens/web`, same origin, strict CSP, no external requests) |
| GET | `/api/v1/jobs/{id}` | implemented | workspace-scoped |
| GET | `/api/v1/history` | implemented | stores query text and result unit IDs (no document content) |
| POST | `/api/v1/search` | implemented | `mode`: `text` (BM25 + evidence boxes), `visual` and `hybrid` (RRF) need `FORMALENS_VISUAL_RETRIEVAL=true` |
| POST | `/api/v1/documents/{id}/index`, `/jobs/{id}/cancel` | not yet | cancel needs a cancellable worker; the current worker runs jobs to completion |
| POST | `/api/v1/query` | implemented (extractive) | `{query, mode, top_k (pages, ≤20), min_coverage, document_ids}` → `{answer, abstained, confidence, method, generated: false, citations[{document_id, page_number, text, bbox, source, coverage, confidence}], pages_considered}`. Retrieves pages (any `mode`), then returns the best-supported text line joined with its row (e.g. label + value columns) **verbatim**; abstains (`answer: null`) when under `min_coverage` (idf-weighted share of query terms). No language model writes the answer |
| POST | `/api/v1/documents/{id}/extract` | implemented (rule-based) | `{fields: [{name, type: text\|date\|money\|number\|id, labels: [...]}]}` (1–50 fields) → per field `{value, page_number, bbox, label_text, label_bbox, position: same_span\|right\|below, source, confidence}`; method `rule:label-proximity`. Value must match the type; not-found fields return `value: null`. Labels default to the field name with `_` → space |
| POST | `/api/v1/compare` | not yet | |
| GET | `/api/v1/graphs/{document_id}` | implemented | evidence graph (node-link JSON); inferred edges carry `explicit: false` |
| GET | `/api/v1/evidence/{id}` | not yet | |

`confidence` on query and extract results is a heuristic (coverage or position prior × OCR score, halved for
low-confidence OCR), **not calibrated**. Row matching tolerates about 2° of scan skew.

**Synthetic extraction check** (`training/scripts/eval_extract_synth.py`, result `experiments/EXTRACT_synth.json`,
2026-12-04): 40 fresh invoices and 40 income statements from the generators, all templates, RapidOCR, exact match
against the rendered value. Invoices: 1.00 on all four fields when clean; scanned, 0.975 on invoice number (one label
not found) and 1.00 on the rest. Statements: period, revenue and net income 1.00 clean; unit 0.75 clean, because OCR
read "USD" as "UsD" and the value is returned verbatim; scanned, revenue 0.925 (OCR read "51,496" as "51.496"), all
others 1.00. Clean synthetic layouts make this an upper bound for the rules, not a real-document result; real-document
extraction is not measured yet (UNVERIFIED).

Limits: the text index is rebuilt per search, query and extract request (fine for small workspaces; incremental indexing is pending).
The rate limiter is in-memory, per client IP, single process.
