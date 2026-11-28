# Threat model and security controls

FormaLens processes confidential, untrusted documents. Every uploaded byte, page text, OCR string and region label is
treated as **data**, never as instructions or code.

| Threat | Control (implemented) | Test | Gap / next |
|---|---|---|---|
| Disguised file types | magic-byte detection; extension must match the detected type | `test_security.py` | — |
| Oversized uploads | size limit enforced while streaming the upload (API) and again in ingestion | `test_api.py`, `test_security.py` | per-workspace quotas |
| Decompression bombs (images) | `Image.MAX_IMAGE_PIXELS` + explicit per-frame pixel check | `test_ingestion.py::test_image_pixel_bomb_rejected` | — |
| Huge PDF pages / page counts | page limit; render scale reduced to a pixel budget | `test_rendering.py` | per-page render timeout |
| PDF active content (JavaScript, Launch, embedded files, XFA) | never executed: forms disabled and no form environment; static audit recorded in metadata; optional reject (`FORMALENS_REJECT_ACTIVE_PDF`) | `test_pdf_audit.py` | encrypted / LZW streams not inspected |
| Compression bombs in PDF streams (audit) | inflate budget of 20 MB per file | `test_pdf_audit.py` | — |
| Path traversal | IDs validated (`check_safe_id`); every path through `safe_join`; filenames sanitised for display only | `test_security.py`, `test_api.py` | — |
| Cross-workspace access | every document route resolves through the caller's workspace; dedup index is per workspace | `test_api.py::test_workspace_isolation` | real user accounts / RBAC |
| Unauthenticated access | optional API key (`FORMALENS_API_KEY`) on all routes except health and readiness | `test_api.py` | per-user keys, rotation |
| Resource exhaustion | in-memory rate limiter per client IP | `test_api.py` | multi-process limiter, job timeouts |
| SQL injection | SQLAlchemy ORM only, no string SQL | — | — |
| Prompt injection via documents | no generator yet. Design rule: document text goes into model prompts only as quoted evidence with IDs, and model output is validated against retrieved evidence | — | test when generation lands |
| SSRF via inference endpoints | remote endpoint disabled by default; `FORMALENS_REMOTE_INFERENCE_ALLOWED_HOSTS` setting exists | — | enforce the allow-list when the remote adapter is built |
| Secret leakage | `.env` ignored by git; tokens only from env / secrets; access log stores path, status and latency, not content or query text | — | secret scanning in CI |
| Data deletion | delete removes original, page images, text, regions, embeddings and the dedup entry | `test_ingestion.py`, `test_api.py` | retention policies, query-history purge |
| XSS | API returns JSON and PNG only; the frontend must render document text as text, never HTML | — | frontend tests |

Reporting vulnerabilities: see `/SECURITY.md`.
