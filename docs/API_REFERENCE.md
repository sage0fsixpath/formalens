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
| GET | `/api/v1/jobs/{id}` | implemented | workspace-scoped |
| GET | `/api/v1/history` | implemented | stores query text and result unit IDs (no document content) |
| POST | `/api/v1/search` | implemented | `mode`: `text` (BM25 + evidence boxes), `visual` and `hybrid` (RRF) need `FORMALENS_VISUAL_RETRIEVAL=true` |
| POST | `/api/v1/documents/{id}/index`, `/jobs/{id}/cancel` | not yet | cancel needs a cancellable worker; the current worker runs jobs to completion |
| POST | `/api/v1/query`, `/compare`, `/extract` | not yet | needs grounded generation |
| GET | `/api/v1/evidence/{id}`, `/graphs/{document_id}` | not yet | |

Limits: the text index is rebuilt per search request (fine for small workspaces; incremental indexing is pending).
The rate limiter is in-memory, per client IP, single process.
