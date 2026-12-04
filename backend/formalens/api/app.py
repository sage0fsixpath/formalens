"""FormaLens REST API (``/api/v1``). Run: ``uvicorn formalens.api.app:create_app --factory``.

Current scope (honest): ingestion runs inside the upload request by default; with ``?wait=false`` it is queued
on one in-process worker thread and the request returns 202 with the job (poll ``GET /jobs/{id}``). The queue is
not durable: jobs still queued or running when the server stops are marked failed at the next start.
search supports text (BM25 with evidence boxes), visual (ColQwen2, opt-in via FORMALENS_VISUAL_RETRIEVAL) and
hybrid (reciprocal rank fusion of both). ``/query`` returns an *extractive* answer (verbatim text with page and box
citations, or an abstention) and ``/documents/{id}/extract`` finds field values by label proximity; neither uses a
language model. Answer generation and document comparison are not built yet.
"""

# No `from __future__ import annotations` here: FastAPI must resolve the dependency aliases (DB, WS) defined
# inside create_app at runtime.
import logging
import threading
import time
import uuid
from collections import defaultdict, deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from typing import Annotated, Any

from fastapi import Depends, FastAPI, File, Header, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from sqlalchemy.orm import Session, sessionmaker

from formalens import __version__
from formalens.api.schemas import (
    CitationOut,
    EvidenceOut,
    ExtractOut,
    ExtractRequest,
    FieldValueOut,
    JobOut,
    QueryOut,
    QueryRequest,
    SearchHitOut,
    SearchMode,
    SearchOut,
    SearchRequest,
    UploadOut,
    WorkspaceCreate,
    WorkspaceOut,
)
from formalens.core.config import Settings, get_settings
from formalens.core.errors import FileTooLarge, FormaLensError, NotFound, ValidationFailed
from formalens.database.models import Job, QueryLog, Workspace, make_engine, make_session_factory
from formalens.fusion.hybrid import reciprocal_rank_fusion
from formalens.ingestion.pipeline import ingest_bytes
from formalens.ingestion.storage import DocumentStore
from formalens.retrieval.text_baseline import TextBaselineRetriever
from formalens.schemas.document import DocumentRecord, Region
from formalens.security.files import check_safe_id, safe_join

log = logging.getLogger("formalens.api")
API = "/api/v1"


class RateLimiter:
    """In-memory sliding-window limiter per client key (single-process deployments)."""

    def __init__(self, per_minute: int) -> None:
        self.per_minute = per_minute
        self.hits: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        q = self.hits[key]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= self.per_minute:
            return False
        q.append(now)
        return True


class Services:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        settings.storage_dir.mkdir(parents=True, exist_ok=True)
        self.store = DocumentStore(settings.storage_dir)
        db_url = settings.database_url
        self.sessions: sessionmaker = make_session_factory(make_engine(db_url))
        self.limiter = RateLimiter(settings.rate_limit_per_minute)
        # One ingestion at a time (synchronous uploads and the background worker share the lock).
        self.ingest_lock = threading.Lock()
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="formalens-ingest")
        self._fail_interrupted_jobs()
        self._ocr: Any = None
        self._embedder: Any = None

    def _fail_interrupted_jobs(self) -> None:
        with self.sessions() as s:
            stale = s.query(Job).filter(Job.status.in_(("queued", "running"))).all()
            for j in stale:
                j.status, j.finished_at = "failed", _utc()
                j.error = "interrupted: server stopped before the job finished"
            s.commit()

    def ingest(self, job_id: str, data: bytes, filename: str, workspace_id: str) -> tuple[Any, Job]:
        """Run one ingestion job and record its outcome; re-raises ingestion errors after recording them."""
        with self.sessions() as s:
            job = s.get(Job, job_id)
            assert job is not None
            job.status = "running"
            s.commit()
            try:
                with self.ingest_lock:
                    res = ingest_bytes(data, filename, workspace_id, self.store, self.settings, ocr=self.ocr)
            except FormaLensError as e:
                job.status, job.error, job.finished_at = "failed", f"{e.code}: {e.message}", _utc()
                s.commit()
                raise
            except Exception as e:  # background jobs must never die silently
                job.status, job.error, job.finished_at = "failed", f"internal_error: {type(e).__name__}", _utc()
                s.commit()
                raise
            job.status, job.document_id, job.finished_at = "succeeded", res.record.document_id, _utc()
            s.commit()
            return res, job

    def ingest_background(self, job_id: str, data: bytes, filename: str, workspace_id: str) -> None:
        def task() -> None:
            try:
                self.ingest(job_id, data, filename, workspace_id)
            except Exception:
                log.exception("background ingestion job %s failed", job_id)

        self.worker.submit(task)

    @property
    def ocr(self) -> Any:
        if self.settings.ocr_enabled and self._ocr is None:
            try:
                from formalens.ocr.engine import RapidOCREngine

                self._ocr = RapidOCREngine()
            except ImportError:
                log.warning("RapidOCR not installed; image pages will be flagged needs_ocr")
                self.settings.ocr_enabled = False
        return self._ocr

    @property
    def embedder(self) -> Any:
        if not self.settings.visual_retrieval:
            return None
        if self._embedder is None:
            from formalens.embeddings.colqwen import ColQwen2Embedder

            self._embedder = ColQwen2Embedder()
        return self._embedder


def _utc() -> datetime:
    return datetime.now(UTC)


def _job_out(j: Job) -> JobOut:
    return JobOut(
        id=j.id,
        kind=j.kind,
        status=j.status,
        document_id=j.document_id,
        error=j.error,
        created_at=j.created_at,
        finished_at=j.finished_at,
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    svc = Services(settings)
    app = FastAPI(title="FormaLens API", version=__version__, docs_url="/docs")
    app.state.services = svc

    # ------------------------------------------------------------ middleware & errors
    @app.middleware("http")
    async def request_context(request: Request, call_next):  # type: ignore[no-untyped-def]
        rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        request.state.request_id = rid
        path = request.url.path
        if path.startswith(API) and not path.startswith(f"{API}/health") and not path.startswith(f"{API}/readiness"):
            if settings.api_key and request.headers.get("X-API-Key") != settings.api_key:
                return JSONResponse(
                    status_code=401,
                    headers={"X-Request-ID": rid},
                    content={
                        "code": "unauthorized",
                        "message": "missing or invalid API key",
                        "request_id": rid,
                        "details": {},
                    },
                )
            client = request.client.host if request.client else "unknown"
            if not svc.limiter.allow(client):
                return JSONResponse(
                    status_code=429,
                    headers={"X-Request-ID": rid},
                    content={"code": "rate_limited", "message": "too many requests", "request_id": rid, "details": {}},
                )
        t0 = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Request-ID"] = rid
        # Structured access log: no document content, no query text.
        log.info(
            "request",
            extra={
                "request_id": rid,
                "path": path,
                "status": response.status_code,
                "ms": round((time.perf_counter() - t0) * 1000, 1),
            },
        )
        return response

    @app.exception_handler(FormaLensError)
    async def fl_error(request: Request, exc: FormaLensError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.http_status,
            content={
                "code": exc.code,
                "message": exc.message,
                "request_id": getattr(request.state, "request_id", None),
                "details": {k: v for k, v in exc.details.items() if isinstance(v, int | float | str)},
            },
        )

    # ------------------------------------------------------------ dependencies
    def db() -> Iterator[Session]:
        with svc.sessions() as s:
            yield s

    DB = Annotated[Session, Depends(db)]

    def workspace(x_workspace_id: Annotated[str, Header()], s: DB) -> str:
        check_safe_id(x_workspace_id)
        if s.get(Workspace, x_workspace_id) is None:
            raise NotFound(f"workspace {x_workspace_id} not found")
        return x_workspace_id

    WS = Annotated[str, Depends(workspace)]

    def document(document_id: str, ws: WS) -> DocumentRecord:
        check_safe_id(document_id)
        return svc.store.load_manifest(ws, document_id)

    # ------------------------------------------------------------ health
    @app.get(f"{API}/health")
    def health() -> dict:
        return {"status": "ok", "version": __version__}

    @app.get(f"{API}/readiness")
    def readiness(s: DB) -> dict:
        s.query(Workspace).limit(1).all()
        return {
            "status": "ready",
            "storage": str(settings.storage_dir),
            "visual_retrieval": settings.visual_retrieval,
            "ocr_enabled": settings.ocr_enabled,
        }

    @app.get(f"{API}/models")
    def models() -> dict:
        emb = svc._embedder
        return {
            "text_retrieval": {"id": "bm25-okapi", "loaded": True},
            "visual_retrieval": {
                "id": "vidore/colqwen2-v1.0",
                "enabled": settings.visual_retrieval,
                "loaded": bool(emb and emb.loaded),
            },
            "ocr": {"id": "rapidocr (PP-OCR onnx)", "enabled": settings.ocr_enabled},
            "generation": {
                "id": None,
                "mode": settings.inference_mode.value,
                "note": "answer generation not implemented yet",
            },
        }

    # ------------------------------------------------------------ workspaces
    @app.post(f"{API}/workspaces", status_code=201)
    def create_workspace(body: WorkspaceCreate, s: DB) -> WorkspaceOut:
        w = Workspace(id=uuid.uuid4().hex, name=body.name)
        s.add(w)
        s.commit()
        return WorkspaceOut(id=w.id, name=w.name, created_at=w.created_at)

    @app.get(f"{API}/workspaces")
    def list_workspaces(s: DB) -> list[WorkspaceOut]:
        return [
            WorkspaceOut(id=w.id, name=w.name, created_at=w.created_at)
            for w in s.query(Workspace).order_by(Workspace.created_at)
        ]

    # ------------------------------------------------------------ documents
    @app.post(f"{API}/documents/upload", status_code=201, response_model=None)
    async def upload(
        ws: WS, s: DB, file: Annotated[UploadFile, File()], wait: Annotated[bool, Query()] = True
    ) -> UploadOut | JSONResponse:
        limit = settings.max_upload_bytes
        chunks, size = [], 0
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > limit:
                raise FileTooLarge(f"upload exceeds {limit} bytes", limit=limit)
            chunks.append(chunk)
        job = Job(id=uuid.uuid4().hex, workspace_id=ws, kind="ingest", status="queued")
        s.add(job)
        s.commit()
        data, name = b"".join(chunks), file.filename or "upload"
        if not wait:
            svc.ingest_background(job.id, data, name, ws)
            return JSONResponse(status_code=202, content=_job_out(job).model_dump(mode="json"))
        res, done = svc.ingest(job.id, data, name, ws)
        return UploadOut(document_id=res.record.document_id, duplicate=res.duplicate, job=_job_out(done))

    @app.get(f"{API}/documents")
    def list_documents(
        ws: WS, offset: Annotated[int, Query(ge=0)] = 0, limit: Annotated[int, Query(ge=1, le=200)] = 50
    ) -> dict:
        docs = svc.store.list_documents(ws)
        items = [d.model_dump(mode="json", exclude={"pages"}) for d in docs[offset : offset + limit]]
        return {"total": len(docs), "offset": offset, "limit": limit, "items": items}

    @app.get(f"{API}/documents/{{document_id}}")
    def get_document(doc: Annotated[DocumentRecord, Depends(document)]) -> DocumentRecord:
        return doc

    @app.get(f"{API}/documents/{{document_id}}/status")
    def document_status(doc: Annotated[DocumentRecord, Depends(document)]) -> dict:
        return {
            "document_id": doc.document_id,
            "status": doc.status.value,
            "page_count": doc.page_count,
            "pages": [
                {"page_number": p.page_number, "status": p.status.value, "needs_ocr": p.needs_ocr, "error": p.error}
                for p in doc.pages
            ],
        }

    @app.get(f"{API}/documents/{{document_id}}/pages")
    def document_pages(doc: Annotated[DocumentRecord, Depends(document)]) -> list[dict]:
        return [p.model_dump(mode="json") for p in doc.pages]

    @app.get(f"{API}/documents/{{document_id}}/pages/{{page_number}}/image")
    def page_image(
        doc: Annotated[DocumentRecord, Depends(document)],
        page_number: int,
        ws: WS,
        size: Annotated[str, Query(pattern="^(preview|retrieval|detail)$")] = "preview",
    ) -> FileResponse:
        page = next((p for p in doc.pages if p.page_number == page_number), None)
        if page is None or size not in page.images:
            raise NotFound(f"page {page_number} image '{size}' not found")
        ddir = svc.store.document_dir(ws, doc.document_id)
        return FileResponse(safe_join(ddir, page.images[size].path), media_type="image/png")

    @app.get(f"{API}/documents/{{document_id}}/pages/{{page_number}}/text")
    def page_text(doc: Annotated[DocumentRecord, Depends(document)], page_number: int, ws: WS) -> list[dict]:
        """Stored text lines of one page (embedded PDF text and/or OCR) with normalised boxes and confidence."""
        import json

        if not any(p.page_number == page_number for p in doc.pages):
            raise NotFound(f"page {page_number} not found")
        f = svc.store.document_dir(ws, doc.document_id) / "text" / f"{page_number:04d}.json"
        return json.loads(f.read_text("utf-8")) if f.exists() else []

    @app.get(f"{API}/documents/{{document_id}}/regions")
    def document_regions(doc: Annotated[DocumentRecord, Depends(document)], ws: WS) -> list[Region]:
        import json

        ddir = svc.store.document_dir(ws, doc.document_id)
        out: list[Region] = []
        for p in doc.pages:
            f = ddir / "regions" / f"{p.page_number:04d}.json"
            if f.exists():
                out.extend(Region.model_validate(r) for r in json.loads(f.read_text("utf-8")))
        return out

    @app.get(f"{API}/documents/{{document_id}}/summary")
    def document_summary(doc: Annotated[DocumentRecord, Depends(document)], ws: WS) -> dict:
        """Extractive summary: document-type guess, key facts quoted by label, central sentences; all cited."""
        from dataclasses import asdict

        from formalens.answering.summary import summarise

        t0 = time.perf_counter()
        tr = TextBaselineRetriever(svc.store, ws)
        tr.build([doc.document_id])
        spans = {p.page_number: tr.spans(f"{doc.document_id}#p{p.page_number}") for p in doc.pages}
        out = asdict(summarise(doc.pages, spans, document_regions(doc, ws)))
        out |= {"document_id": doc.document_id, "generated": False}
        out["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return out

    @app.get(f"{API}/graphs/{{document_id}}")
    def document_graph(doc: Annotated[DocumentRecord, Depends(document)], ws: WS) -> dict:
        """Evidence graph (node-link JSON). Inferred edges have ``explicit: false``; weights are heuristic scores."""
        from formalens.evidence_graph.builder import build_graph, to_json

        return to_json(build_graph(doc.document_id, document_regions(doc, ws)))

    @app.delete(f"{API}/documents/{{document_id}}", status_code=204)
    def delete_document(doc: Annotated[DocumentRecord, Depends(document)], ws: WS) -> None:
        svc.store.delete_document(ws, doc.document_id)  # removes images, text, regions, embeddings, dedup entry

    # ------------------------------------------------------------ jobs & history
    @app.get(f"{API}/jobs/{{job_id}}")
    def get_job(job_id: str, ws: WS, s: DB) -> JobOut:
        j = s.get(Job, job_id)
        if j is None or j.workspace_id != ws:
            raise NotFound(f"job {job_id} not found")
        return _job_out(j)

    @app.get(f"{API}/history")
    def history(ws: WS, s: DB, limit: Annotated[int, Query(ge=1, le=200)] = 50) -> list[dict]:
        rows = s.query(QueryLog).filter_by(workspace_id=ws).order_by(QueryLog.created_at.desc()).limit(limit)
        return [
            {
                "id": r.id,
                "query": r.query,
                "mode": r.mode,
                "result_units": r.result_units,
                "created_at": r.created_at.isoformat(),
            }
            for r in rows
        ]

    # ------------------------------------------------------------ search
    def retrieve(
        query: str, mode: SearchMode, k_cand: int, document_ids: list[str] | None, ws: str
    ) -> tuple[dict[str, list[tuple[str, float]]], dict[str, list[EvidenceOut]], TextBaselineRetriever]:
        if document_ids:
            for d in document_ids:
                check_safe_id(d)
        if mode in (SearchMode.VISUAL, SearchMode.HYBRID) and svc.embedder is None:
            raise ValidationFailed("visual retrieval is disabled (set FORMALENS_VISUAL_RETRIEVAL=true)")
        runs: dict[str, list[tuple[str, float]]] = {}
        evidence: dict[str, list[EvidenceOut]] = {}
        tr = TextBaselineRetriever(svc.store, ws)
        tr.build(document_ids)
        if mode in (SearchMode.TEXT, SearchMode.HYBRID):
            hits = tr.search(query, k=k_cand)
            runs["text_bm25"] = [(h.unit_id, h.score) for h in hits]
            for h in hits:
                evidence[h.unit_id] = [
                    EvidenceOut(text=e.text, bbox=e.bbox, source=e.source.value, confidence=e.confidence)
                    for e in h.evidence
                ]
        if mode in (SearchMode.VISUAL, SearchMode.HYBRID):
            from formalens.retrieval.visual import VisualPageRetriever

            vr = VisualPageRetriever(svc.store, ws, svc.embedder)
            vr.build(document_ids)
            runs["visual_colqwen2"] = [(h.unit_id, h.score) for h in vr.search(query, k=k_cand)]
        return runs, evidence, tr

    def fuse(runs: dict[str, list[tuple[str, float]]]) -> list[tuple[str, float]]:
        return next(iter(runs.values())) if len(runs) == 1 else reciprocal_rank_fusion(runs)

    def log_query(s: Session, ws: str, query: str, mode: str, units: list[str]) -> None:
        s.add(QueryLog(id=uuid.uuid4().hex, workspace_id=ws, query=query, mode=mode, result_units=units))
        s.commit()

    @app.post(f"{API}/search")
    def search(body: SearchRequest, ws: WS, s: DB) -> SearchOut:
        t0 = time.perf_counter()
        runs, evidence, _ = retrieve(body.query, body.mode, max(body.top_k * 3, 20), body.document_ids, ws)
        per_mod = {m: dict(r) for m, r in runs.items()}
        out_hits = []
        for rank, (uid, score) in enumerate(fuse(runs)[: body.top_k], start=1):
            doc_id, page = uid.rsplit("#p", 1)
            out_hits.append(
                SearchHitOut(
                    unit_id=uid,
                    document_id=doc_id,
                    page_number=int(page),
                    rank=rank,
                    score=round(score, 6),
                    modality_scores={m: round(v[uid], 6) for m, v in per_mod.items() if uid in v},
                    evidence=evidence.get(uid, []),
                )
            )
        log_query(s, ws, body.query, body.mode.value, [h.unit_id for h in out_hits])
        return SearchOut(
            query=body.query,
            mode=body.mode,
            modalities_used=list(runs),
            hits=out_hits,
            latency_ms=round((time.perf_counter() - t0) * 1000, 1),
        )

    # ------------------------------------------------------------ query & extract (extractive, no LLM)
    @app.post(f"{API}/query")
    def query(body: QueryRequest, ws: WS, s: DB) -> QueryOut:
        """Retrieve pages, then return the best-supported line verbatim with citations, or abstain."""
        from formalens.answering.extractive import PageSpans, answer

        t0 = time.perf_counter()
        runs, _, tr = retrieve(body.query, body.mode, max(body.top_k * 3, 20), body.document_ids, ws)
        units = [uid for uid, _ in fuse(runs)[: body.top_k]]
        pages = [
            PageSpans(uid.rsplit("#p", 1)[0], int(uid.rsplit("#p", 1)[1]), rank, tr.spans(uid))
            for rank, uid in enumerate(units, start=1)
        ]
        a = answer(body.query, pages, tr.index.idf, min_coverage=body.min_coverage)
        log_query(s, ws, body.query, f"query:{body.mode.value}", units)
        return QueryOut(
            query=body.query,
            answer=a.answer,
            abstained=a.abstained,
            confidence=a.confidence,
            method=a.method,
            citations=[CitationOut(**c.__dict__) for c in a.citations],
            pages_considered=units,
            latency_ms=round((time.perf_counter() - t0) * 1000, 1),
        )

    @app.post(f"{API}/documents/{{document_id}}/extract")
    def extract(body: ExtractRequest, doc: Annotated[DocumentRecord, Depends(document)], ws: WS) -> ExtractOut:
        """Find each requested field's value by label proximity; missing fields come back with ``value: null``."""
        from formalens.answering.fields import METHOD, FieldSpec
        from formalens.answering.fields import extract as run_extract

        t0 = time.perf_counter()
        tr = TextBaselineRetriever(svc.store, ws)
        tr.build([doc.document_id])
        pages = [(p.page_number, tr.spans(f"{doc.document_id}#p{p.page_number}")) for p in doc.pages]
        specs = [FieldSpec(f.name, f.type, tuple(f.labels)) for f in body.fields]
        return ExtractOut(
            document_id=doc.document_id,
            method=METHOD,
            fields=[
                FieldValueOut(**{k: v for k, v in fv.__dict__.items() if k != "method"})
                for fv in run_extract(specs, pages)
            ],
            latency_ms=round((time.perf_counter() - t0) * 1000, 1),
        )

    # ------------------------------------------------------------ web UI (static, same origin)
    from pathlib import Path

    from fastapi.responses import RedirectResponse
    from fastapi.staticfiles import StaticFiles

    web = Path(__file__).resolve().parent.parent / "web"
    if web.is_dir():

        @app.get("/", include_in_schema=False)
        def root() -> RedirectResponse:
            return RedirectResponse("/ui/")

        @app.middleware("http")
        async def ui_headers(request: Request, call_next):  # type: ignore[no-untyped-def]
            response = await call_next(request)
            if request.url.path.startswith("/ui"):
                # The UI loads nothing from other origins: documents and answers never leave this server.
                response.headers["Content-Security-Policy"] = (
                    "default-src 'self'; img-src 'self' blob: data:; style-src 'self'; script-src 'self'; "
                    "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
                )
                response.headers["X-Content-Type-Options"] = "nosniff"
                response.headers["Referrer-Policy"] = "no-referrer"
            return response

        app.mount("/ui", StaticFiles(directory=web, html=True), name="ui")

    return app
