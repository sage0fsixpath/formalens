"""Python SDK for the FormaLens REST API (sync and async).

    from formalens import FormaLens
    fl = FormaLens("http://localhost:8000")
    ws = fl.create_workspace("Finance")
    doc = fl.upload("report.pdf", workspace_id=ws.id)
    for hit in fl.search("Which division had the largest revenue decline?", workspace_id=ws.id).hits:
        print(hit.document_id, hit.page_number, [e.bbox for e in hit.evidence])

    ans = fl.query("What is the total due?", workspace_id=ws.id)   # verbatim text + citations, or abstains
    fields = fl.extract(doc.document_id, [{"name": "total", "type": "money"}], workspace_id=ws.id)

Only endpoints that exist on the server are wrapped. ``query`` is extractive (no language model writes the
answer). Generated answers and ``compare`` are not available yet and are deliberately absent rather than stubbed.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import httpx

from formalens.api.schemas import ExtractOut, JobOut, QueryOut, SearchMode, SearchOut, UploadOut, WorkspaceOut

RETRY_STATUS = {429, 502, 503, 504}


class FormaLensAPIError(Exception):
    def __init__(self, status: int, code: str, message: str, request_id: str | None) -> None:
        super().__init__(f"[{status} {code}] {message} (request_id={request_id})")
        self.status, self.code, self.message, self.request_id = status, code, message, request_id


def _raise_for(resp: httpx.Response) -> None:
    if resp.is_success:
        return
    try:
        body = resp.json()
    except ValueError:
        body = {}
    if "code" not in body and "detail" in body:  # FastAPI request-validation errors
        body = {"code": "validation_failed", "message": str(body["detail"])}
    raise FormaLensAPIError(
        resp.status_code,
        body.get("code", "http_error"),
        body.get("message", resp.text[:500]),
        resp.headers.get("X-Request-ID"),
    )


class _Base:
    def __init__(self, api_key: str | None, retries: int, backoff: float) -> None:
        self.api_key, self.retries, self.backoff = api_key, retries, backoff

    def _headers(self, workspace_id: str | None) -> dict[str, str]:
        h = {}
        if self.api_key:
            h["X-API-Key"] = self.api_key
        if workspace_id:
            h["X-Workspace-ID"] = workspace_id
        return h


class FormaLens(_Base):
    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        api_key: str | None = None,
        timeout: float = 120.0,
        retries: int = 3,
        backoff: float = 0.5,
        client: httpx.Client | None = None,
    ) -> None:
        super().__init__(api_key, retries, backoff)
        self._http = client or httpx.Client(base_url=base_url, timeout=timeout)

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> FormaLens:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _request(self, method: str, path: str, workspace_id: str | None = None, **kw: Any) -> httpx.Response:
        for attempt in range(self.retries + 1):
            try:
                resp = self._http.request(method, f"/api/v1{path}", headers=self._headers(workspace_id), **kw)
            except httpx.TransportError:
                if attempt == self.retries:
                    raise
            else:
                if resp.status_code not in RETRY_STATUS or attempt == self.retries:
                    _raise_for(resp)
                    return resp
            time.sleep(self.backoff * 2**attempt)
        raise AssertionError("unreachable")

    # --- endpoints
    def health(self) -> dict:
        return self._request("GET", "/health").json()

    def models(self) -> dict:
        return self._request("GET", "/models").json()

    def create_workspace(self, name: str) -> WorkspaceOut:
        return WorkspaceOut.model_validate(self._request("POST", "/workspaces", json={"name": name}).json())

    def workspaces(self) -> list[WorkspaceOut]:
        return [WorkspaceOut.model_validate(w) for w in self._request("GET", "/workspaces").json()]

    def upload(self, path: str | Path, workspace_id: str) -> UploadOut:
        p = Path(path)
        with p.open("rb") as f:
            r = self._request("POST", "/documents/upload", workspace_id, files={"file": (p.name, f)})
        return UploadOut.model_validate(r.json())

    def documents(self, workspace_id: str, offset: int = 0, limit: int = 50) -> dict:
        return self._request("GET", "/documents", workspace_id, params={"offset": offset, "limit": limit}).json()

    def document(self, document_id: str, workspace_id: str) -> dict:
        return self._request("GET", f"/documents/{document_id}", workspace_id).json()

    def delete(self, document_id: str, workspace_id: str) -> None:
        self._request("DELETE", f"/documents/{document_id}", workspace_id)

    def job(self, job_id: str, workspace_id: str) -> JobOut:
        return JobOut.model_validate(self._request("GET", f"/jobs/{job_id}", workspace_id).json())

    def submit(self, path: str | Path, workspace_id: str) -> JobOut:
        """Queue a file for background ingestion (``?wait=false``); returns the queued job."""
        p = Path(path)
        with p.open("rb") as f:
            r = self._request(
                "POST", "/documents/upload", workspace_id, params={"wait": "false"}, files={"file": (p.name, f)}
            )
        return JobOut.model_validate(r.json())

    def wait_for_job(self, job_id: str, workspace_id: str, timeout: float = 600.0, poll: float = 0.5) -> JobOut:
        """Poll until the job has succeeded or failed; raises ``TimeoutError`` otherwise."""
        deadline = time.monotonic() + timeout
        while True:
            j = self.job(job_id, workspace_id)
            if j.status in ("succeeded", "failed", "cancelled"):
                return j
            if time.monotonic() >= deadline:
                raise TimeoutError(f"job {job_id} still {j.status} after {timeout} s")
            time.sleep(poll)

    def search(
        self,
        query: str,
        workspace_id: str,
        mode: str | SearchMode = "text",
        top_k: int = 10,
        document_ids: list[str] | None = None,
    ) -> SearchOut:
        body: Mapping[str, Any] = {"query": query, "mode": str(mode), "top_k": top_k, "document_ids": document_ids}
        return SearchOut.model_validate(self._request("POST", "/search", workspace_id, json=body).json())

    def query(
        self,
        query: str,
        workspace_id: str,
        mode: str | SearchMode = "text",
        top_k: int = 5,
        min_coverage: float = 0.5,
        document_ids: list[str] | None = None,
    ) -> QueryOut:
        """Extractive answer: verbatim document text with page/box citations, or ``abstained=True``."""
        body = {
            "query": query,
            "mode": str(mode),
            "top_k": top_k,
            "min_coverage": min_coverage,
            "document_ids": document_ids,
        }
        return QueryOut.model_validate(self._request("POST", "/query", workspace_id, json=body).json())

    def extract(self, document_id: str, fields: list[Mapping[str, Any]], workspace_id: str) -> ExtractOut:
        """Field values by label proximity. ``fields``: ``[{"name": ..., "type": "text|date|money|number|id",
        "labels": [...]}]``; fields not found come back with ``value=None``."""
        r = self._request("POST", f"/documents/{document_id}/extract", workspace_id, json={"fields": list(fields)})
        return ExtractOut.model_validate(r.json())


class AsyncFormaLens(_Base):
    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        api_key: str | None = None,
        timeout: float = 120.0,
        retries: int = 3,
        backoff: float = 0.5,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(api_key, retries, backoff)
        self._http = client or httpx.AsyncClient(base_url=base_url, timeout=timeout)

    async def aclose(self) -> None:
        await self._http.aclose()

    async def _request(self, method: str, path: str, workspace_id: str | None = None, **kw: Any) -> httpx.Response:
        import asyncio

        for attempt in range(self.retries + 1):
            try:
                resp = await self._http.request(method, f"/api/v1{path}", headers=self._headers(workspace_id), **kw)
            except httpx.TransportError:
                if attempt == self.retries:
                    raise
            else:
                if resp.status_code not in RETRY_STATUS or attempt == self.retries:
                    _raise_for(resp)
                    return resp
            await asyncio.sleep(self.backoff * 2**attempt)
        raise AssertionError("unreachable")

    async def health(self) -> dict:
        return (await self._request("GET", "/health")).json()

    async def create_workspace(self, name: str) -> WorkspaceOut:
        return WorkspaceOut.model_validate((await self._request("POST", "/workspaces", json={"name": name})).json())

    async def upload(self, path: str | Path, workspace_id: str) -> UploadOut:
        p = Path(path)
        r = await self._request("POST", "/documents/upload", workspace_id, files={"file": (p.name, p.read_bytes())})
        return UploadOut.model_validate(r.json())

    async def submit(self, path: str | Path, workspace_id: str) -> JobOut:
        p = Path(path)
        r = await self._request(
            "POST",
            "/documents/upload",
            workspace_id,
            params={"wait": "false"},
            files={"file": (p.name, p.read_bytes())},
        )
        return JobOut.model_validate(r.json())

    async def job(self, job_id: str, workspace_id: str) -> JobOut:
        return JobOut.model_validate((await self._request("GET", f"/jobs/{job_id}", workspace_id)).json())

    async def search(self, query: str, workspace_id: str, mode: str = "text", top_k: int = 10) -> SearchOut:
        body = {"query": query, "mode": mode, "top_k": top_k}
        return SearchOut.model_validate((await self._request("POST", "/search", workspace_id, json=body)).json())

    async def query(self, query: str, workspace_id: str, mode: str = "text", top_k: int = 5) -> QueryOut:
        body = {"query": query, "mode": mode, "top_k": top_k}
        return QueryOut.model_validate((await self._request("POST", "/query", workspace_id, json=body)).json())

    async def extract(self, document_id: str, fields: list[Mapping[str, Any]], workspace_id: str) -> ExtractOut:
        r = await self._request(
            "POST", f"/documents/{document_id}/extract", workspace_id, json={"fields": list(fields)}
        )
        return ExtractOut.model_validate(r.json())
