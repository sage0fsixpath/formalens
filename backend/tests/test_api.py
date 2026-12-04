import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from formalens.api.app import create_app
from formalens.core.config import Settings
from pdf_factory import make_pdf

API = "/api/v1"


@pytest.fixture
def api_settings(tmp_path):
    return Settings(
        storage_dir=tmp_path / "storage",
        database_url=f"sqlite:///{(tmp_path / 'db.sqlite').as_posix()}",
        max_upload_mb=2,
        render_dpi_preview=36,
        render_dpi_retrieval=72,
        render_dpi_detail=100,
        ocr_enabled=False,
    )


@pytest.fixture
def client(api_settings):
    return TestClient(create_app(api_settings))


def _ws(client, name="Finance"):
    r = client.post(f"{API}/workspaces", json={"name": name})
    assert r.status_code == 201
    return r.json()["id"]


def _upload(client, ws, data, name="doc.pdf"):
    return client.post(f"{API}/documents/upload", headers={"X-Workspace-ID": ws}, files={"file": (name, data)})


POLICY = make_pdf([[(72, 720, "Travel policy")], [(72, 720, "Purchases above 5,000 USD require CFO approval")]])


def test_health_and_models(client):
    assert client.get(f"{API}/health").json()["status"] == "ok"
    assert client.get(f"{API}/readiness").json()["status"] == "ready"
    m = client.get(f"{API}/models").json()
    assert m["generation"]["id"] is None and m["visual_retrieval"]["enabled"] is False


def test_upload_list_pages_regions_search_delete(client):
    ws = _ws(client)
    h = {"X-Workspace-ID": ws}
    r = _upload(client, ws, POLICY, "policy.pdf")
    assert r.status_code == 201, r.text
    body = r.json()
    doc = body["document_id"]
    assert body["job"]["status"] == "succeeded" and not body["duplicate"]
    assert _upload(client, ws, POLICY, "again.pdf").json()["duplicate"] is True

    listing = client.get(f"{API}/documents", headers=h).json()
    assert listing["total"] == 1 and listing["items"][0]["filename"] == "policy.pdf"
    assert client.get(f"{API}/documents/{doc}/status", headers=h).json()["page_count"] == 2
    assert len(client.get(f"{API}/documents/{doc}/pages", headers=h).json()) == 2
    img = client.get(f"{API}/documents/{doc}/pages/2/image?size=preview", headers=h)
    assert img.status_code == 200 and img.headers["content-type"] == "image/png"
    assert client.get(f"{API}/documents/{doc}/pages/2/image?size=../x", headers=h).status_code == 422
    assert client.get(f"{API}/documents/{doc}/regions", headers=h).json()
    graph = client.get(f"{API}/graphs/{doc}", headers=h).json()
    assert any(n["id"] == f"doc:{doc}" for n in graph["nodes"]) and graph["edges"]

    res = client.post(f"{API}/search", headers=h, json={"query": "Who must approve large purchases?", "top_k": 3})
    hits = res.json()["hits"]
    assert hits[0]["document_id"] == doc and hits[0]["page_number"] == 2
    assert "CFO" in hits[0]["evidence"][0]["text"] and res.json()["modalities_used"] == ["text_bm25"]
    hist = client.get(f"{API}/history", headers=h).json()
    assert hist[0]["result_units"][0] == f"{doc}#p2"

    job_id = body["job"]["id"]
    assert client.get(f"{API}/jobs/{job_id}", headers=h).json()["document_id"] == doc

    assert client.delete(f"{API}/documents/{doc}", headers=h).status_code == 204
    assert client.get(f"{API}/documents/{doc}", headers=h).status_code == 404
    assert client.post(f"{API}/search", headers=h, json={"query": "CFO approval"}).json()["hits"] == []


def test_workspace_isolation(client):
    a, b = _ws(client, "A"), _ws(client, "B")
    doc = _upload(client, a, POLICY).json()["document_id"]
    hb = {"X-Workspace-ID": b}
    assert client.get(f"{API}/documents/{doc}", headers=hb).status_code == 404
    assert client.get(f"{API}/documents/{doc}/pages/1/image", headers=hb).status_code == 404
    assert client.post(f"{API}/search", headers=hb, json={"query": "CFO approval"}).json()["hits"] == []
    job = client.get(f"{API}/documents", headers={"X-Workspace-ID": a}).json()
    assert job["total"] == 1
    assert client.delete(f"{API}/documents/{doc}", headers=hb).status_code == 404


def test_structured_errors(client):
    ws = _ws(client)
    r = _upload(client, ws, b"<script>alert(1)</script>", "x.pdf")
    assert r.status_code == 415 and r.json()["code"] == "unsupported_file_type"
    assert r.json()["request_id"] == r.headers["X-Request-ID"]
    big = io.BytesIO()
    Image.effect_noise((1500, 1500), 64).convert("RGB").save(big, "PNG")  # > 2 MB, incompressible
    assert _upload(client, ws, big.getvalue(), "big.png").status_code == 413
    assert client.get(f"{API}/documents", headers={"X-Workspace-ID": "nope"}).status_code == 404
    assert client.get(f"{API}/documents/..%2F..%2Fetc", headers={"X-Workspace-ID": ws}).status_code in (404, 422)
    assert client.get(f"{API}/documents/bad.id", headers={"X-Workspace-ID": ws}).status_code == 422
    r = client.post(f"{API}/search", headers={"X-Workspace-ID": ws}, json={"query": "x", "mode": "visual"})
    assert r.status_code == 422 and "visual retrieval is disabled" in r.json()["message"]
    # Never served: unknown document (404) or invalid size (422), whichever check runs first.
    assert client.get(
        f"{API}/documents/0123abcd/pages/1/image?size=../x", headers={"X-Workspace-ID": ws}
    ).status_code in (404, 422)


def test_api_key_and_rate_limit(api_settings):
    api_settings.api_key = "test-key"
    api_settings.rate_limit_per_minute = 3
    c = TestClient(create_app(api_settings))
    assert c.get(f"{API}/health").status_code == 200  # health is open
    assert c.get(f"{API}/workspaces").status_code == 401
    h = {"X-API-Key": "test-key"}
    codes = [c.get(f"{API}/workspaces", headers=h).status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]


def _wait_job(client, ws, job_id, timeout=30.0):
    import time

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        j = client.get(f"{API}/jobs/{job_id}", headers={"X-Workspace-ID": ws}).json()
        if j["status"] in ("succeeded", "failed"):
            return j
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} still {j['status']}")


def test_background_upload_succeeds_and_fails_cleanly(client):
    ws = _ws(client)
    h = {"X-Workspace-ID": ws}
    r = client.post(f"{API}/documents/upload?wait=false", headers=h, files={"file": ("p.pdf", POLICY)})
    assert r.status_code == 202, r.text
    assert r.json()["status"] == "queued" and r.json()["document_id"] is None
    done = _wait_job(client, ws, r.json()["id"])
    assert done["status"] == "succeeded" and done["finished_at"]
    assert done["document_id"] in {d["document_id"] for d in client.get(f"{API}/documents", headers=h).json()["items"]}
    # A file that fails validation inside the worker is recorded as a failed job, not lost.
    bad = client.post(f"{API}/documents/upload?wait=false", headers=h, files={"file": ("x.pdf", b"not a pdf")})
    assert bad.status_code == 202
    failed = _wait_job(client, ws, bad.json()["id"])
    assert failed["status"] == "failed" and failed["error"].startswith("unsupported_file_type:")


def test_restart_marks_unfinished_jobs_failed(api_settings):
    from formalens.database.models import Job, make_engine, make_session_factory

    c1 = TestClient(create_app(api_settings))
    ws = _ws(c1)
    sessions = make_session_factory(make_engine(api_settings.database_url))
    with sessions() as s:
        s.add(Job(id="stalejob", workspace_id=ws, kind="ingest", status="running"))
        s.commit()
    c2 = TestClient(create_app(api_settings))  # simulated restart
    j = c2.get(f"{API}/jobs/stalejob", headers={"X-Workspace-ID": ws}).json()
    assert j["status"] == "failed" and j["error"].startswith("interrupted")


INVOICE_PDF = make_pdf(
    [
        [(72, 740, "ACME Supplies Ltd"), (72, 700, "Invoice number:"), (300, 700, "INV-2025-0042")],
        [(72, 700, "Issue date: 2025-03-14"), (72, 400, "Total due"), (420, 400, "USD 1,234.50")],
    ]
)


def test_query_and_extract_are_extractive_with_citations(client):
    ws = _ws(client)
    h = {"X-Workspace-ID": ws}
    doc = _upload(client, ws, INVOICE_PDF, "inv.pdf").json()["document_id"]
    _upload(client, ws, POLICY, "policy.pdf")

    q = client.post(f"{API}/query", headers=h, json={"query": "What is the total due?"}).json()
    assert q["answer"] == "Total due USD 1,234.50" and not q["abstained"] and q["generated"] is False
    c = q["citations"][0]
    assert (c["document_id"], c["page_number"], c["source"]) == (doc, 2, "embedded_pdf_text")
    assert f"{doc}#p2" in q["pages_considered"]
    none = client.post(f"{API}/query", headers=h, json={"query": "Who signed the lease agreement?"}).json()
    assert none["abstained"] and none["answer"] is None
    assert client.get(f"{API}/history", headers=h).json()[0]["mode"] == "query:text"

    body = {
        "fields": [
            {"name": "invoice_number", "type": "id"},
            {"name": "issue_date", "type": "date"},
            {"name": "total", "type": "money", "labels": ["total due"]},
            {"name": "po_number", "type": "id"},
        ]
    }
    r = client.post(f"{API}/documents/{doc}/extract", headers=h, json=body)
    assert r.status_code == 200, r.text
    got = {f["name"]: f for f in r.json()["fields"]}
    assert got["invoice_number"]["value"] == "INV-2025-0042" and got["invoice_number"]["page_number"] == 1
    assert got["issue_date"]["value"] == "2025-03-14" and got["total"]["value"] == "USD 1,234.50"
    assert got["po_number"]["value"] is None
    assert r.json()["method"] == "rule:label-proximity"
    bad = client.post(f"{API}/documents/{doc}/extract", headers=h, json={"fields": [{"name": "x", "type": "colour"}]})
    assert bad.status_code == 422
    assert client.post(f"{API}/documents/{doc}/extract", headers=h, json={"fields": []}).status_code == 422


def test_web_ui_and_page_text(client):
    root = client.get("/", follow_redirects=False)
    assert root.status_code in (302, 307) and root.headers["location"] == "/ui/"
    ui = client.get("/ui/")
    assert ui.status_code == 200 and "FormaLens" in ui.text
    csp = ui.headers["content-security-policy"]
    assert "default-src 'self'" in csp and "frame-ancestors 'none'" in csp
    assert client.get("/ui/app.js").status_code == 200 and client.get("/ui/app.css").status_code == 200

    ws = _ws(client)
    h = {"X-Workspace-ID": ws}
    doc = _upload(client, ws, INVOICE_PDF, "inv.pdf").json()["document_id"]
    lines = client.get(f"{API}/documents/{doc}/pages/1/text", headers=h).json()
    assert any(s["text"] == "INV-2025-0042" for s in lines)
    assert all(len(s["bbox"]) == 4 and s["source"] == "embedded_pdf_text" for s in lines)
    assert client.get(f"{API}/documents/{doc}/pages/9/text", headers=h).status_code == 404


def test_document_summary_endpoint(client):
    ws = _ws(client)
    h = {"X-Workspace-ID": ws}
    doc = _upload(client, ws, INVOICE_PDF, "inv.pdf").json()["document_id"]
    s = client.get(f"{API}/documents/{doc}/summary", headers=h).json()
    assert s["kind"] == "invoice" and s["generated"] is False and s["method"].startswith("extractive")
    facts = {f["name"]: f["value"] for f in s["facts"]}
    assert facts["invoice_number"] == "INV-2025-0042" and facts["total"] == "USD 1,234.50"
    assert s["stats"]["pages"] == 2 and all(f["page_number"] for f in s["facts"])
