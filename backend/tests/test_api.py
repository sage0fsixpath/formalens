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
