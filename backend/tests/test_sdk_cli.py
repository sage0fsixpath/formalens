import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from formalens import AsyncFormaLens, FormaLens, FormaLensAPIError
from formalens.api.app import create_app
from formalens.core.config import Settings
from pdf_factory import make_pdf

PDF = make_pdf([[(72, 720, "Maintenance manual")], [(72, 720, "Replace the gearbox lubricant every 500 hours")]])


@pytest.fixture
def app(tmp_path):
    s = Settings(
        storage_dir=tmp_path / "st",
        database_url=f"sqlite:///{(tmp_path / 'db.sqlite').as_posix()}",
        ocr_enabled=False,
        render_dpi_preview=36,
        render_dpi_retrieval=72,
        render_dpi_detail=100,
    )
    return create_app(s)


def test_sync_sdk_end_to_end(app, tmp_path):
    f = tmp_path / "manual.pdf"
    f.write_bytes(PDF)
    fl = FormaLens(client=TestClient(app), retries=0)
    assert fl.health()["status"] == "ok"
    ws = fl.create_workspace("Plant")
    up = fl.upload(f, ws.id)
    assert up.job.status == "succeeded"
    res = fl.search("How often is the gearbox lubricant replaced?", ws.id, top_k=1)
    assert res.hits[0].page_number == 2 and "500 hours" in res.hits[0].evidence[0].text
    assert fl.documents(ws.id)["total"] == 1
    fl.delete(up.document_id, ws.id)
    with pytest.raises(FormaLensAPIError) as e:
        fl.document(up.document_id, ws.id)
    assert e.value.status == 404 and e.value.code == "not_found" and e.value.request_id


def test_sync_sdk_background_submit(app, tmp_path):
    f = tmp_path / "manual.pdf"
    f.write_bytes(PDF)
    fl = FormaLens(client=TestClient(app), retries=0)
    ws = fl.create_workspace("Queue")
    queued = fl.submit(f, ws.id)
    assert queued.status == "queued" and queued.document_id is None
    done = fl.wait_for_job(queued.id, ws.id, timeout=60, poll=0.05)
    assert done.status == "succeeded" and done.document_id
    assert fl.documents(ws.id)["total"] == 1


def test_sdk_retries_on_503():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(503, json={"code": "unavailable", "message": "busy"})
        return httpx.Response(200, json={"status": "ok"})

    fl = FormaLens(client=httpx.Client(base_url="http://x", transport=httpx.MockTransport(handler)), backoff=0)
    assert fl.health() == {"status": "ok"} and calls["n"] == 3


def test_async_sdk(app, tmp_path):
    f = tmp_path / "m.pdf"
    f.write_bytes(PDF)

    async def go():
        transport = httpx.ASGITransport(app=app)
        fl = AsyncFormaLens(client=httpx.AsyncClient(transport=transport, base_url="http://t"), retries=0)
        ws = await fl.create_workspace("A")
        await fl.upload(f, ws.id)
        res = await fl.search("gearbox lubricant", ws.id)
        await fl.aclose()
        return res

    res = asyncio.run(go())
    assert res.hits and res.hits[0].page_number == 2


def test_cli_against_unreachable_server_and_doctor():
    from formalens.cli import app as cli

    r = CliRunner().invoke(cli, ["workspaces", "--url", "http://127.0.0.1:9", "--json"])
    assert r.exit_code == 3
    d = CliRunner().invoke(cli, ["doctor", "--url", "http://127.0.0.1:9"])
    assert d.exit_code == 0 and "pypdfium2" in d.output and "unreachable" in d.output


def test_cli_search_json(app, tmp_path, monkeypatch):
    from formalens import cli

    tc = TestClient(app)
    monkeypatch.setattr(cli, "_client", lambda url, key: FormaLens(client=tc, retries=0))
    runner = CliRunner()
    ws = runner.invoke(cli.app, ["workspace-create", "Ops"]).output.strip()
    f = tmp_path / "m.pdf"
    f.write_bytes(PDF)
    up = runner.invoke(cli.app, ["upload", str(f), "-w", ws, "--json"])
    assert up.exit_code == 0 and json.loads(up.output)[0]["duplicate"] is False
    s = runner.invoke(cli.app, ["search", "gearbox lubricant", "-w", ws, "--json"])
    assert s.exit_code == 0 and json.loads(s.output)["hits"][0]["page_number"] == 2
    missing = runner.invoke(cli.app, ["upload", str(tmp_path / "nope.pdf"), "-w", ws])
    assert missing.exit_code == 2


def test_sdk_query_and_extract(app, tmp_path):
    f = tmp_path / "inv.pdf"
    f.write_bytes(make_pdf([[(72, 700, "Invoice number:"), (300, 700, "INV-77-A"), (72, 650, "Total due 42.00")]]))
    fl = FormaLens(client=TestClient(app), retries=0)
    ws = fl.create_workspace("Extract")
    doc = fl.upload(f, ws.id)
    a = fl.query("total due", ws.id)
    assert a.answer == "Total due 42.00" and a.citations[0].document_id == doc.document_id
    out = fl.extract(doc.document_id, [{"name": "invoice_number", "type": "id"}], ws.id)
    assert out.fields[0].value == "INV-77-A"

    async def run():
        afl = AsyncFormaLens(client=httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t"))
        try:
            q = await afl.query("total due", ws.id)
            e = await afl.extract(doc.document_id, [{"name": "total", "type": "money", "labels": ["total due"]}], ws.id)
            return q, e
        finally:
            await afl.aclose()

    q, e = asyncio.run(run())
    assert q.answer == a.answer and e.fields[0].value == "42.00"


def test_cli_query_and_extract(app, tmp_path, monkeypatch):
    from formalens import cli

    tc = TestClient(app)
    monkeypatch.setattr(cli, "_client", lambda url, key: FormaLens(client=tc, retries=0))
    runner = CliRunner()
    ws = runner.invoke(cli.app, ["workspace-create", "Ops"]).output.strip()
    f = tmp_path / "inv.pdf"
    f.write_bytes(make_pdf([[(72, 700, "Invoice number:"), (300, 700, "INV-77-A"), (72, 650, "Amount due 42.00")]]))
    doc = json.loads(runner.invoke(cli.app, ["upload", str(f), "-w", ws, "--json"]).output)[0]["document_id"]
    q = runner.invoke(cli.app, ["query", "amount due", "-w", ws])
    assert q.exit_code == 0 and "Amount due 42.00" in q.output
    e = runner.invoke(
        cli.app, ["extract", doc, "invoice_number:id", "total:money:amount due|total due", "po", "-w", ws]
    )
    assert e.exit_code == 0, e.output
    assert "invoice_number: INV-77-A" in e.output and "total: 42.00" in e.output and "po: -" in e.output
