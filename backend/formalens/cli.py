"""FormaLens command-line interface (Typer). Talks to a running server through the SDK.

    formalens serve --port 8000
    formalens workspace-create Finance
    formalens upload report.pdf --workspace <id>
    formalens search "Who approves purchases above 5,000 USD?" --workspace <id> --json
    formalens query "What is the total due?" --workspace <id>
    formalens extract <document_id> invoice_number:id total:money:"total due" --workspace <id>
    formalens doctor

Exit codes: 0 ok, 1 API error, 2 usage error, 3 server unreachable.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(add_completion=False, help="FormaLens multimodal document intelligence CLI")

Url = Annotated[str, typer.Option("--url", envvar="FORMALENS_URL", help="server base URL")]
Key = Annotated[str | None, typer.Option("--api-key", envvar="FORMALENS_API_KEY")]
Ws = Annotated[str, typer.Option("--workspace", "-w", envvar="FORMALENS_WORKSPACE", help="workspace id")]
AsJson = Annotated[bool, typer.Option("--json", help="machine-readable output")]


def _client(url: str, key: str | None):  # type: ignore[no-untyped-def]
    from formalens.client import FormaLens

    return FormaLens(url, api_key=key, retries=1)


def _run(fn):  # type: ignore[no-untyped-def]
    import httpx

    from formalens.client import FormaLensAPIError

    try:
        return fn()
    except FormaLensAPIError as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(1) from e
    except httpx.TransportError as e:
        typer.echo(f"error: server unreachable ({e})", err=True)
        raise typer.Exit(3) from e


def _out(obj: object, as_json: bool, text: str) -> None:
    if as_json:
        if hasattr(obj, "model_dump"):
            obj = obj.model_dump(mode="json")
        typer.echo(json.dumps(obj, indent=2, default=str))
    else:
        typer.echo(text)


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Run the API server (uvicorn)."""
    import uvicorn

    uvicorn.run("formalens.api.app:create_app", factory=True, host=host, port=port)


@app.command("workspace-create")
def workspace_create(name: str, url: Url = "http://localhost:8000", api_key: Key = None, as_json: AsJson = False):
    w = _run(lambda: _client(url, api_key).create_workspace(name))
    _out(w, as_json, w.id)


@app.command()
def workspaces(url: Url = "http://localhost:8000", api_key: Key = None, as_json: AsJson = False) -> None:
    ws = _run(lambda: _client(url, api_key).workspaces())
    _out([w.model_dump(mode="json") for w in ws], as_json, "\n".join(f"{w.id}  {w.name}" for w in ws))


@app.command()
def upload(
    files: list[Path], workspace: Ws, url: Url = "http://localhost:8000", api_key: Key = None, as_json: AsJson = False
) -> None:
    """Upload and ingest one or more files."""
    c = _client(url, api_key)
    results = []
    for f in files:
        if not f.is_file():
            typer.echo(f"error: no such file {f}", err=True)
            raise typer.Exit(2)
        r = _run(lambda f=f: c.upload(f, workspace))
        results.append({"file": str(f), "document_id": r.document_id, "duplicate": r.duplicate})
        if not as_json:
            typer.echo(f"{f}: {r.document_id}{' (duplicate)' if r.duplicate else ''}")
    if as_json:
        typer.echo(json.dumps(results, indent=2))


@app.command()
def documents(workspace: Ws, url: Url = "http://localhost:8000", api_key: Key = None, as_json: AsJson = False):
    d = _run(lambda: _client(url, api_key).documents(workspace))
    _out(
        d,
        as_json,
        "\n".join(f"{x['document_id']}  {x['status']:<9} {x['page_count']:>4}p  {x['filename']}" for x in d["items"]),
    )


@app.command()
def search(
    query: str,
    workspace: Ws,
    mode: str = "text",
    top_k: int = 5,
    url: Url = "http://localhost:8000",
    api_key: Key = None,
    as_json: AsJson = False,
) -> None:
    res = _run(lambda: _client(url, api_key).search(query, workspace, mode=mode, top_k=top_k))
    lines = [
        f"[{h.rank}] {h.document_id} p{h.page_number} score={h.score:.4f} "
        + (f"| {h.evidence[0].text}" if h.evidence else "")
        for h in res.hits
    ]
    _out(res, as_json, "\n".join(lines) or "no results")


@app.command()
def query(
    question: str,
    workspace: Ws,
    mode: str = "text",
    top_k: int = 5,
    url: Url = "http://localhost:8000",
    api_key: Key = None,
    as_json: AsJson = False,
) -> None:
    """Extractive answer (verbatim document text with citations), or an abstention."""
    res = _run(lambda: _client(url, api_key).query(question, workspace, mode=mode, top_k=top_k))
    if res.abstained:
        text = "no supported answer found"
    else:
        c = res.citations[0]
        text = f"{res.answer}\n  [{c.document_id} p{c.page_number} confidence={res.confidence:.2f}]"
    _out(res, as_json, text)


@app.command()
def extract(
    document_id: str,
    fields: Annotated[list[str], typer.Argument(help="name[:type[:label1|label2]]; type = text|date|money|number|id")],
    workspace: Ws,
    url: Url = "http://localhost:8000",
    api_key: Key = None,
    as_json: AsJson = False,
) -> None:
    """Field values by label proximity; fields that are not found print as '-'."""
    specs = []
    for f in fields:
        name, _, rest = f.partition(":")
        ftype, _, labels = rest.partition(":")
        specs.append({"name": name, "type": ftype or "text", "labels": [x for x in labels.split("|") if x]})
    res = _run(lambda: _client(url, api_key).extract(document_id, specs, workspace))
    lines = [
        f"{v.name}: {v.value if v.value is not None else '-'}" + (f"  (p{v.page_number})" if v.page_number else "")
        for v in res.fields
    ]
    _out(res, as_json, "\n".join(lines))


@app.command()
def models(url: Url = "http://localhost:8000", api_key: Key = None) -> None:
    typer.echo(json.dumps(_run(lambda: _client(url, api_key).models()), indent=2))


@app.command()
def doctor(url: Url = "http://localhost:8000") -> None:
    """Check the local environment and (if running) the server."""
    import importlib.util

    checks = {"python": sys.version.split()[0]}
    for mod in ("pypdfium2", "torch", "colpali_engine", "rapidocr", "fastapi"):
        checks[mod] = "ok" if importlib.util.find_spec(mod) else "missing"
    try:
        import torch

        checks["cuda"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "not available"
    except ImportError:
        checks["cuda"] = "torch missing"
    checks["HF_HOME"] = os.environ.get("HF_HOME", "(default)")
    try:
        checks["server"] = _client(url, None).health()["status"]
    except Exception as e:  # noqa: BLE001 - doctor reports, never crashes
        checks["server"] = f"unreachable ({type(e).__name__})"
    for k, v in checks.items():
        typer.echo(f"{k:<16} {v}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
