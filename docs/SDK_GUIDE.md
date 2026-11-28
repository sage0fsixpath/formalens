# Python SDK and CLI

## SDK
```python
from formalens import FormaLens

with FormaLens("http://localhost:8000", api_key=None) as fl:
    ws = fl.create_workspace("Finance")
    up = fl.upload("annual_report.pdf", workspace_id=ws.id)
    res = fl.search("Which division had the largest revenue decline?", workspace_id=ws.id, mode="text", top_k=5)
    for hit in res.hits:
        print(hit.rank, hit.document_id, hit.page_number, hit.modality_scores)
        for ev in hit.evidence:  # real text-layer / OCR boxes, normalised [x0, y0, x1, y1]
            print("   ", ev.text, ev.bbox)
```
- `AsyncFormaLens` has the same calls with `await` (`health`, `create_workspace`, `upload`, `search`).
- Errors raise `FormaLensAPIError` with `.status`, `.code`, `.message` and `.request_id`.
- Retries: transport errors and 429/502/503/504 are retried with exponential backoff (`retries=3`, `backoff=0.5`).
- **Not available yet:** `query` (grounded answers), `compare`, `extract`. They are left out rather than stubbed.

## CLI
```powershell
.\.venv\Scripts\formalens.exe serve --port 8000
```
```powershell
$ws = .\.venv\Scripts\formalens.exe workspace-create Finance
```
```powershell
.\.venv\Scripts\formalens.exe upload report.pdf invoice.png -w $ws
```
```powershell
.\.venv\Scripts\formalens.exe search "Who approves purchases above 5,000 USD?" -w $ws --json
```
```powershell
.\.venv\Scripts\formalens.exe doctor
```
Environment variables: `FORMALENS_URL`, `FORMALENS_API_KEY`, `FORMALENS_WORKSPACE`.
Exit codes: 0 ok, 1 API error, 2 usage error (for example a missing file), 3 server unreachable.
