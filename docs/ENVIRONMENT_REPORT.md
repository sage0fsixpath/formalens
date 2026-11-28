# Environment Compatibility Report

Generated: 2026-11-28 (inspected live on the development PC; re-run `scripts/inspect_env.ps1` to refresh).

## 1. Detected hardware and OS

| Item | Value | Notes |
|---|---|---|
| OS | Windows 11 Pro 10.0.26300, 64-bit | Native Windows development is the default |
| CPU | AMD Ryzen 5 5500, 6 cores / 12 threads | OK for BM25, small CPU models, tests |
| RAM | 7.9 GB | **Main local constraint.** Cannot hold two multi-GB models at once |
| GPU | NVIDIA GeForce RTX 3050, **6 GB VRAM**, driver 610.88 | CUDA 12.8 works with the installed torch |
| Disk | G: 91.9 GB free (repo drive), E: 430 GB free, C: 97 GB free | Store model weights / datasets on E: if they grow |

## 2. Software

| Tool | Status | Version |
|---|---|---|
| Python | available | 3.14.6 (default), 3.12 also installed |
| Node.js / npm | available | v24.16.0 |
| Git | available | 2.56.1 |
| Docker | **missing** | needed only for Phase 17 |
| WSL2 | present, **no distro installed** | not required so far |
| Tesseract | **missing** | needed for OCR fallback |
| nvidia-smi | available | |
| uv / conda | missing | plain `venv` + `pip` used |
| Internet | available | pypi.org and huggingface.co reachable (HTTP 200) |

### Python packages already present (system site-packages, reused by `.venv`)
torch 2.11.0+cu128, torchvision 0.26.0+cu128, numpy 2.5.3, pillow 12.2.0, pypdfium2 5.14.0,
pymupdf 1.28.2, networkx 3.6.1, scikit-learn 1.9.1, lightgbm 4.7.0, SQLAlchemy 2.0.54, httpx 0.28.1,
huggingface_hub 1.32.0, safetensors 0.8.0, jupyter, nbformat.

### Installed into `.venv` during setup (small, < 100 MB total)
pydantic 2.14.4, pydantic-settings, fastapi 0.165.0, uvicorn, python-multipart, pytest 9.2.0, ruff 0.17.6, mypy.

`.venv` is created with `--system-site-packages` so the 3 GB CUDA torch install is not duplicated.

## 3. Licensing note on installed packages
- **pypdfium2** (Apache-2.0 / BSD-3 for PDFium) is the selected PDF renderer.
- **PyMuPDF is AGPL-3.0.** It is installed on this machine but FormaLens must **not** import it, so the project can stay permissively licensed. A test enforces this (`backend/tests/test_licensing.py`).

## 4. Local inference limits (planning estimates, not measurements)

| Workload | Feasible locally? | Reasoning |
|---|---|---|
| BM25, metrics, graph, controllers (LightGBM) | Yes, CPU | small |
| BGE-M3 dense text embeddings (~568M params) | Yes, slowly | ~2.3 GB fp32 / ~1.1 GB fp16; fits 6 GB VRAM |
| ColQwen2 (~2.2B, Qwen2-VL-2B backbone) inference | Probably, in fp16/bf16 or 4-bit | ~4.5 GB in fp16 is tight on 6 GB VRAM; **needs measurement** |
| Qwen2.5-VL-3B generation | Only 4-bit, small images | ~2–2.5 GB weights in 4-bit plus image activations |
| Qwen2.5-VL-7B generation / fine-tuning | **No** (local) | remote endpoint only (Configuration D) |
| ColQwen2 / small-VLM fine-tuning | 4-bit QLoRA only, must measure | see `docs/LOCAL_TRAINING.md` |
| Retriever + generator together | **No** | use sequential load/unload (Configuration B) |

7.9 GB system RAM is the binding constraint (1.73 GB was free when measured): loading checkpoints goes through CPU RAM, so models must be loaded one at a time with `low_cpu_mem_usage` / safetensors memory mapping.

## 5. GPU work (local only)
Kaggle is not used (user decision, 2026-11-28). Measured GPU facts: compute capability 8.6, native bf16, 5.04 GB VRAM free at idle,
about 11.5 TFLOPS fp16 (rough estimate). Measure again with `python training/scripts/env_check.py`. Training plan and limits: `docs/LOCAL_TRAINING.md`.

## 6. Recommended installation commands

```powershell
python -m venv --system-site-packages .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

Optional, when needed (each asks for approval first because of size):

| Component | Command | Approx. size |
|---|---|---|
| Tesseract OCR | `winget install UB-Mannheim.TesseractOCR` | ~80 MB |
| Retrieval extras (transformers, peft, colpali-engine) | `pip install -e ".[ml]"` | ~500 MB + model weights |
| BGE-M3 weights | downloaded on first use | ~2.3 GB |
| ColQwen2 weights + base Qwen2-VL-2B | downloaded on first use | ~4.5 GB |
| Docker Desktop | `winget install Docker.DockerDesktop` | ~2 GB + WSL2 distro |
| Qdrant (local, no Docker) | binary release from github.com/qdrant/qdrant | ~60 MB |

## 7. Python version decision
The default Python 3.14 already has working CUDA torch. Some ML packages (bitsandbytes, colpali-engine, paddleocr) may not publish 3.14 wheels yet; if one fails to install, use the installed Python 3.12 for an `.venv-ml` environment.
