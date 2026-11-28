"""Local GPU/environment check for FormaLens training and inference.

Records GPU, VRAM, precision support, RAM, disk and library versions, runs an fp16 matmul, and optionally
runs a real ColQwen2 smoke test (load -> embed one image and two queries -> compare library scores with an
independent MaxSim -> peak VRAM / RAM). Writes experiments/env/env_report.json.

    python training/scripts/env_check.py                 # hardware + libraries only
    python training/scripts/env_check.py --model-smoke   # also loads ColQwen2 (~9 GB download on first run)
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
import time
import traceback
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKGS = (
    "torch",
    "transformers",
    "peft",
    "accelerate",
    "bitsandbytes",
    "colpali-engine",
    "numpy",
    "pillow",
    "pypdfium2",
    "lightgbm",
    "networkx",
    "scikit-learn",
)


def _rss_gb() -> float | None:
    try:
        import psutil

        return round(psutil.Process().memory_info().rss / 1024**3, 2)
    except ImportError:
        return None


def system_info(report: dict) -> None:
    report["python"] = sys.version
    report["platform"] = platform.platform()
    report["processor"] = platform.processor()
    try:
        import psutil

        vm = psutil.virtual_memory()
        report["ram_gb"] = {"total": round(vm.total / 1024**3, 2), "available": round(vm.available / 1024**3, 2)}
    except ImportError:
        report["ram_gb"] = None
    report["disk_free_gb"] = round(shutil.disk_usage(ROOT).free / 1e9, 1)
    vers: dict[str, str | None] = {}
    for p in PKGS:
        try:
            vers[p] = version(p)
        except PackageNotFoundError:
            vers[p] = None
    report["versions"] = vers


def gpu_info(report: dict) -> None:
    import torch

    report["cuda_available"] = torch.cuda.is_available()
    report["torch_cuda"] = torch.version.cuda
    report["gpus"] = []
    if not torch.cuda.is_available():
        return
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        report["gpus"].append(
            {
                "index": i,
                "name": p.name,
                "vram_gb": round(p.total_memory / 1024**3, 2),
                "capability": f"{p.major}.{p.minor}",
            }
        )
    free, total = torch.cuda.mem_get_info(0)
    report["vram_free_gb"] = round(free / 1024**3, 2)
    native_bf16 = torch.cuda.get_device_capability(0)[0] >= 8
    report["bf16_supported"] = bool(torch.cuda.is_bf16_supported() and native_bf16)
    report["recommended_dtype"] = "bfloat16" if report["bf16_supported"] else "float16"
    x = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
    (x @ x).sum().item()  # warm-up
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(10):
        x @ x
    torch.cuda.synchronize()
    report["fp16_matmul_2048_ms"] = round((time.perf_counter() - t) * 100, 3)
    report["fp16_tflops_est"] = round(10 * 2 * 2048**3 / (time.perf_counter() - t) / 1e12, 2)


def model_smoke(report: dict, model_id: str) -> None:
    import torch
    from colpali_engine.models import ColQwen2, ColQwen2Processor
    from PIL import Image, ImageDraw

    dtype = getattr(torch, report.get("recommended_dtype", "float16"))
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    model = ColQwen2.from_pretrained(model_id, torch_dtype=dtype, device_map="cuda:0", low_cpu_mem_usage=True).eval()
    processor = ColQwen2Processor.from_pretrained(model_id)
    report["model_load_s"] = round(time.time() - t0, 1)
    report["rss_after_load_gb"] = _rss_gb()

    img = Image.new("RGB", (850, 1100), "white")
    d = ImageDraw.Draw(img)
    lines = ["INVOICE INV-2025-0042", "Bill to: Example Corp", "Total due: 1,250.00 USD", "Payment terms: Net 30"]
    for i, line in enumerate(lines):
        d.text((60, 80 + 50 * i), line, fill="black")
    queries = ["What is the total due on invoice INV-2025-0042?", "Wind turbine gearbox lubrication schedule"]
    with torch.no_grad():
        bi = processor.process_images([img]).to(model.device)
        de = model(**bi)
        bq = processor.process_queries(queries).to(model.device)
        qe = model(**bq)
    lib = processor.score_multi_vector(list(qe), list(de)).float().cpu()

    def maxsim(q, dd):  # S = sum_i max_j <q_i, d_j>
        return (q.float() @ dd.float().T).max(dim=1).values.sum().item()

    dmask = bi["attention_mask"][0].bool()
    ref = [maxsim(qe[i][bq["attention_mask"][i].bool()], de[0][dmask]) for i in range(len(queries))]
    report["smoke"] = {
        "image_input_tokens": int(bi["input_ids"].shape[1]),
        "doc_embedding_shape": list(de.shape),
        "query_embedding_shape": list(qe.shape),
        "library_scores": lib[:, 0].tolist(),
        "reference_maxsim_masked": ref,
        "relevant_scores_higher": bool(lib[0, 0] > lib[1, 0]),
    }
    report["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
    del model
    torch.cuda.empty_cache()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-smoke", action="store_true")
    ap.add_argument("--model-id", default="vidore/colqwen2-v1.0")
    ap.add_argument("--out", type=Path, default=ROOT / "experiments" / "env" / "env_report.json")
    args = ap.parse_args()

    report: dict = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "errors": []}
    stages = [("system", lambda: system_info(report)), ("gpu", lambda: gpu_info(report))]
    if args.model_smoke:
        stages.append(("colqwen2_smoke", lambda: model_smoke(report, args.model_id)))
    for name, fn in stages:
        try:
            fn()
        except Exception as e:  # record and continue: the report must always be written
            report["errors"].append(
                {"stage": name, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-2000:]}
            )
    report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    report["status"] = "ok" if not report["errors"] else "completed_with_errors"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), "utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "versions"}, indent=1))
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
