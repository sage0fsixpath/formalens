# Local GPU training and inference

**Decision (2026-11-28, user):** Kaggle is not used. All GPU work runs on this PC.

## Measured hardware (`python training/scripts/env_check.py` → `experiments/env/env_report.json`)
| Item | Measured |
|---|---|
| GPU | NVIDIA GeForce RTX 3050, 6.0 GB VRAM, compute capability 8.6 (Ampere) |
| Free VRAM at idle | 5.04 GB (the desktop uses about 1 GB) |
| Precision | **bf16 supported natively**; fp16 also available |
| fp16 matmul throughput | about 11.5 TFLOPS (2048² matmul, rough estimate) |
| System RAM | 7.9 GB total, **only 1.73 GB available** when measured |

## What this means

| Workload | Local plan | Status |
|---|---|---|
| ColQwen2 inference | bf16 weights straight to GPU (`device_map="cuda:0"`, safetensors) | **measured: peak 4.60 GB VRAM** (one 850×1100 page = 755 visual tokens + 2 queries); process RAM 0.55 GB after load; library score = independent MaxSim (21.0 vs 21.04, bf16 rounding) |
| ColQwen2 LoRA fine-tuning | **4-bit QLoRA** base + LoRA r=16, micro-batch 1, gradient checkpointing, reduced image token budget, 1 explicit hard negative | bf16 LoRA ruled out: inference alone peaks at 4.6 of 5.0 GB free. QLoRA memory still to be measured |
| BGE-M3 dense embeddings | fp16 on GPU, sequential with the retriever | feasible |
| Qwen2-VL-2B generation | 4-bit or bf16, one image at a time | feasible after unloading the retriever |
| Qwen2.5-VL-7B fine-tuning | **BLOCKED** on 6 GB VRAM / 7.9 GB RAM | use Qwen2-VL-2B; 7B only through a user-configured remote endpoint |
| Large benchmark runs | run overnight in resumable chunks, with embeddings cached to disk | — |

## Rules for local runs
- One model in GPU memory at a time. Unload it (`del model; torch.cuda.empty_cache()`) before loading the next.
- Close browsers and other large apps before loading models. With about 1.7 GB of free RAM, checkpoint loading
  can swap heavily or fail. `low_cpu_mem_usage=True` and safetensors memory mapping are mandatory.
- Every training script saves resumable checkpoints (adapter, optimizer, scheduler, RNG state, data cursor)
  so runs can stop and continue.
- Store model weights on E: (430 GB free) by setting `HF_HOME=E:\hf-cache` before the first download.

## Installed stack (2026-11-28, Python 3.14.6)
transformers 5.24.1, peft 0.20.0, accelerate 1.16.0, bitsandbytes 0.50.2, colpali-engine 0.3.18, rapidocr 3.10.0, onnxruntime 1.32.0.
ColQwen2 weights: about 8.3 GB in `E:\hf-cache`. Set `HF_HOME=E:\hf-cache` (and `HF_HUB_OFFLINE=1` once downloaded).

```powershell
$env:HF_HOME='E:\hf-cache'; .\.venv\Scripts\python.exe training/scripts/env_check.py --model-smoke
```
The first run took 810 s, mostly downloading. Loading from the local cache in the real-model test took under 2 minutes.
