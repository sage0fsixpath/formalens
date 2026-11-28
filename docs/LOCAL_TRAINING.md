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
| ColQwen2 inference | bf16 weights straight to GPU (`device_map="cuda:0"`, safetensors), about 4.4 GB | must measure with `--model-smoke` |
| ColQwen2 LoRA fine-tuning | **4-bit QLoRA** base (about 1.5 GB) + LoRA r=16, micro-batch 1, gradient checkpointing, reduced image token budget, 1 explicit hard negative | feasibility must be measured; a bf16 LoRA (4.4 GB weights) leaves too little room for activations |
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

## Before the first model run (needs your approval)
| Step | Size |
|---|---|
| `pip install transformers peft accelerate bitsandbytes colpali-engine` | ~500 MB |
| ColQwen2 weights (`vidore/colqwen2-base` + adapter) | ~9 GB on disk |
| Then: `python training/scripts/env_check.py --model-smoke` | measures load time, peak VRAM and RAM, and the MaxSim check |
