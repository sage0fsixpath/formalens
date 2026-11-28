# Initial model compatibility check

Checked 2026-11-28 through the Hugging Face Hub API (`model_info`) and by reading the checkpoint LICENSE files.
Sizes are the sum of `.safetensors`/`.bin` files in the repository. **Memory figures are not measured yet.**

| Checkpoint | Role | License (as published) | Weights in repo | Base model | Notes |
|---|---|---|---|---|---|
| `vidore/colqwen2-v1.0` | visual retriever (LoRA adapter) | Apache-2.0 | 0.07 GB adapter | `vidore/colqwen2-base` (8.84 GB) → Qwen2-VL-2B-Instruct | **Selected primary retriever.** Whole chain is Apache-2.0 |
| `vidore/colqwen2.5-v0.2` | visual retriever (adapter) | MIT (adapter) | 0.24 GB | `vidore/colqwen2.5-base` → **Qwen2.5-VL-3B-Instruct** | Base LLM is under the **Qwen Research License** (non-commercial). Adapter license does not remove the base restriction. Research comparison only |
| `vidore/colpali-v1.3` | baseline retriever | MIT (adapter) | 0.08 GB | PaliGemma-3B | PaliGemma is under the Gemma terms; baseline only, not shipped |
| `vidore/colSmol-256M` | lightweight retriever fallback | MIT | 0.04 GB adapter | ColSmolVLM-256M (SmolVLM, Apache-2.0) | **Candidate CPU fallback**; check quality |
| `Qwen/Qwen2.5-VL-7B-Instruct` | generator | Apache-2.0 | 16.58 GB | — | Not runnable or trainable on the local 6 GB GPU; remote endpoint only |
| `Qwen/Qwen2.5-VL-3B-Instruct` | generator fallback in the brief | **Qwen Research License** (`license_name: qwen-research`) | 7.51 GB | — | **Non-commercial.** Can be used for research experiments, not as a shipped default |
| `Qwen/Qwen2-VL-2B-Instruct` | permissive lightweight generator | Apache-2.0 | 4.42 GB | — | **Proposed replacement** for the 3B fallback |
| `BAAI/bge-m3` | dense text retriever | MIT | 2.27 GB | — | Selected |

## Decisions (provisional, pending Phase 2 review of newer models)
1. **Primary visual retriever: ColQwen2-v1.0.** Permissive end to end and small (2B backbone); the only realistic option for 4-bit QLoRA and inference on the local 6 GB RTX 3050 (no Kaggle).
2. ColQwen2.5 is evaluated as a **research baseline only** because of its base-model license.
3. Generators: Qwen2.5-VL-7B (Apache-2.0) only through a user-configured remote endpoint, and its fine-tuning is BLOCKED locally; **Qwen2-VL-2B-Instruct** as the permissive local fallback instead of Qwen2.5-VL-3B. This departs from the brief because of the license; Qwen2.5-VL-3B stays available as an opt-in research configuration.
4. Newer families (for example Qwen3-VL, InternVL3.x, newer ViDoRe-leaderboard retrievers) **were not assessed in this session.** Phase 2 must check their licenses, sizes and ViDoRe scores before these choices are final.

## Not yet verified
- Real VRAM use of ColQwen2 inference in fp16 and 4-bit on the RTX 3050 6 GB.
- Whether `colpali-engine`, `bitsandbytes` and `transformers` install cleanly on Python 3.14 (fallback: Python 3.12 venv).
- Qdrant multivector MaxSim support in the current Qdrant release.
