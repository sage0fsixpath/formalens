"""Local QLoRA fine-tuning of ColQwen2 with verified counterfactual hard negatives (FormaLens-HardNegatives).

    python training/scripts/train_colqwen_qlora.py --data datasets/generated/<dir> --out checkpoints/run1 \
        --negatives counterfactual --max-steps 200

Design for a 6 GB GPU (RTX 3050): 4-bit NF4 base (bitsandbytes), bf16 compute, gradient checkpointing,
micro-batch of B queries, each with its positive page and one verified negative; gradient accumulation.
Resumable: adapter + optimizer + scheduler + RNG + data cursor saved every ``--save-every`` optimizer steps.

Negative strategies (see ``training/negatives.py``):
  counterfactual – one verified FormaLens negative per query (sampled), optionally limited by ``--edits``
  random         – a random page from another document group
  mixed          – random with probability ``--mix-random-p``, otherwise counterfactual
  mined          – one of the pretrained model's top-k pages of other document groups (``--mined-file``)
  none           – in-batch negatives only (standard fine-tuning)

False negatives: any candidate whose image is the query's positive, an ``also_relevant`` page or a
``conflicting`` page for that query is removed from that query's softmax.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "training"))

import torch  # noqa: E402
from PIL import Image  # noqa: E402

from formalens.schemas.training import Split  # noqa: E402
from formalens.synth.evaluate import load_records  # noqa: E402
from losses.retrieval import total_loss  # noqa: E402
from negatives import MODES, allowed_negatives, choose_negative, resolve_edits  # noqa: E402

BASE_ID = "vidore/colqwen2-base"
ADAPTER_ID = "vidore/colqwen2-v1.0"


def load_model(max_image_tokens: int, lora_r: int):  # type: ignore[no-untyped-def]
    from colpali_engine.models import ColQwen2, ColQwen2Processor
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import BitsAndBytesConfig

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    base = ColQwen2.from_pretrained(BASE_ID, quantization_config=bnb, device_map="cuda:0", low_cpu_mem_usage=True)
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    # Continue from the released ColQwen2 adapter (rank/targets come from its config; --lora-r is recorded only).
    model = PeftModel.from_pretrained(base, ADAPTER_ID, is_trainable=True)
    processor = ColQwen2Processor.from_pretrained(ADAPTER_ID, max_num_visual_tokens=max_image_tokens)
    return model, processor


def embed(model, batch):  # type: ignore[no-untyped-def]
    batch = batch.to(model.device)
    return model(**batch), batch["attention_mask"].bool()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--negatives", choices=MODES, default="counterfactual")
    ap.add_argument("--edits", default="", help="allowed counterfactual edits: a fold name or comma-separated list")
    ap.add_argument("--mix-random-p", type=float, default=0.5, help="random-negative probability for 'mixed'")
    ap.add_argument("--mined-file", type=Path, default=None, help="JSON from mine_negatives.py (mode 'mined')")
    ap.add_argument("--micro-batch", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max-steps", type=int, default=200, help="optimizer steps")
    ap.add_argument("--max-image-tokens", type=int, default=512)
    ap.add_argument("--lambda-h", type=float, default=1.0)
    ap.add_argument("--margin", type=float, default=0.05, help="on query-length-normalised scores")
    ap.add_argument("--temperature", type=float, default=0.02)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--save-every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--profile-steps", type=int, default=0, help="run N micro-steps, report memory, exit")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    edits = resolve_edits(args.edits)
    records = [r for r in load_records(args.data / "manifest.jsonl", [Split.TRAIN]) if r.negatives]
    all_pages = sorted({p.image_path for r in records for p in r.positives})
    if edits is not None:
        unknown = edits - {n.edit for r in records for n in r.negatives}
        if unknown:
            raise SystemExit(f"--edits names not in the manifest: {sorted(unknown)}")
        if args.negatives in ("counterfactual", "mixed"):
            records = [r for r in records if allowed_negatives(r, edits)]
    mined = None
    if args.negatives == "mined":
        if args.mined_file is None:
            raise SystemExit("--negatives mined needs --mined-file")
        mined = json.loads(args.mined_file.read_text("utf-8"))["negatives"]
        missing = [r.id for r in records if not mined.get(r.id)]
        if missing:
            raise SystemExit(f"{len(missing)} training queries have no mined negatives, e.g. {missing[0]}")
    print(f"{len(records)} training queries; negatives={args.negatives}; edits={sorted(edits) if edits else 'all'}")

    model, processor = load_model(args.max_image_tokens, args.lora_r)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10))  # 10-step warm-up

    state_path = args.out / "trainer_state.pt"
    step, cursor, log = 0, 0, []
    order = list(range(len(records)))
    rng.shuffle(order)
    if state_path.exists() and not args.profile_steps:
        st = torch.load(state_path, weights_only=False)
        from peft import set_peft_model_state_dict

        set_peft_model_state_dict(model, torch.load(args.out / "adapter_state.pt", weights_only=True))
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        step, cursor, order, log = st["step"], st["cursor"], st["order"], st["log"]
        rng.setstate(st["py_rng"])
        torch.set_rng_state(st["torch_rng"])
        print(f"resumed at step {step}")

    def load_img(p: str) -> Image.Image:
        with Image.open(args.data / p) as im:
            return im.convert("RGB")

    model.train()
    torch.cuda.reset_peak_memory_stats()
    micro = 0
    t0 = time.time()
    while step < args.max_steps:
        opt.zero_grad(set_to_none=True)
        acc = {"loss": 0.0, "l_ret": 0.0, "l_hn": 0.0}
        for _ in range(args.grad_accum):
            if cursor + args.micro_batch > len(order):
                rng.shuffle(order)
                cursor = 0
            batch = [records[i] for i in order[cursor : cursor + args.micro_batch]]
            cursor += args.micro_batch
            pos_paths = [r.positives[0].image_path for r in batch]
            neg_paths, owner = [], []
            for b, r in enumerate(batch):
                neg = choose_negative(r, args.negatives, rng, all_pages, edits, args.mix_random_p, mined)
                if neg is not None:
                    neg_paths.append(neg)
                    owner.append(b)
            cand = pos_paths + neg_paths
            fn = torch.zeros(len(batch), len(cand), dtype=torch.bool)
            for b, r in enumerate(batch):
                blocked = {r.positives[0].image_path} | {p.image_path for p in [*r.also_relevant, *r.conflicting]}
                for c, path in enumerate(cand):
                    if c != b and path in blocked:
                        fn[b, c] = True

            q, qm = embed(model, processor.process_queries([r.query for r in batch]))
            d, dm = embed(model, processor.process_images([load_img(p) for p in cand]))
            B = len(batch)
            out = total_loss(
                q,
                qm,
                d[:B],
                dm[:B],
                d[B:],
                dm[B:],
                torch.tensor(owner, device=q.device),
                false_negative=fn.to(q.device),
                lambda_h=args.lambda_h if neg_paths else 0.0,
                margin=args.margin,
                temperature=args.temperature,
            )
            (out["loss"] / args.grad_accum).backward()
            for k in acc:
                acc[k] += float(out[k].detach()) / args.grad_accum
            micro += 1
            if args.profile_steps and micro >= args.profile_steps:
                rep = {
                    "micro_steps": micro,
                    "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
                    "seconds_per_micro_step": round((time.time() - t0) / micro, 2),
                    "trainable_params": n_train,
                    "micro_batch": args.micro_batch,
                    "max_image_tokens": args.max_image_tokens,
                    "negatives": args.negatives,
                }
                (args.out / "profile.json").write_text(json.dumps(rep, indent=2), "utf-8")
                print(json.dumps(rep))
                return 0
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()
        step += 1
        log.append(
            {
                "step": step,
                **{k: round(v, 5) for k, v in acc.items()},
                "lr": sched.get_last_lr()[0],
                "elapsed_s": round(time.time() - t0, 1),
            }
        )
        print(json.dumps(log[-1]), flush=True)
        if step % args.save_every == 0 or step == args.max_steps:
            from peft import get_peft_model_state_dict

            torch.save(get_peft_model_state_dict(model), args.out / "adapter_state.pt")
            torch.save(
                {
                    "opt": opt.state_dict(),
                    "sched": sched.state_dict(),
                    "step": step,
                    "cursor": cursor,
                    "order": order,
                    "log": log,
                    "py_rng": rng.getstate(),
                    "torch_rng": torch.get_rng_state(),
                },
                state_path,
            )
            (args.out / "train_log.json").write_text(
                json.dumps(
                    {"args": {k: str(v) for k, v in vars(args).items()}, "trainable_params": n_train, "log": log},
                    indent=1,
                ),
                "utf-8",
            )
    model.save_pretrained(args.out / "adapter")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
