"""LoRA fine-tuning on a free Colab / Kaggle T4 (fp16 mixed precision, plain PyTorch loop).

    python train.py --base Qwen/Qwen3-0.6B --train data/train.jsonl --val data/val.jsonl --out runs/qwen3-0.6b-gst

Writes  <out>/adapter/        LoRA adapter (peft format)
        <out>/merged/         base model with the adapter merged in (fp16 safetensors) + tokenizer
        <out>/loss_log.json   training loss per step and validation loss per evaluation
        <out>/loss_curve.png  the loss curve
The base weights are kept in fp32 and the forward pass runs under fp16 autocast with a GradScaler.
That is the stable way to train in fp16 on a T4 (pure fp16 weights tend to give NaN losses; bf16 is not
supported on the T4).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer

from common import chat_prompt, load_causal_lm, target_json


def read(path: str) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def encode(tok, row: dict, max_len: int, eot: str) -> dict:
    """Prompt tokens are masked with -100, so the loss is computed on the JSON answer only."""
    p = tok(chat_prompt(tok, row["input"]), add_special_tokens=False)["input_ids"]
    a = tok(target_json(row["output"]) + eot, add_special_tokens=False)["input_ids"]
    p = p[-(max_len - len(a)):]                              # never cut the answer
    return {"input_ids": p + a, "labels": [-100] * len(p) + a}


def collate(batch: list[dict], pad_id: int) -> dict:
    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id)
    lab = torch.full((len(batch), n), -100)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):
        k = len(b["input_ids"])
        ids[i, :k], lab[i, :k], att[i, :k] = torch.tensor(b["input_ids"]), torch.tensor(b["labels"]), 1
    return {"input_ids": ids, "labels": lab, "attention_mask": att}


def answer_loss(model, b: dict) -> torch.Tensor:
    """Cross-entropy on the answer tokens only. The LM head (151k-word vocabulary) is applied just to the
    answer positions, not to every prompt token; otherwise the logits alone overflow the 15 GB of a T4."""
    core = model.get_base_model() if hasattr(model, "get_base_model") else model
    hidden = getattr(core, core.base_model_prefix)(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).last_hidden_state
    labels, hidden = b["labels"][:, 1:], hidden[:, :-1]          # position t predicts token t + 1
    keep = labels != -100
    logits = core.get_output_embeddings()(hidden[keep]).float()
    return torch.nn.functional.cross_entropy(logits, labels[keep])


@torch.no_grad()
def val_loss(model, data, bs, pad_id, device) -> float:
    model.eval()
    tot, n = 0.0, 0
    for s in range(0, len(data), bs):
        b = {k: v.to(device) for k, v in collate(data[s:s + bs], pad_id).items()}
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            loss = answer_loss(model, b)
        k = int((b["labels"] != -100).sum())
        tot, n = tot + loss.item() * k, n + k
    model.train()
    return tot / max(n, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--train", default="data/train.jsonl")
    ap.add_argument("--val", default="data/val.jsonl")
    ap.add_argument("--out", default="runs/qwen3-0.6b-gst")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--bs", type=int, default=4, help="rows per forward pass")
    ap.add_argument("--accum", type=int, default=2, help="forward passes per optimizer step (effective batch = bs x accum)")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="use only the first N training rows (smoke test)")
    a = ap.parse_args()
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(a.base)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    eot = "<|im_end|>" if "<|im_end|>" in tok.get_vocab() else tok.eos_token
    model = load_causal_lm(a.base, torch.float32).to(device)
    model.config.use_cache = False
    cfg = LoraConfig(r=a.r, lora_alpha=a.alpha, lora_dropout=a.dropout, bias="none", task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()

    train = [encode(tok, r, a.max_len, eot) for r in read(a.train)[: a.limit or None]]
    val = [encode(tok, r, a.max_len, eot) for r in read(a.val)]
    val.sort(key=lambda b: len(b["input_ids"]))
    print(f"train {len(train)} rows, val {len(val)} rows, longest example {max(len(b['input_ids']) for b in train)} tokens")

    def batches() -> list[list[dict]]:
        """Shuffle, then group rows of similar length (less padding, less memory), then shuffle the batches."""
        random.shuffle(train)
        out = []
        for s in range(0, len(train), a.bs * 32):
            chunk = sorted(train[s:s + a.bs * 32], key=lambda r: len(r["input_ids"]))
            out += [chunk[i:i + a.bs] for i in range(0, len(chunk), a.bs)]
        random.shuffle(out)
        return out

    total = int(math.ceil(len(train) / a.bs) * a.epochs / a.accum)       # optimizer steps
    warm = max(1, int(0.05 * total))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    log = {"args": vars(a), "train": [], "val": []}
    model.train()
    step, micro, run_loss, t0 = 0, 0, 0.0, time.time()
    opt.zero_grad(set_to_none=True)
    while step < total:
        for batch in batches():
            if step >= total:
                break
            b = {k: v.to(device) for k, v in collate(batch, tok.pad_token_id).items()}
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                loss = answer_loss(model, b)
            scaler.scale(loss / a.accum).backward()
            run_loss += loss.item() / a.accum
            micro += 1
            if micro % a.accum:
                continue
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
            log["train"].append({"step": step, "loss": round(run_loss, 5), "lr": sched.get_last_lr()[0]})
            if step % 10 == 0:
                print(f"step {step}/{total}  loss {run_loss:.4f}  {time.time() - t0:.0f}s", flush=True)
            run_loss = 0.0
            if step % a.eval_every == 0 or step == total:
                vl = val_loss(model, val, a.bs, tok.pad_token_id, device)
                log["val"].append({"step": step, "loss": round(vl, 5)})
                print(f"== step {step}  validation loss {vl:.4f}", flush=True)
    log["train_seconds"] = round(time.time() - t0, 1)
    json.dump(log, open(os.path.join(a.out, "loss_log.json"), "w"), indent=1)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        xs, ys = [r["step"] for r in log["train"]], [r["loss"] for r in log["train"]]
        k = 10
        smooth = [sum(ys[max(0, i - k + 1): i + 1]) / len(ys[max(0, i - k + 1): i + 1]) for i in range(len(ys))]
        plt.figure(figsize=(8, 4.5))
        plt.plot(xs, ys, color="#c9d3e0", linewidth=1, label="training loss (per step)")
        plt.plot(xs, smooth, color="#1f6feb", linewidth=2, label="training loss (mean of last 10 steps)")
        plt.plot([r["step"] for r in log["val"]], [r["loss"] for r in log["val"]], "o-", color="#d1242f", linewidth=2, label="validation loss")
        plt.yscale("log"); plt.xlabel("step"); plt.ylabel("cross-entropy loss on answer tokens (log scale)")
        plt.title(f"LoRA fine-tuning of {a.base} (r={a.r}, alpha={a.alpha}, lr={a.lr}, batch {a.bs}x{a.accum}, fp16)")
        plt.grid(alpha=0.3); plt.legend(); plt.tight_layout()
        plt.savefig(os.path.join(a.out, "loss_curve.png"), dpi=150)
    except Exception as e:
        print("could not draw the loss curve:", e)

    model.save_pretrained(os.path.join(a.out, "adapter"))
    tok.save_pretrained(os.path.join(a.out, "adapter"))
    merged = model.merge_and_unload().half()
    merged.config.use_cache = True
    merged.save_pretrained(os.path.join(a.out, "merged"), safe_serialization=True)
    tok.save_pretrained(os.path.join(a.out, "merged"))
    print("saved to", a.out)


if __name__ == "__main__":
    main()
