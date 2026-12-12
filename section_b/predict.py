"""Run the model on a JSONL file.

    python predict.py --model-dir <folder or Hugging Face repo> --input test.jsonl --output preds.jsonl

--model-dir may hold a full (merged) model or a LoRA adapter (then the base model named in
adapter_config.json is loaded first). Input rows: {"id", "input", ["output"]}. One output line per
input row, same order: {"id": ..., "output": {...}} with exactly the six fields.
Optional: --raw-out raw.jsonl keeps the model's untouched replies (used by evaluate.py for the valid-JSON share).
"""
from __future__ import annotations

import argparse
import json
import os

import torch
from transformers import AutoTokenizer

from common import FIELDS, chat_prompt, load_causal_lm, parse_output


def is_adapter(model_dir: str) -> bool:
    if os.path.isdir(model_dir):
        return os.path.exists(os.path.join(model_dir, "adapter_config.json")) and not os.path.exists(os.path.join(model_dir, "config.json"))
    try:
        from huggingface_hub import list_repo_files
        files = list_repo_files(model_dir)
        return "adapter_config.json" in files and "config.json" not in files
    except Exception:
        return False


def load(model_dir: str):
    cuda = torch.cuda.is_available()
    dtype = torch.float16 if cuda else torch.float32            # fp16 on a T4, never bf16
    if is_adapter(model_dir):
        from peft import PeftConfig, PeftModel
        base = PeftConfig.from_pretrained(model_dir).base_model_name_or_path
        model = PeftModel.from_pretrained(load_causal_lm(base, dtype), model_dir).merge_and_unload()
        try:
            tok = AutoTokenizer.from_pretrained(model_dir)
        except Exception:
            tok = AutoTokenizer.from_pretrained(base)
    else:
        model = load_causal_lm(model_dir, dtype)
        tok = AutoTokenizer.from_pretrained(model_dir)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"                                    # needed for batched generation
    return model.to("cuda" if cuda else "cpu").eval(), tok


@torch.inference_mode()
def generate(model, tok, texts: list[str], max_new_tokens: int = 160) -> list[str]:
    enc = tok([chat_prompt(tok, t) for t in texts], return_tensors="pt", padding=True, truncation=True, max_length=1536,
              add_special_tokens=False).to(model.device)
    stop = [i for i in {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<end_of_turn>"),
                        tok.convert_tokens_to_ids("<|eot_id|>")} if isinstance(i, int) and i >= 0 and i != tok.unk_token_id]
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1, eos_token_id=stop, pad_token_id=tok.pad_token_id)
    return tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--raw-out", default=None)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.input, encoding="utf-8") if l.strip()]
    model, tok = load(a.model_dir)
    raws: list[str] = []
    order = sorted(range(len(rows)), key=lambda i: len(str(rows[i].get("input", ""))))      # similar lengths together = less padding
    done = {}
    for s in range(0, len(order), a.batch_size):
        idx = order[s:s + a.batch_size]
        try:
            outs = generate(model, tok, [str(rows[i].get("input", "")) for i in idx])
        except Exception as e:  # one bad batch must not lose the whole file
            print(f"batch failed ({e}); writing nulls for {len(idx)} rows")
            outs = [""] * len(idx)
        done.update(zip(idx, outs))
        print(f"\r{min(s + a.batch_size, len(order))}/{len(order)}", end="", flush=True)
    raws = [done[i] for i in range(len(rows))]
    with open(a.output, "w", encoding="utf-8") as f:
        for r, raw in zip(rows, raws):
            f.write(json.dumps({"id": r.get("id"), "output": {k: parse_output(raw)[0][k] for k in FIELDS}}, ensure_ascii=False) + "\n")
    if a.raw_out:
        with open(a.raw_out, "w", encoding="utf-8") as f:
            for r, raw in zip(rows, raws):
                f.write(json.dumps({"id": r.get("id"), "raw": raw}, ensure_ascii=False) + "\n")
    print(f"\nwrote {len(rows)} rows to {a.output}")


if __name__ == "__main__":
    main()
