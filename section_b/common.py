"""Shared by train.py, predict.py and evaluate.py: the prompt, output parsing and field comparison."""
from __future__ import annotations

import json
import re

FIELDS = ["doc_type", "payment_mode", "vendor_name", "gstin", "invoice_date", "total_inr"]
DOC_TYPES = ["tax_invoice", "proforma_invoice", "credit_note", "debit_note", "delivery_challan", "bill_of_supply"]
PAYMENT_MODES = ["neft", "rtgs", "upi", "cheque", "cash", "credit"]
SYSTEM_PROMPT = (
    "You read the scanned header of an Indian GST document. The scan has errors and mixes Hindi and English labels. "
    "Reply with one JSON object only, with exactly these keys:\n"
    f"doc_type: one of {', '.join(DOC_TYPES)}\n"
    f"payment_mode: one of {', '.join(PAYMENT_MODES)}\n"
    "vendor_name: the seller's name as printed (not the buyer)\n"
    "gstin: the seller's 15-character GSTIN without spaces (not the buyer's)\n"
    "invoice_date: the date of this document as YYYY-MM-DD (not a due date or order date)\n"
    "total_inr: the grand total as a number, without commas or currency signs\n"
    "Use null for any field that is not in the text.")


def build_messages(text: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}]


def chat_prompt(tokenizer, text: str) -> str:
    """Prompt string that ends where the assistant's answer starts (thinking switched off for Qwen3)."""
    try:
        return tokenizer.apply_chat_template(build_messages(text), tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except Exception:  # templates without a system role (e.g. Gemma) or without the thinking switch
        msgs = [{"role": "user", "content": SYSTEM_PROMPT + "\n\nDocument:\n" + text}]
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def target_json(output: dict) -> str:
    return json.dumps({k: output.get(k) for k in FIELDS}, ensure_ascii=False)


def parse_output(raw: str) -> tuple[dict, bool, bool]:
    """Return (clean output dict, strict_valid, lenient_valid).
    strict  = the whole reply is one JSON object;  lenient = a JSON object can be cut out of the reply."""
    text = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.S).strip()
    obj, strict = None, False
    try:
        obj = json.loads(text)
        strict = isinstance(obj, dict)
    except Exception:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if m:
            try:
                obj = json.loads(m.group())
            except Exception:
                obj = None
    if not isinstance(obj, dict):
        return {k: None for k in FIELDS}, False, False
    return normalise(obj), strict, True


def normalise(obj: dict) -> dict:
    """Force the schema: known keys only, allowed labels only, clean GSTIN / date / number types."""
    out = {k: obj.get(k) for k in FIELDS}
    for k, allowed in (("doc_type", DOC_TYPES), ("payment_mode", PAYMENT_MODES)):
        v = str(out[k]).strip().lower().replace(" ", "_") if out[k] is not None else None
        out[k] = v if v in allowed else None
    v = out["vendor_name"]
    out["vendor_name"] = (str(v).strip() or None) if v is not None and str(v).strip().lower() not in ("null", "none") else None
    g = re.sub(r"[\s\-]", "", str(out["gstin"])).upper() if out["gstin"] is not None else ""
    out["gstin"] = g if len(g) == 15 else None
    d = str(out["invoice_date"]).strip() if out["invoice_date"] is not None else ""
    out["invoice_date"] = d if re.fullmatch(r"\d{4}-\d{2}-\d{2}", d) else None
    t = out["total_inr"]
    if isinstance(t, bool) or t is None:
        out["total_inr"] = None
    elif isinstance(t, (int, float)):
        out["total_inr"] = float(t)
    else:
        m = re.search(r"\d+(?:\.\d+)?", str(t).replace(",", ""))
        out["total_inr"] = float(m.group()) if m else None
    return out


def same(field: str, pred, gold) -> bool:
    if pred is None or gold is None:
        return pred is None and gold is None
    if field == "total_inr":
        return abs(float(pred) - float(gold)) <= 0.01
    if field == "vendor_name":
        return " ".join(str(pred).split()).casefold() == " ".join(str(gold).split()).casefold()
    if field == "gstin":
        return re.sub(r"\s", "", str(pred)).upper() == re.sub(r"\s", "", str(gold)).upper()
    return str(pred) == str(gold)


def load_causal_lm(name: str, dtype):
    """from_pretrained that works on transformers 5 (dtype=) and on older versions (torch_dtype=)."""
    from transformers import AutoModelForCausalLM
    try:
        return AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype)
