"""Lenient JSON reading for LLM output (code fences, <think> blocks, trailing commas ...)."""
from __future__ import annotations

import ast
import json
import re


def extract_json(text: str):
    """Return the first JSON object found in text, or raise ValueError."""
    if text is None:
        raise ValueError("empty LLM output")
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I)
    t = re.sub(r"```(?:json|JSON)?", "", t).strip()
    start = t.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(t)):
            ch = t[i]
            if in_str:
                esc = (ch == "\\") and not esc
                if ch == '"' and not esc:
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    chunk = t[start:i + 1]
                    for attempt in (chunk, re.sub(r",\s*([}\]])", r"\1", chunk)):
                        try:
                            return json.loads(attempt)
                        except json.JSONDecodeError:
                            pass
                    try:
                        val = ast.literal_eval(chunk.replace("true", "True").replace("false", "False").replace("null", "None"))
                        if isinstance(val, dict):
                            return val
                    except Exception:
                        pass
                    break
        start = t.find("{", start + 1)
    raise ValueError("no JSON object in LLM output")


def to_number(x):
    """'1,234.50', 'Rs. 455', '18%' , 12 -> float; None if it is not a number."""
    if x is None or isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return float(x)
    s = re.sub(r"(?i)rs\.?|inr|₹|%|nos|pcs|,", "", str(x)).strip()
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    return float(m.group()) if m else None


def compact(obj, limit: int = 6000) -> str:
    s = json.dumps(obj, ensure_ascii=False, default=str, separators=(",", ":"))
    return s if len(s) <= limit else s[:limit] + "...(truncated)"
