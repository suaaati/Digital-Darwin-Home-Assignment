"""Score predictions against the gold labels.

    python evaluate.py --gold data/test.jsonl --pred preds.jsonl [--raw raw.jsonl] [--out metrics.json] [--errors 5]

valid_json   share of replies that are one JSON object (strict) / from which one can be cut out (lenient).
             Needs --raw; without it the lenient share is estimated from the rows that are not all null.
field F1     per field: TP = gold has a value and the prediction equals it; FP = a value was predicted but it is
             wrong or gold is null; FN = gold has a value and the prediction is wrong or null. Micro-F1 pools all fields.
exact_match  share of rows where all six fields are right (null must be predicted as null).
Comparison:  labels and dates exact, vendor_name ignoring case and extra spaces, GSTIN ignoring spaces, total within 0.01.
"""
from __future__ import annotations

import argparse
import json

from common import FIELDS, parse_output, same


def load(path: str) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def score(gold: list[dict], pred: list[dict], raw: list[dict] | None = None) -> dict:
    pmap = {p["id"]: p.get("output") or {} for p in pred}
    cnt = {f: {"tp": 0, "fp": 0, "fn": 0, "correct": 0} for f in FIELDS}
    exact, wrong_rows = 0, []
    for g in gold:
        p, all_ok, bad = pmap.get(g["id"], {}), True, []
        for f in FIELDS:
            gv, pv = g["output"].get(f), p.get(f)
            ok = same(f, pv, gv)
            cnt[f]["correct"] += ok
            if gv is not None and ok:
                cnt[f]["tp"] += 1
            if pv is not None and not ok:
                cnt[f]["fp"] += 1
            if gv is not None and not ok:
                cnt[f]["fn"] += 1
            if not ok:
                all_ok = False
                bad.append({"field": f, "gold": gv, "pred": pv})
        exact += all_ok
        if bad:
            wrong_rows.append({"id": g["id"], "wrong": bad, "input": g["input"]})

    def prf(c: dict) -> dict:
        p = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
        r = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.0
        return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0}

    per = {f: {**prf(cnt[f]), "accuracy": round(cnt[f]["correct"] / len(gold), 4)} for f in FIELDS}
    pooled = {k: sum(cnt[f][k] for f in FIELDS) for k in ("tp", "fp", "fn")}
    out = {"n": len(gold), "field_f1_micro": prf(pooled)["f1"], "field_f1_macro": round(sum(per[f]["f1"] for f in FIELDS) / len(FIELDS), 4),
           "exact_match": round(exact / len(gold), 4), "per_field": per}
    if raw is not None:
        flags = [parse_output(r.get("raw", ""))[1:] for r in raw]
        out["valid_json_strict"] = round(sum(s for s, _ in flags) / max(len(flags), 1), 4)
        out["valid_json_lenient"] = round(sum(l for _, l in flags) / max(len(flags), 1), 4)
    else:
        out["valid_json_lenient"] = round(sum(any(v is not None for v in (pmap.get(g["id"]) or {}).values()) for g in gold) / len(gold), 4)
    out["_wrong_rows"] = wrong_rows
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--raw", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--errors", type=int, default=0, help="print this many wrong rows")
    a = ap.parse_args()
    res = score(load(a.gold), load(a.pred), load(a.raw) if a.raw else None)
    wrong = res.pop("_wrong_rows")
    print(json.dumps(res, indent=2))
    if a.out:
        json.dump({**res, "wrong_rows": wrong}, open(a.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    for w in wrong[: a.errors]:
        print("\n---", w["id"], json.dumps(w["wrong"], ensure_ascii=False), "\n" + w["input"])


if __name__ == "__main__":
    main()
