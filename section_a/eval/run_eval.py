"""Run the 20 test cases and score them.   python -m eval.run_eval --cases data/eval_cases.jsonl --output eval/

Metrics written to eval/results.json
  answer_accuracy          answerable cases whose status is "answered" and whose match_status, exception_codes,
                           payable_amount_inr (+/- 0.01), tax_type and gstin_valid all equal the expected answer
  correct_abstained        cases that must NOT be answered (abstained / needs_clarification) that got exactly that status
  sub_agent_accuracy       cases where the set of sub-agents that were called equals the expected set
  tool_choice_accuracy     cases where every expected tool was called and no tool outside expected + optional was called
  citation_accuracy        cases whose citations equal the expected ids (as a set)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path

from app.run import run_all

OPTIONAL_TOOLS = {"check_line_tolerance", "vendor_search", "invoice_list", "po_lines", "grn_by_po"}   # allowed but not required in every case
FIELDS = ("match_status", "exception_codes", "payable_amount_inr", "tax_type", "gstin_valid")


def field_ok(name: str, got, exp) -> bool:
    if name == "exception_codes":
        return sorted(got or []) == sorted(exp or [])
    if name == "payable_amount_inr":
        return got is not None and abs(float(got) - float(exp)) <= 0.01
    return got == exp


def score(cases: list[dict], results: list[dict]) -> dict:
    by_id = {r["case_id"]: r for r in results}
    rows, n_ans, n_abs = [], 0, 0
    agg = {"answer": 0, "abstain": 0, "status": 0, "agents": 0, "tools": 0, "cites": 0}
    field_hits = {f: 0 for f in FIELDS}
    for c in cases:
        exp, r = c["expected"], by_id.get(c["case_id"], {})
        fa = r.get("final_answer") or {}
        status_ok = r.get("status") == exp["status"]
        row = {"case_id": c["case_id"], "scenario": exp.get("scenario"), "expected_status": exp["status"], "status": r.get("status"),
               "status_ok": status_ok, "llm_calls": r.get("llm_calls"), "latency_ms": r.get("latency_ms")}
        if exp["status"] == "answered":
            n_ans += 1
            per = {f: status_ok and field_ok(f, fa.get(f), exp["final_answer"][f]) for f in FIELDS}
            for f in FIELDS:
                field_hits[f] += per[f]
            row["answer_ok"] = all(per.values())
            row["wrong_fields"] = [f for f in FIELDS if not per[f]]
            row["note_within_100_words"] = len(str(fa.get("exception_note") or "").split()) <= 100
            agg["answer"] += row["answer_ok"]
        else:
            n_abs += 1
            row["abstain_ok"] = status_ok
            agg["abstain"] += status_ok
        called_agents, called_tools = set(r.get("sub_agents_called") or []), set(r.get("tools_called") or [])
        row["sub_agents_ok"] = called_agents == set(exp["sub_agents"])
        row["tools_ok"] = set(exp["tools"]) <= called_tools and called_tools <= set(exp["tools"]) | OPTIONAL_TOOLS
        row["citations_ok"] = set(r.get("citations") or []) == set(exp["citations"])
        row["tools_called"] = sorted(called_tools)
        for k, f in (("status", "status_ok"), ("agents", "sub_agents_ok"), ("tools", "tools_ok"), ("cites", "citations_ok")):
            agg[k] += row[f]
        rows.append(row)
    n = len(cases)
    calls = [r.get("llm_calls") or 0 for r in results]
    return {"n_cases": n, "n_answerable": n_ans, "n_must_not_answer": n_abs,
            "answer_accuracy": round(agg["answer"] / max(n_ans, 1), 4),
            "correct_abstained": {"correct": agg["abstain"], "total": n_abs, "rate": round(agg["abstain"] / max(n_abs, 1), 4)},
            "sub_agent_accuracy": round(agg["agents"] / n, 4),
            "tool_choice_accuracy": round(agg["tools"] / n, 4),
            "citation_accuracy": round(agg["cites"] / n, 4),
            "status_accuracy": round(agg["status"] / n, 4),
            "field_accuracy": {f: round(field_hits[f] / max(n_ans, 1), 4) for f in FIELDS},
            "llm_calls": {"mean": round(sum(calls) / max(len(calls), 1), 2), "max": max(calls or [0]), "limit": 10},
            "per_case": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="data/eval_cases.jsonl")
    ap.add_argument("--output", default="eval/")
    ap.add_argument("--name", default="results.json", help="file name of the report inside --output")
    a = ap.parse_args()
    os.environ.setdefault("DATA_DB", "data/vridhi.db")
    os.environ.setdefault("DOCS_DIR", "data/docs")
    out = Path(a.output)
    cases = [json.loads(l) for l in Path(a.cases).read_text(encoding="utf-8").splitlines() if l.strip()]
    results = asyncio.run(run_all(Path(a.cases), out / ("out" if a.name == "results.json" else "out_" + Path(a.name).stem)))
    report = {"llm_model": os.environ.get("LLM_MODEL", "") if not os.environ.get("LLM_BASE_URL", "").startswith("mock://") else "mock-heuristic (offline stand-in, not a real LLM)",
              "llm_base_url": os.environ.get("LLM_BASE_URL", ""), **score(cases, results)}
    (out / a.name).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "per_case"}, indent=2))
    bad = [r["case_id"] for r in report["per_case"] if not (r.get("answer_ok", True) and r.get("abstain_ok", True))]
    print("cases with a wrong answer/status:", bad or "none")


if __name__ == "__main__":
    main()
