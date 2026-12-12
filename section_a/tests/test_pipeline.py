"""End-to-end tests of the runtime (MCP servers over stdio, agents, retries, budget, trace) with the offline model."""
import asyncio
import json
import os
from pathlib import Path

os.environ["LLM_BASE_URL"] = "mock://heuristic"
os.environ.setdefault("DATA_DB", "data/vridhi.db")
os.environ.setdefault("DOCS_DIR", "data/docs")

from app.jsonutil import extract_json  # noqa: E402
from app.run import run_all  # noqa: E402

TRUTH = json.loads(Path("data/ground_truth.json").read_text(encoding="utf-8"))


def run(tmp_path, cases):
    f = tmp_path / "cases.jsonl"
    f.write_text("\n".join(json.dumps(c) for c in cases), encoding="utf-8")
    return asyncio.run(run_all(f, tmp_path / "out", verbose=False)), tmp_path / "out"


def test_every_invoice_in_the_data_set_matches_ground_truth(tmp_path):
    cases = [{"case_id": iid, "input": {"text": f"Process invoice {iid}"}} for iid, t in TRUTH.items() if t["scenario"] != "no_text"]
    results, _ = run(tmp_path, cases)
    for r in results:
        exp = TRUTH[r["case_id"]]
        assert r["status"] == "answered", r
        fa = r["final_answer"]
        assert fa["exception_codes"] == exp["final_answer"]["exception_codes"], r["case_id"]
        assert abs(fa["payable_amount_inr"] - exp["final_answer"]["payable_amount_inr"]) <= 0.01, r["case_id"]
        assert fa["match_status"] == exp["final_answer"]["match_status"] and fa["tax_type"] == exp["final_answer"]["tax_type"]
        assert set(r["citations"]) == set(exp["citations"])
        assert r["llm_calls"] <= 10 and len(fa["exception_note"].split()) <= 100


def test_failures_do_not_crash_and_trace_is_complete(tmp_path):
    iid = next(i for i, t in TRUTH.items() if t["scenario"] == "clean")
    cases = [{"case_id": "always", "input": {"text": f"Process invoice {iid}"}, "fault": {"tool": "grn_lines", "mode": "always"}},
             {"case_id": "once", "input": {"text": f"Process invoice {iid}"}, "fault": {"tool": "grn_lines", "mode": "once"}},
             {"case_id": "empty", "input": {"text": ""}},
             {"case_id": "ok", "input": {"text": f"Process invoice {iid}"}}]
    results, out = run(tmp_path, cases)
    st = {r["case_id"]: r for r in results}
    assert st["always"]["status"] == "abstained" and "grn_lines" in st["always"]["final_answer"]["exception_note"]
    assert st["once"]["status"] == "answered"            # one failure, then the retry worked
    assert st["empty"]["status"] == "abstained" and st["ok"]["status"] == "answered"
    steps = [json.loads(l) for l in (out / "traces" / "once.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [s["step"] for s in steps] == list(range(1, len(steps) + 1))
    assert all({"step", "agent", "event", "tool", "args", "status", "latency_ms"} <= set(s) for s in steps)
    assert {s["event"] for s in steps} == {"plan", "delegate", "tool_call", "tool_result", "final", "error"}
    assert any(s["status"] == "retry_1" for s in steps)


def test_lenient_json_reader():
    assert extract_json('<think>hm</think>```json\n{"a": 1,}\n```') == {"a": 1}
    assert extract_json("Sure! {'final': {'status': 'ok'}} done") == {"final": {"status": "ok"}}
