"""Entry point:  python -m app.run --input cases.jsonl --output out/

Reads one JSON object per line ({"case_id", "input": {"text"}}), writes
  <output>/results.jsonl            one line per case
  <output>/traces/<case_id>.jsonl   one line per step
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

from app.agents.base import Ctx
from app.agents.orchestrator import _empty_answer, run_case
from app.llm import LLMBudget, LLMClient
from app.mcp_client import ToolHub
from app.notes import CaseNotes
from app.trace import Tracer


async def run_all(input_path: Path, out_dir: Path, verbose: bool = True) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = []
    for n, line in enumerate(input_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            cases.append(json.loads(line))
        except json.JSONDecodeError:
            cases.append({"case_id": f"line_{n}", "input": {"text": ""}, "_bad": True})
    llm = LLMClient()
    results = []
    async with ToolHub() as hub:
        with open(out_dir / "results.jsonl", "w", encoding="utf-8") as fout:
            for case in cases:
                cid = str(case.get("case_id") or f"case_{len(results) + 1}")
                text = str((case.get("input") or {}).get("text") or "")
                tracer = Tracer(out_dir / "traces" / f"{cid}.jsonl")
                ctx = Ctx(hub=hub, llm=llm, budget=LLMBudget(), tracer=tracer, notes=CaseNotes(cid, text))
                hub.set_fault(case.get("fault"))          # test hook, absent in normal input
                t0 = time.perf_counter()
                try:
                    if case.get("_bad") or not text.strip():
                        raise ValueError("input line is not valid JSON or has no input.text")
                    res = await run_case(cid, text, ctx)
                except Exception as e:  # noqa: BLE001 - one bad case must not stop the run
                    tracer.log("orchestrator", "error", None, None, "crashed", detail=f"{type(e).__name__}: {e}")
                    tracer.log("orchestrator", "final", None, None, "abstained")
                    res = {"case_id": cid, "status": "abstained", "final_answer": _empty_answer(f"Abstained: internal error ({type(e).__name__}: {e})"),
                           "citations": [], "reason": str(e), "llm_calls": ctx.budget.used, "sub_agents_called": [], "tools_called": ctx.notes.tools_called}
                finally:
                    tracer.close()
                res["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
                results.append(res)
                fout.write(json.dumps(res, ensure_ascii=False) + "\n")
                fout.flush()
                if verbose:
                    fa = res["final_answer"]
                    print(f"[{cid}] {res['status']:<20} codes={fa.get('exception_codes')} pay={fa.get('payable_amount_inr')} llm_calls={res['llm_calls']}", file=sys.stderr)
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Vridhi Components invoice matching agents")
    ap.add_argument("--input", required=True, help="JSONL file with cases")
    ap.add_argument("--output", required=True, help="output folder")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    asyncio.run(run_all(Path(a.input), Path(a.output), verbose=not a.quiet))


if __name__ == "__main__":
    main()
