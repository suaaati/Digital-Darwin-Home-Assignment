"""Orchestrator: reads the request, plans, delegates to the three sub-agents and combines their results."""
from __future__ import annotations

from app.agents.base import Ctx
from app.agents.compliance import ComplianceAgent
from app.agents.extractor import ExtractorAgent
from app.agents.matcher import MatcherAgent
from app.jsonutil import compact, extract_json
from app.llm import BudgetExceeded, LLMError
from app.notes import handoff

NAME = "orchestrator"
AGENTS = {"extractor_agent": ExtractorAgent(), "matcher_agent": MatcherAgent(), "compliance_agent": ComplianceAgent()}
ORDER = ["extractor_agent", "matcher_agent", "compliance_agent"]
RESERVE = {"extractor_agent": 4, "matcher_agent": 2, "compliance_agent": 0}   # LLM calls kept for the agents that follow

PLAN_SYSTEM = ("You are the orchestrator of the accounts-payable agent team at Vridhi Components, an auto-parts maker. "
               "The team can do one job: take ONE supplier invoice, match it with its purchase order and goods-receipt notes, "
               "check GST details, list exception codes and work out the amount to pay. You do not answer the request yourself; "
               "you plan and delegate. Sub-agents: extractor_agent (finds the invoice and reads its fields and lines), "
               "matcher_agent (finds PO and GRN, matches lines), compliance_agent (GST and price rules, exception codes, payable amount).")
PLAN_USER = """Request from the user:
<<<{text}>>>

Decide what to do and reply with ONE JSON object, nothing else:
{{"intent": "process_invoice" | "clarify" | "cannot_answer",
  "invoice_id": "<our internal invoice id exactly as written in the request, else null>",
  "invoice_no": "<the supplier's invoice number if the request gives one, else null>",
  "vendor_hint": "<vendor name or vendor id if the request gives one, else null>",
  "question": "<only for clarify: the one question to ask the user>",
  "reason": "<only for cannot_answer: why the team cannot answer>",
  "plan": [{{"agent": "<sub-agent name>", "goal": "<what it must achieve>"}}]}}

Guidance:
- process_invoice: the request is about checking / matching / paying a supplier invoice AND it gives something to find
  that invoice with (an invoice id, or a supplier invoice number, or a vendor). List the sub-agents you need, in order.
- clarify: it is about an invoice but gives nothing to identify it ("this one", "the invoice", no id, no vendor).
- cannot_answer: it asks for something this team has no data or tools for (for example bank details, credit ratings,
  forecasts, HR questions). Never guess an answer."""


def _note(decision: dict, notes) -> str:
    parts = list(decision.get("explanations") or [])
    if decision.get("hold"):
        parts.append("Invoice is on hold; pay 0.")
    if not decision.get("exception_codes"):
        parts = ["No exceptions. All lines match the PO and GRN; payable in full."]
    if notes.get("gstin_check.corrected_from_master"):
        parts.append("GSTIN scan error corrected against vendor master.")
    if notes.get("line_match_uncertain"):
        parts.append("Some item names matched weakly; lines paired by position.")
    words = " ".join(p.rstrip(".") + "." for p in parts).split()
    return " ".join(words[:100])


def _same(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return str(a).strip().lower() in ("true", "1") if b in (True, "true", 1) else str(a).strip().lower() in ("false", "0", "")
    try:
        return abs(float(a) - float(b)) < 0.006
    except (TypeError, ValueError):
        return str(a or "").strip().upper() == str(b or "").strip().upper()


def _drift(notes) -> list[str]:
    """Compare the arguments the compliance agent gave to the rules tool with the facts in the shared notes."""
    truth, used = notes.rule_inputs(), notes.get("decision_args") or {}
    bad = [k for k in ("po_found", "grn_found", "gstin_valid", "duplicate_count", "vendor_blocked", "supplier_state_code")
           if truth[k] is None or k not in used or not _same(used[k], truth[k])]
    if truth["tax_type_charged"] and not _same(str(used.get("tax_type_charged", "")).replace("+", "_"), truth["tax_type_charged"]):
        bad.append("tax_type_charged")
    ul = used.get("lines") or []
    if truth["po_found"] and (len(ul) != len(truth["lines"]) or any(
            not _same(u.get(f), t.get(f)) for u, t in zip(ul, truth["lines"]) for f in ("invoice_qty", "invoice_unit_price", "po_unit_price", "received_qty", "gst_rate_pct")
            if not (t.get(f) is None and u.get(f) is None))):
        bad.append("lines")
    return bad


def _empty_answer(note: str) -> dict:
    return {"match_status": None, "exception_codes": [], "payable_amount_inr": None, "tax_type": None,
            "gstin_valid": None, "exception_note": " ".join(str(note).split()[:100])}


async def run_case(case_id: str, text: str, ctx: Ctx) -> dict:
    notes, tracer = ctx.notes, ctx.tracer
    called: list[str] = []

    def finish(status: str, final_answer: dict, citations: list, **extra) -> dict:
        tracer.log(NAME, "final", None, None, status, detail=final_answer.get("exception_note"))
        return {"case_id": case_id, "status": status, "final_answer": final_answer, "citations": citations,
                "llm_calls": ctx.budget.used, "sub_agents_called": called, "tools_called": notes.tools_called, **extra}

    def citations() -> list:
        out = [notes.get("invoice.invoice_id")] if notes.get("invoice.found") else []
        if notes.get("po.po_id"):
            out.append(notes.get("po.po_id"))
        return [c for c in out if c] + list(notes.get("grns") or [])

    # 1. plan ---------------------------------------------------------------------------
    plan = None
    for _ in range(2):
        try:
            raw, ms = await ctx.llm.chat([{"role": "system", "content": PLAN_SYSTEM},
                                          {"role": "user", "content": PLAN_USER.format(text=text)}], ctx.budget)
            plan = extract_json(raw)
            tracer.log(NAME, "plan", None, {"request": text}, "ok", ms, detail=plan)
            break
        except ValueError:
            tracer.log(NAME, "error", None, None, "bad_llm_json", detail=str(raw)[:300])
        except (LLMError, BudgetExceeded) as e:
            tracer.log(NAME, "error", None, None, "llm_failed", detail=str(e))
            return finish("abstained", _empty_answer(f"Abstained: the language model could not be reached ({e})"), [], reason=str(e))
    if plan is None:
        return finish("abstained", _empty_answer("Abstained: could not plan the request"), [], reason="planning failed")
    intent = str(plan.get("intent", "")).lower()
    has_key = any(plan.get(k) for k in ("invoice_id", "invoice_no", "vendor_hint"))
    if intent == "cannot_answer":
        reason = plan.get("reason") or "the request is outside what this team has data for"
        return finish("abstained", _empty_answer(f"Abstained: {reason}"), [], reason=reason)
    if intent == "clarify" or not has_key:
        q = plan.get("question") or "Which invoice do you mean? Please give the invoice id, or the vendor and invoice number."
        return finish("needs_clarification", _empty_answer(q), [], clarification_question=q)

    # 2. delegate, in dependency order, the sub-agents the plan asked for ---------------------
    planned = {str(s.get("agent")): str(s.get("goal") or "") for s in plan.get("plan") or [] if isinstance(s, dict)}
    for a in ORDER:                      # a full invoice check needs all three; add any the plan forgot
        if a not in planned:
            planned[a] = {"extractor_agent": "Find the invoice and extract its fields and lines.",
                          "matcher_agent": "Find the PO and GRNs and collect the facts for line matching.",
                          "compliance_agent": "Check GST and price rules; get exception codes and the payable amount."}[a]
            tracer.log(NAME, "plan", None, {"added_missing_step": a}, "repaired")
    notes.set("plan", planned)
    for agent_name in ORDER:
        agent = AGENTS[agent_name]
        if agent_name == "extractor_agent":
            inputs = {k: plan.get(k) for k in ("invoice_id", "invoice_no", "vendor_hint")}
        elif agent_name == "matcher_agent":
            inputs = {"invoice_id": notes.get("invoice.invoice_id"), "vendor_id": notes.get("invoice.register.vendor_id"),
                      "po_ref": notes.get("extracted.po_ref")}
        else:
            notes.build_line_table()
            inputs = {"invoice_id": notes.get("invoice.invoice_id"), "vendor_id": notes.get("invoice.register.vendor_id"),
                      "invoice_no": notes.get("invoice.register.invoice_no"), "fy": notes.get("invoice.register.fy")}
        msg = handoff(NAME, agent_name, planned[agent_name], inputs)
        notes.handoffs.append(msg)
        called.append(agent_name)
        tracer.log(NAME, "delegate", None, msg)
        result = await agent.run(msg, ctx, reserve=RESERVE[agent_name])
        back = handoff(agent_name, NAME, "report result", result)
        notes.handoffs.append(back)
        tracer.log(agent_name, "delegate", None, back, result.get("status", "ok"))
        st = result.get("status")
        if st == "need_clarification":
            q = result.get("question") or "Which invoice do you mean?"
            if result.get("candidates"):
                q += " Candidates: " + ", ".join(map(str, result["candidates"][:8]))
            return finish("needs_clarification", _empty_answer(q), [], clarification_question=q)
        if st == "not_found":
            return finish("abstained", _empty_answer(f"Abstained: {result.get('reason')}"), citations(), reason=result.get("reason"))
        if st != "ok":
            return finish("abstained", _empty_answer(f"Abstained: {result.get('reason')}"), citations(), reason=result.get("reason"))

    # 3. combine ----------------------------------------------------------------------------
    drift = _drift(notes)
    if drift and ctx.budget.remaining > 0:      # send the work back once, with the reason
        tracer.log(NAME, "error", None, {"fields": drift}, "inputs_differ_from_notes")
        notes.set("decision", None)
        msg = handoff(NAME, "compliance_agent", "Your classification used facts that are missing from or different to the shared "
                      "notes (" + ", ".join(drift) + "). Obtain any missing fact with a tool, then classify again and pass every "
                      "argument as \"$notes.rule_inputs.<argument name>\".", {"invoice_id": notes.get("invoice.invoice_id")})
        notes.handoffs.append(msg)
        tracer.log(NAME, "delegate", None, msg)
        await AGENTS["compliance_agent"].run(msg, ctx)
        drift = _drift(notes) if notes.get("decision") else drift
    decision = notes.get("decision")
    if drift or not decision:           # facts not grounded in tool results: do not report an amount
        reason = "compliance inputs did not match the collected facts (" + ", ".join(drift) + ")"
        return finish("abstained", _empty_answer(f"Abstained: {reason}"), citations(), reason=reason)
    answer = {"match_status": decision["match_status"], "exception_codes": decision["exception_codes"],
              "payable_amount_inr": round(float(decision["payable_amount_inr"]), 2),
              "tax_type": notes.get("extracted.tax_type") or decision.get("expected_tax_type"),
              "gstin_valid": bool(notes.get("gstin_check.valid")), "exception_note": _note(decision, notes)}
    return finish("answered", answer, citations())
