"""compliance_agent: GST and price/quantity rules, exception codes and the amount to pay."""
from __future__ import annotations

from app.agents.base import ToolAgent
from app.notes import CaseNotes


class ComplianceAgent(ToolAgent):
    name = "compliance_agent"
    servers = ["ap_rules", "invoice_store"]
    max_turns = 4
    role = ("You are compliance_agent in the accounts-payable team of Vridhi Components (our GST state code is 27). "
            "Your job: check the supplier GSTIN, the vendor master (blocked flag, state code), whether the invoice number "
            "is a duplicate for this vendor and financial year, the price and quantity of every line, and then obtain the "
            "exception decision (exception codes E01-E07, match status, amount to pay) by calling the rules tool that classifies exceptions. "
            "You do not decide rules yourself: the ap_rules tools do. STATE.notes.rule_inputs shows the facts the exception "
            "decision needs; a null there is a fact you still have to obtain with a tool. Batch independent tool calls in one "
            "reply. Validate the GSTIN printed on the invoice ($notes.invoice.gstin); if none is printed, validate the "
            "vendor-master GSTIN. When every fact is known, call the classification tool with exactly those facts: "
            "for that one call you may give \"args\" as the single string \"$notes.rule_inputs\" instead of an object. "
            "Getting the decision is a TOOL CALL in \"actions\". Your work is finished only when that tool has returned a result; "
            "the \"final\" key is only a closing remark after that.")
    final_help = """{"status": "ok"}  - only AFTER the classification tool has returned the exception decision.
You normally never need "final": the system finishes for you as soon as the decision is in the notes."""
    last_turn = "This is your LAST turn: put the tool call(s) that are still needed, including the classification call, in \"actions\" now."

    def view(self, notes: CaseNotes) -> dict:
        ex = notes.get("extracted") or {}
        v = {"invoice_register": notes.get("invoice.register"),
             "invoice": {"gstin": ex.get("gstin"), "vendor_name": ex.get("vendor_name"), "tax_type": ex.get("tax_type"),
                         "gst_rate_pct": ex.get("gst_rate_pct")},
             "rule_inputs": notes.rule_inputs(), "line_table": notes.get("line_table")}
        for k in ("vendor", "gstin_check", "duplicate_count"):
            if notes.get(k) is not None:
                v[k] = notes.get(k)
        if notes.get("line_checks"):
            v["line_checks_done"] = len(notes.get("line_checks"))
        return v

    def missing(self, notes: CaseNotes) -> list[str]:
        out = []
        if notes.get("vendor") is None:
            out.append("the vendor master record of the invoice's vendor_id (blocked flag, state code, GSTIN)")
        if notes.get("gstin_check") is None:
            out.append("the GSTIN validation result")
        if notes.get("duplicate_count") is None:
            out.append("how many register rows share this vendor_id + invoice_no + fy (duplicate check)")
        if notes.get("decision") is None:
            out.append("the exception decision and payable amount (result of the classification tool)")
        return out

    def hint(self, notes: CaseNotes) -> str:
        nulls = [k for k, v in notes.rule_inputs().items() if v is None]
        if nulls:
            return "Facts still null in STATE.notes.rule_inputs: " + ", ".join(nulls) + "."
        return ("Every fact in STATE.notes.rule_inputs is known. The only step left is a tool call: the classification of exceptions "
                "by the rules tool. Do not answer with \"final\" before that call.")

    def done(self, notes: CaseNotes) -> bool:
        return notes.get("decision") is not None

    def accept_final(self, final: dict, notes: CaseNotes):
        if self.done(notes):
            return {"status": "ok"}, None
        nulls = [k for k, v in notes.rule_inputs().items() if v is None]
        if nulls:
            return None, ("Not finished: these facts in STATE.notes.rule_inputs are still null: " + ", ".join(nulls) +
                          ". Get them with your tools, then call the classification tool.")
        return None, ("Not finished: \"final\" does not classify anything. All facts are known, so now reply with an action "
                      "that calls the classification tool with \"args\": \"$notes.rule_inputs\".")
