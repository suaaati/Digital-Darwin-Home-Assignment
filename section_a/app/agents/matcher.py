"""matcher_agent: finds the PO and the GRNs of the invoice and matches the lines."""
from __future__ import annotations

from app.agents.base import ToolAgent
from app.notes import CaseNotes


class MatcherAgent(ToolAgent):
    name = "matcher_agent"
    servers = ["erp_db"]
    max_turns = 4
    role = ("You are matcher_agent in the accounts-payable team of Vridhi Components. Your job is the three-way match: "
            "find the purchase order (PO) named on the invoice, its PO lines, every goods-receipt note (GRN) booked against "
            "that PO and the received quantities of every GRN. Use your ERP tools to collect these facts; STATE.still_missing "
            "tells you what is not known yet. Batch independent tool calls in one reply to save turns. "
            "If the PO number on the invoice does not exist in the ERP, that is a valid finding: finish with status no_po. "
            "A PO with zero GRNs is also a valid finding. Never invent ids.")
    final_help = """{"status": "ok"}  when the PO, its lines, its GRNs and all GRN lines are in the notes
or {"status": "no_po", "reason": "<why no purchase order could be found>"}
(you normally do not need "final": the system finishes for you as soon as nothing is missing)"""
    last_turn = "This is your LAST turn: put every tool call that is still needed in \"actions\" now."

    def view(self, notes: CaseNotes) -> dict:
        ex = notes.get("extracted") or {}
        v = {"invoice_register": notes.get("invoice.register"),
             "invoice": {"po_ref": ex.get("po_ref"), "vendor_name": ex.get("vendor_name"),
                         "lines": [{"line_no": l["line_no"], "item": l["item"], "qty": l["qty"]} for l in ex.get("lines", [])]}}
        for k in ("po_found", "po", "po_lines", "grns", "grn_lines", "vendor_pos"):
            if notes.get(k) is not None:
                v[k] = notes.get(k)
        return v

    def missing(self, notes: CaseNotes) -> list[str]:
        if notes.get("po_found") is None:
            return ["the purchase order header (if the invoice shows no PO number, look at the vendor's POs)",
                    "the purchase order lines", "the list of GRNs for the PO"]
        if notes.get("po_found") is False:
            return []
        out = []
        if notes.get("po_lines") is None:
            out.append("the purchase order lines")
        if notes.get("grns") is None:
            out.append("the list of GRNs for the PO")
        else:
            got = notes.get("grn_lines") or {}
            out += [f"the received quantities of GRN {g}" for g in notes.get("grns") if g not in got]
        return out

    def hint(self, notes: CaseNotes) -> str:
        if notes.get("grns") and self.missing(notes):
            return "GRN ids known so far: " + ", ".join(notes.get("grns")) + ". Collect the received quantities of each of them."
        return ""

    def done(self, notes: CaseNotes) -> bool:
        return notes.get("po_found") is not None and not self.missing(notes)

    def accept_final(self, final: dict, notes: CaseNotes):
        status = str(final.get("status", "")).lower()
        if status == "no_po" and not notes.get("po_found"):
            notes.set("po_found", False)
            notes.set("po", None)
            return {"status": "ok"}, None
        if self.done(notes):
            return {"status": "ok"}, None
        return None, "Not finished. Still missing: " + "; ".join(self.missing(notes))
