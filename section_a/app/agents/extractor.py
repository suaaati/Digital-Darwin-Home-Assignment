"""extractor_agent: finds the invoice the request talks about, reads its scanned text and extracts the fields."""
from __future__ import annotations

import re

from app.agents.base import ToolAgent
from app.jsonutil import to_number
from app.notes import CaseNotes


class ExtractorAgent(ToolAgent):
    name = "extractor_agent"
    servers = ["invoice_store"]
    max_turns = 4
    role = ("You are extractor_agent in the accounts-payable team of Vridhi Components (buyer, GSTIN state 27). "
            "Your job: identify the ONE supplier invoice the request refers to, fetch its scanned text with your tools, "
            "and extract its fields. The text is a noisy scan with mixed Hindi and English labels "
            "(चालान = invoice, दिनांक = date, क्रय आदेश = purchase order, मात्रा = quantity, दर = rate, राशि = amount, "
            "कर योग्य मूल्य = taxable value, कुल योग = grand total, केंद्रीय कर = CGST, राज्य कर = SGST, एकीकृत कर = IGST). "
            "Fix obvious scan errors in labels, but copy numbers and identifiers exactly. "
            "The SUPPLIER GSTIN is the seller's, never the buyer's (Vridhi Components). "
            "If the request names no invoice id, search by vendor and invoice number; if more than one invoice fits, "
            "do not guess: ask which one. If the invoice or its text does not exist, say not_found.")
    final_help = """{"status": "ok", "extracted": {"vendor_name": str, "gstin": str|null, "invoice_no": str, "invoice_date": "YYYY-MM-DD"|null,
   "po_ref": str|null, "tax_type": "CGST_SGST"|"IGST"|null, "gst_rate_pct": number|null,
   "lines": [{"line_no": int, "item": str, "qty": number, "unit_price": number, "gst_rate_pct": number|null, "amount": number|null}],
   "taxable_value": number|null, "tax_amount": number|null, "grand_total": number|null}}
(tax_type is what the invoice actually charges: CGST+SGST lines -> "CGST_SGST", an IGST line -> "IGST";
 gst_rate_pct is the total GST rate, e.g. CGST 9% + SGST 9% = 18)
or {"status": "need_clarification", "question": "<what you need to know>", "candidates": ["<invoice ids>"]}
or {"status": "not_found", "reason": "<why>"}"""

    def view(self, notes: CaseNotes) -> dict:
        return {k: notes.get(k) for k in ("invoice", "invoice_text", "vendor_candidates", "invoice_candidates") if notes.get(k) is not None}

    def missing(self, notes: CaseNotes) -> list[str]:
        if notes.get("invoice") is None:
            return ["the invoice (its register row and scanned text)"]
        if notes.get("invoice.found") and notes.get("invoice.text_available"):
            return ["the extracted fields (give them in final)"]
        return []

    def hint(self, notes: CaseNotes) -> str:
        if notes.get("invoice.found") and notes.get("invoice.text_available"):
            return ("The scanned text of the invoice is already in STATE.notes.invoice_text. Do not fetch it again. "
                    "Read it and reply with \"final\" (status ok) containing the extracted fields and every line.")
        if notes.get("invoice") is not None:
            return "The invoice lookup has been done; see STATE.notes.invoice. If it was not found or has no text, finish with not_found."
        return ""

    def accept_final(self, final: dict, notes: CaseNotes):
        status = str(final.get("status", "")).lower()
        if status == "need_clarification":
            return {"status": "need_clarification", "question": final.get("question") or "Which invoice do you mean?",
                    "candidates": final.get("candidates") or []}, None
        if status == "not_found":
            return {"status": "not_found", "reason": final.get("reason") or "invoice not found"}, None
        if status != "ok":
            return None, 'final.status must be "ok", "need_clarification" or "not_found"'
        if not (notes.get("invoice.found") and notes.get("invoice.text_available")):
            return None, "You have not read the invoice text with a tool yet. Fetch it first, or answer not_found."
        ex = final.get("extracted") or {}
        lines = []
        for i, ln in enumerate(ex.get("lines") or [], start=1):
            if not isinstance(ln, dict):
                continue
            qty, price = to_number(ln.get("qty")), to_number(ln.get("unit_price"))
            if qty is None or price is None:
                continue
            lines.append({"line_no": int(to_number(ln.get("line_no")) or i), "item": str(ln.get("item") or "").strip(),
                          "qty": qty, "unit_price": price, "gst_rate_pct": to_number(ln.get("gst_rate_pct")),
                          "amount": to_number(ln.get("amount"))})
        if not lines:
            return None, "extracted.lines is empty or has no qty/unit_price. Read the line table again."
        tt = re.sub(r"[^A-Z]", "", str(ex.get("tax_type") or "").upper())
        tax_type = "IGST" if tt == "IGST" else ("CGST_SGST" if "CGST" in tt or "SGST" in tt else None)
        rate = to_number(ex.get("gst_rate_pct"))
        taxable, tax = to_number(ex.get("taxable_value")), to_number(ex.get("tax_amount"))
        if rate is None and taxable and tax is not None:
            rate = round(tax / taxable * 100, 2)
        gstin = re.sub(r"[\s\-]", "", str(ex.get("gstin") or "")).upper() or None
        notes.set("extracted", {"vendor_name": ex.get("vendor_name"), "gstin": gstin, "invoice_no": ex.get("invoice_no"),
                                "invoice_date": ex.get("invoice_date"), "po_ref": (str(ex.get("po_ref")).strip() if ex.get("po_ref") else None),
                                "tax_type": tax_type, "gst_rate_pct": rate, "lines": lines, "taxable_value": taxable,
                                "tax_amount": tax, "grand_total": to_number(ex.get("grand_total"))})
        return {"status": "ok"}, None
