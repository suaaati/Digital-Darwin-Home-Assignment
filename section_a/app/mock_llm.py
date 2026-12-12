"""Offline stand-in for the language model (LLM_BASE_URL=mock://heuristic).

It exists so that `make test` / `make eval` can run with no network and no API key, and so that
the agent runtime, MCP servers, retries, budget and trace can be tested deterministically.
It reads the same prompts a real model gets and answers in the same JSON protocol, using simple
rules and regular expressions written for the sample data layout. It is NOT part of the solution
logic: with a real model none of this code runs.
"""
from __future__ import annotations

import json
import re

HINDI_NUM = str.maketrans("०१२३४५६७८९", "0123456789")


class MockLLM:
    def reply(self, messages: list[dict]) -> str:
        user = messages[-1]["content"]
        if "### STATE (JSON)" not in user:
            return json.dumps(self._plan(re.search(r"<<<(.*?)>>>", user, re.S).group(1)))
        state = json.loads(user.split("### STATE (JSON)\n", 1)[1].rsplit("\n### END STATE", 1)[0])
        return json.dumps(getattr(self, "_" + state["agent"])(state), ensure_ascii=False)

    # ---- orchestrator -----------------------------------------------------------------
    def _plan(self, text: str) -> dict:
        steps = [{"agent": "extractor_agent", "goal": "Find the invoice, read its scanned text and extract header fields and lines."},
                 {"agent": "matcher_agent", "goal": "Find the PO and GRNs for the invoice and collect PO lines and received quantities."},
                 {"agent": "compliance_agent", "goal": "Validate GST details, check price and quantity rules, classify exceptions and compute the payable amount."}]
        m = re.search(r"\bINV-\d+\b", text, re.I)
        if m:
            return {"intent": "process_invoice", "invoice_id": m.group().upper(), "invoice_no": None, "vendor_hint": None, "plan": steps}
        m = re.search(r"invoice (?:number|no\.?) (\S+) from (.+?)[.?!]?$", text.strip(), re.I)
        if m:
            return {"intent": "process_invoice", "invoice_id": None, "invoice_no": m.group(1), "vendor_hint": m.group(2).rstrip("."), "plan": steps}
        m = re.search(r"invoice from (.+?)[.?!]?$", text.strip(), re.I)
        if m:
            return {"intent": "process_invoice", "invoice_id": None, "invoice_no": None, "vendor_hint": m.group(1).rstrip("."), "plan": steps}
        if re.search(r"invoice|pay|bill|चालान", text, re.I):
            return {"intent": "clarify", "question": "Which invoice do you mean? Please share the invoice id, or the vendor name and invoice number.", "plan": []}
        return {"intent": "cannot_answer", "reason": "the request is not about matching or paying a supplier invoice", "plan": []}

    # ---- extractor ----------------------------------------------------------------------
    def _extractor_agent(self, st: dict) -> dict:
        n, inp = st["notes"], st["handoff"]["inputs"]
        inv = n.get("invoice")
        if inv:
            if not inv.get("found"):
                return {"thought": "invoice is not in the store", "final": {"status": "not_found", "reason": f"invoice {inv.get('invoice_id')} does not exist in the invoice store"}}
            if not inv.get("text_available"):
                return {"thought": "no scanned text", "final": {"status": "not_found", "reason": f"the scanned text of invoice {inv.get('invoice_id')} is not available"}}
            return {"thought": "text read; extracting fields", "final": {"status": "ok", "extracted": parse_invoice_text(n.get("invoice_text") or "")}}
        if inp.get("invoice_id"):
            return {"thought": "fetch the invoice text", "actions": [{"tool": "invoice_get_text", "args": {"invoice_id": inp["invoice_id"]}}]}
        if "vendor_candidates" not in n:
            return {"thought": "find the vendor first", "actions": [{"tool": "vendor_search", "args": {"query": inp.get("vendor_hint") or ""}}]}
        if not n["vendor_candidates"]:
            return {"thought": "vendor unknown", "final": {"status": "not_found", "reason": f"no vendor matches '{inp.get('vendor_hint')}'"}}
        if "invoice_candidates" not in n:
            args = {"vendor_id": n["vendor_candidates"][0]["vendor_id"]}
            if inp.get("invoice_no"):
                args["invoice_no"] = inp["invoice_no"]
            return {"thought": "list that vendor's invoices", "actions": [{"tool": "invoice_list", "args": args}]}
        cands = n["invoice_candidates"]
        if len(cands) == 1:
            return {"thought": "exactly one invoice fits", "actions": [{"tool": "invoice_get_text", "args": {"invoice_id": cands[0]["invoice_id"]}}]}
        if not cands:
            return {"thought": "nothing fits", "final": {"status": "not_found", "reason": "no invoice of that vendor matches the request"}}
        return {"thought": "several invoices fit", "final": {"status": "need_clarification",
                "question": f"{n['vendor_candidates'][0]['name']} has {len(cands)} invoices. Which one do you mean?",
                "candidates": [f"{c['invoice_id']} ({c['invoice_no']})" for c in cands]}}

    # ---- matcher ------------------------------------------------------------------------
    def _matcher_agent(self, st: dict) -> dict:
        n = st["notes"]
        if n.get("po_found") is None:
            ref = n["invoice"].get("po_ref")
            if not ref:
                return {"thought": "invoice shows no PO", "final": {"status": "no_po", "reason": "the invoice shows no purchase order number"}}
            return {"thought": "look up the PO with its lines and GRNs", "actions": [
                {"tool": "po_get", "args": {"po_id": ref}}, {"tool": "po_lines", "args": {"po_id": ref}}, {"tool": "grn_by_po", "args": {"po_id": ref}}]}
        if n.get("po_found") is False:
            return {"thought": "PO does not exist", "final": {"status": "no_po", "reason": "PO not found in ERP"}}
        acts = []
        if "po_lines" not in n:
            acts.append({"tool": "po_lines", "args": {"po_id": "$notes.po.po_id"}})
        if "grns" not in n:
            acts.append({"tool": "grn_by_po", "args": {"po_id": "$notes.po.po_id"}})
        for g in n.get("grns", []):
            if g not in (n.get("grn_lines") or {}):
                acts.append({"tool": "grn_lines", "args": {"grn_id": g}})
        return {"thought": "collect what is missing", "actions": acts} if acts else {"thought": "all facts collected", "final": {"status": "ok"}}

    # ---- compliance ---------------------------------------------------------------------
    def _compliance_agent(self, st: dict) -> dict:
        n, reg = st["notes"], st["notes"].get("invoice_register") or {}
        acts = []
        if "vendor" not in n:
            acts.append({"tool": "vendor_search", "args": {"query": reg.get("vendor_id")}})
        if "gstin_check" not in n:
            printed = n["invoice"].get("gstin")
            acts.append({"tool": "validate_gstin", "args": {"gstin": printed or "$notes.vendor.gstin", "vendor_master_gstin": "$notes.vendor.gstin"}})
        if "duplicate_count" not in n:
            acts.append({"tool": "invoice_list", "args": {"vendor_id": reg.get("vendor_id"), "invoice_no": reg.get("invoice_no"), "fy": reg.get("fy")}})
        if not n.get("line_checks_done") and n["rule_inputs"].get("grn_found"):
            for ln in n["rule_inputs"]["lines"]:
                if ln.get("po_unit_price") is not None:
                    acts.append({"tool": "check_line_tolerance", "args": {k: ln[k] for k in ("invoice_qty", "invoice_unit_price", "po_unit_price", "received_qty", "gst_rate_pct")}})
        if acts:
            return {"thought": "gather the facts the rules need", "actions": acts}
        keys = ("po_found", "grn_found", "gstin_valid", "duplicate_count", "vendor_blocked", "supplier_state_code", "tax_type_charged", "lines")
        return {"thought": "all facts known; classify", "actions": [{"tool": "classify_exception", "args": {k: f"$notes.rule_inputs.{k}" for k in keys}}]}


# ---- regex reader for the sample invoice layout ------------------------------------------
def _num(s: str):
    m = re.search(r"\d[\d,]*(?:\.\d+)?", s.translate(HINDI_NUM))
    return float(m.group().replace(",", "")) if m else None


def parse_invoice_text(text: str) -> dict:
    lines = text.splitlines()
    out = {"vendor_name": None, "gstin": None, "invoice_no": None, "invoice_date": None, "po_ref": None, "tax_type": None,
           "gst_rate_pct": None, "lines": [], "taxable_value": None, "tax_amount": None, "grand_total": None}
    val = lambda l: re.split(r"\s[:\-]\s+|:\s*", l, maxsplit=1)[-1].strip()  # noqa: E731
    tax = 0.0
    for l in lines:
        low = l.lower()
        if "buyer gstin" in low:
            continue
        g = re.search(r"\b\d{2}[A-Z0-9]{8,13}\b", l)
        if g and out["gstin"] is None and re.search(r"gst|जीएसटी", low):
            out["gstin"] = g.group()
        for part in re.split(r"\s{4,}", l.strip()):
            pl = part.lower()
            if re.search(r"inv\S*\s*no|चालान सं|bill no|inv\. no", pl) and out["invoice_no"] is None:
                out["invoice_no"] = val(part)
            elif re.search(r"^(invoice )?dat|दिनांक", pl) and out["invoice_date"] is None:
                d = re.search(r"(\d{4})-(\d{2})-(\d{2})|(\d{2})[-/.](\d{2})[-/.](\d{4})", part)
                if d:
                    out["invoice_date"] = d.group(0) if d.group(1) else f"{d.group(6)}-{d.group(5)}-{d.group(4)}"
            elif re.search(r"^p[o0]\b|क्रय आदेश|order no|purchase order", pl) and out["po_ref"] is None:
                out["po_ref"] = val(part)
        m = re.match(r"\s*(\d+)[.)]?\s*(?:\|\s*|\s{2,})(.+)", l)
        if m:
            cells = [c.strip() for c in re.split(r"\s*\|\s*|\s{2,}", m.group(2)) if c.strip()]
            if len(cells) >= 5 and re.fullmatch(r"\d{4,8}", cells[1]):
                gst = _num(cells[4]) if len(cells) >= 6 else None
                out["lines"].append({"line_no": int(m.group(1)), "item": cells[0], "qty": _num(cells[2]), "unit_price": _num(cells[3]),
                                     "gst_rate_pct": gst, "amount": _num(cells[-1])})
                continue
        t = re.search(r"(cgst|sgst|igst)[^@]*@\s*([\d.]+)\s*%\s*:\s*(.+)", l, re.I)
        if t:
            kind = t.group(1).upper()
            out["tax_type"] = "IGST" if kind == "IGST" else "CGST_SGST"
            out["gst_rate_pct"] = (out["gst_rate_pct"] or 0) + float(t.group(2)) if kind != "IGST" else float(t.group(2))
            tax += _num(t.group(3)) or 0
        elif re.search(r"taxab|कर योग्य|sub t[o0]ta", low):
            out["taxable_value"] = _num(val(l))
        elif re.search(r"grand|कुल|inv\S+ t[o0]ta[l1]|t[o0]ta[l1] am", low):
            out["grand_total"] = _num(val(l))
    if out["po_ref"] is None:
        m = re.search(r"\bPO[-/ ]\d{4}[-/ ]\d+\b", text)
        out["po_ref"] = m.group() if m else None
    out["tax_amount"] = round(tax, 2) or None
    for l in lines[:4]:
        s = re.sub(r"^(supplier|from|supp\S+)\s*[/\wऀ-ॿ ]*:\s*", "", l.strip(), flags=re.I)
        if s and not re.search(r"invoice|inv0ice|चालान|====|gst", s, re.I):
            out["vendor_name"] = s.split(",")[0].strip()
            break
    return out
