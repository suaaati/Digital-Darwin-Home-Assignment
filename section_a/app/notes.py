"""Shared case notes (a small blackboard) and the JSON hand-off message between agents.

Agents never pass Python objects to each other. They pass a hand-off message
{"from", "to", "goal", "inputs"} and read/write facts in the shared notes of the case.
Every successful tool result is digested into the notes by `digest`, so an agent can
refer to a fact as "$notes.<path>" instead of re-typing numbers.
"""
from __future__ import annotations

import difflib
import re
from typing import Any

from app.jsonutil import to_number


MISSING = object()


def handoff(sender: str, to: str, goal: str, inputs: dict) -> dict:
    return {"from": sender, "to": to, "goal": goal, "inputs": inputs}


def _norm(s) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(s or "").upper())


def _fy(s) -> str:
    """'2026-2027', 'FY 2026/27', '26-27' -> '2026-27'."""
    m = re.search(r"(\d{4}|\d{2})\D+(\d{4}|\d{2})", str(s or ""))
    return f"{m.group(1) if len(m.group(1)) == 4 else '20' + m.group(1)}-{m.group(2)[-2:]}" if m else _norm(s)


class CaseNotes:
    def __init__(self, case_id: str, request_text: str):
        self.data: dict[str, Any] = {"case_id": case_id, "request": request_text}
        self.handoffs: list[dict] = []
        self.tools_called: list[str] = []
        self.log: list[str] = []

    # ---- generic access -----------------------------------------------------------
    def get(self, path: str, default=None):
        cur: Any = self.data
        for part in path.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
                cur = cur[int(part)]
            else:
                return default
        return cur

    def set(self, key: str, value) -> None:
        self.data[key] = value

    def lookup(self, ref: str, view: dict | None = None):
        """Resolve "$notes.a.b", "$notes.a[0].b" or "STATE.notes.a.b". The agent's own view of the notes (what it was
        shown as STATE.notes) is searched first, then the full notes. Returns MISSING if the path does not exist."""
        path = re.sub(r"^\$?(STATE\.)?notes\.?", "", ref.strip(), flags=re.I)
        parts = [p for p in re.split(r"[.\[\]]+", path) if p != ""]
        for scope in ({**(view or {}), "rule_inputs": self.rule_inputs()}, self.data):
            cur: Any = scope
            for part in parts:
                if isinstance(cur, dict) and part in cur:
                    cur = cur[part]
                elif isinstance(cur, list) and part.lstrip("-").isdigit() and -len(cur) <= int(part) < len(cur):
                    cur = cur[int(part)]
                else:
                    cur = MISSING
                    break
            if cur is not MISSING and parts:
                return cur
        return MISSING

    def resolve_refs(self, value, view: dict | None = None, missing: list | None = None):
        """Replace "$notes.<path>" strings (anywhere inside args) with the value from the notes.
        Paths that do not exist are collected in `missing` and replaced by None."""
        if isinstance(value, str) and re.match(r"^\$?(STATE\.)?notes\b", value.strip(), flags=re.I) and value.strip()[0] in "$S":
            got = self.lookup(value, view)
            if got is MISSING:
                if missing is not None:
                    missing.append(value)
                return None
            return got
        if isinstance(value, dict):
            return {k: self.resolve_refs(v, view, missing) for k, v in value.items()}
        if isinstance(value, list):
            return [self.resolve_refs(v, view, missing) for v in value]
        return value

    # ---- turning tool results into facts --------------------------------------------
    def digest(self, tool: str, args: dict, res: dict) -> None:
        self.tools_called.append(tool)
        if not isinstance(res, dict) or res.get("error"):
            return
        d = self.data
        if tool == "invoice_get_text":
            d["invoice"] = {"found": bool(res.get("found")), "invoice_id": res.get("invoice_id"),
                            "register": res.get("register"), "text_available": bool(res.get("text_available")),
                            "reason": res.get("reason")}
            d["invoice_text"] = res.get("text")
        elif tool == "vendor_search":
            d["vendor_candidates"] = res.get("vendors", [])
            vid = self.get("invoice.register.vendor_id")
            for v in res.get("vendors", []):
                if vid and _norm(v.get("vendor_id")) == _norm(vid):
                    d["vendor"] = v
        elif tool == "invoice_list":
            reg = self.get("invoice.register") or {}
            if reg and args.get("vendor_id") and args.get("invoice_no") and _norm(args["vendor_id"]) == _norm(reg.get("vendor_id")) \
                    and _norm(args["invoice_no"]) == _norm(reg.get("invoice_no")) and _fy(args.get("fy") or reg.get("fy")) == _fy(reg.get("fy")):
                d["duplicate_count"] = int(res.get("count", 0))
                d["duplicate_ids"] = [i["invoice_id"] for i in res.get("invoices", [])]
            else:
                d["invoice_candidates"] = res.get("invoices", [])
        elif tool == "po_get":
            if "pos" in res:
                d["vendor_pos"] = res.get("pos") or []
            else:
                d["po_found"] = bool(res.get("found"))
                d["po"] = res.get("po")
        elif tool == "po_lines":
            if self.get("po") is None or _norm(res.get("po_id")) == _norm(self.get("po.po_id")):
                d["po_lines"] = res.get("lines", [])
        elif tool == "grn_by_po":
            if self.get("po") is None or _norm(res.get("po_id")) == _norm(self.get("po.po_id")):
                d["grns"] = [g["grn_id"] for g in res.get("grns", [])]
        elif tool == "grn_lines":
            d.setdefault("grn_lines", {})[res.get("grn_id")] = res.get("lines", [])
        elif tool == "validate_gstin":
            d["gstin_check"] = {k: res.get(k) for k in ("gstin", "valid", "reason", "state_code", "corrected_from_master")}
        elif tool == "check_line_tolerance":
            d.setdefault("line_checks", []).append({"args": args, "result": res})
        elif tool == "classify_exception":
            if "exception_codes" in res:
                d["decision"] = res
                d["decision_args"] = args

    # ---- derived views ---------------------------------------------------------------
    def build_line_table(self, mapping: dict | None = None) -> list[dict]:
        """Join invoice lines to PO lines (by item text, then line number) and add received quantities."""
        inv_lines = self.get("extracted.lines") or []
        po_lines = self.get("po_lines") or []
        received: dict[int, float] = {}
        for lines in (self.get("grn_lines") or {}).values():
            for gl in lines:
                received[int(gl["line_no"])] = received.get(int(gl["line_no"]), 0.0) + float(gl["qty_received"] or 0)
        used: set[int] = set()
        table, uncertain = [], False
        header_rate = to_number(self.get("extracted.gst_rate_pct"))
        for idx, il in enumerate(inv_lines):
            best, score = None, 0.0
            forced = (mapping or {}).get(str(il.get("line_no")))
            for pl in po_lines:
                if int(pl["line_no"]) in used:
                    continue
                if forced is not None:
                    s = 1.0 if int(pl["line_no"]) == int(forced) else 0.0
                else:
                    s = difflib.SequenceMatcher(None, _norm(il.get("item")), _norm(pl["item"])).ratio()
                if s > score:
                    best, score = pl, s
            if best is not None and score < 0.6:            # weak text match: fall back to the same position
                same = [pl for pl in po_lines if int(pl["line_no"]) == int(il.get("line_no") or idx + 1) and int(pl["line_no"]) not in used]
                uncertain = True
                best = same[0] if same and len(inv_lines) == len(po_lines) else None
            if best is not None:
                used.add(int(best["line_no"]))
                if score < 0.8:
                    uncertain = True
            rate = to_number(il.get("gst_rate_pct"))
            table.append({"line_no": il.get("line_no") or idx + 1, "item": il.get("item"),
                          "invoice_qty": to_number(il.get("qty")), "invoice_unit_price": to_number(il.get("unit_price")),
                          "po_line_no": best["line_no"] if best else None, "po_item": best["item"] if best else None,
                          "po_unit_price": best["unit_price_inr"] if best else None,
                          "received_qty": received.get(int(best["line_no"]), 0.0) if best else 0.0,
                          "gst_rate_pct": rate if rate is not None else (header_rate or 0.0),
                          "match_score": round(score, 2)})
        self.data["line_table"] = table
        self.data["line_match_uncertain"] = uncertain
        return table

    def rule_inputs(self) -> dict:
        """Exactly the arguments of ap_rules.classify_exception; null means 'not known yet'."""
        po_found = self.get("po_found")
        grns = self.get("grns")
        lines = [{k: r[k] for k in ("line_no", "invoice_qty", "invoice_unit_price", "po_unit_price", "received_qty", "gst_rate_pct")}
                 for r in (self.get("line_table") or [])]
        blocked = self.get("vendor.blocked")
        return {"po_found": po_found,
                "grn_found": (False if po_found is False else (len(grns) > 0 if grns is not None else None)),
                "gstin_valid": self.get("gstin_check.valid"),
                "duplicate_count": self.get("duplicate_count"),
                "vendor_blocked": None if blocked is None else bool(int(blocked)),
                "supplier_state_code": self.get("vendor.state_code"),
                "tax_type_charged": self.get("extracted.tax_type") or "",
                "lines": lines}
