"""MCP server: invoice_store - invoice register, scanned invoice texts and the vendor master."""
from __future__ import annotations

import difflib
import re

from mcp.server.mcpserver import MCPServer

from servers.common import clean_id, docs_dir, rows

mcp = MCPServer("invoice_store")


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s or "").lower())


def _norm_fy(s: str) -> str:
    """'2026-27', '2026-2027', 'FY 2026/27', '26-27' -> '2026-27' (unknown shapes are returned unchanged)."""
    m = re.search(r"(\d{4}|\d{2})\D+(\d{4}|\d{2})", str(s or ""))
    if not m:
        return str(s or "").strip().upper()
    a, b = m.group(1), m.group(2)
    return f"{a if len(a) == 4 else '20' + a}-{b[-2:]}"


@mcp.tool()
def invoice_list(vendor_id: str = "", invoice_no: str = "", fy: str = "", status: str = "",
                 invoice_id: str = "", limit: int = 25) -> dict:
    """List rows of the invoice register. Every filter is optional and they are combined with AND.
    Use vendor_id + invoice_no + fy to count duplicates of an invoice number (count > 1 means duplicate).
    Use vendor_id alone to see all invoices of one vendor. invoice_no matching ignores case and punctuation;
    fy is written like 2026-27 (2026-2027 is understood too).
    Returns {count, invoices:[{invoice_id, vendor_id, invoice_no, fy, status, has_text}]}."""
    sql, params = "SELECT invoice_id, vendor_id, invoice_no, fy, status FROM invoices WHERE 1=1", []
    for col, val in (("vendor_id", vendor_id), ("status", status), ("invoice_id", invoice_id)):
        if clean_id(val):
            sql += f" AND UPPER(TRIM({col})) = UPPER(?)"
            params.append(clean_id(val))
    found = rows(sql + " ORDER BY invoice_id", tuple(params))
    if clean_id(fy):                                    # '2026-27' and '2026-2027' are the same year
        found = [r for r in found if _norm_fy(r["fy"]) == _norm_fy(fy)]
    if clean_id(invoice_no):
        found = [r for r in found if _norm(r["invoice_no"]) == _norm(invoice_no)]
    for r in found:
        r["has_text"] = (docs_dir() / f"{r['invoice_id']}.txt").exists()
    return {"count": len(found), "invoices": found[: max(1, int(limit))], "truncated": len(found) > int(limit)}


@mcp.tool()
def invoice_get_text(invoice_id: str) -> dict:
    """Get the scanned text of one invoice (file <invoice_id>.txt) together with its register row
    (invoice_id, vendor_id, invoice_no, fy, status). invoice_id is OUR id from the register (as returned by
    invoice_list); a supplier invoice number is accepted only if exactly one register row has it.
    found=false if the invoice is not in the register;
    text_available=false if the register row exists but no scanned text file is available."""
    iid = clean_id(invoice_id)
    if not iid or "/" in iid or "\\" in iid or ".." in iid:
        return {"found": False, "invoice_id": iid, "reason": "invalid invoice id"}
    reg = rows("SELECT invoice_id, vendor_id, invoice_no, fy, status FROM invoices WHERE UPPER(TRIM(invoice_id)) = UPPER(?)", (iid,))
    if not reg:      # not one of our ids: maybe the caller passed the supplier's invoice number
        by_no = [r for r in rows("SELECT invoice_id, vendor_id, invoice_no, fy, status FROM invoices") if _norm(r["invoice_no"]) == _norm(iid)]
        if len(by_no) == 1:
            reg = by_no
        elif len(by_no) > 1:
            return {"found": False, "invoice_id": iid, "reason": "this is a supplier invoice number used by several register rows",
                    "candidates": [r["invoice_id"] for r in by_no]}
    path = docs_dir() / f"{(reg[0]['invoice_id'] if reg else iid)}.txt"
    text = path.read_text(encoding="utf-8", errors="replace") if path.exists() else None
    if not reg and text is None:
        return {"found": False, "invoice_id": iid, "reason": "invoice id is not in the register and has no text file"}
    return {"found": True, "invoice_id": reg[0]["invoice_id"] if reg else iid, "register": reg[0] if reg else None,
            "text_available": text is not None, "text": text}


@mcp.tool()
def vendor_search(query: str, limit: int = 8) -> dict:
    """Search the vendor master by vendor_id (exact), GSTIN (exact) or name (fuzzy, tolerates scan errors).
    Returns {count, vendors:[{vendor_id, name, gstin, state_code, blocked, score}]} best match first.
    blocked is 1 for a blocked vendor. score 1.0 is an exact id/GSTIN match."""
    q = clean_id(query)
    allv = rows("SELECT vendor_id, name, gstin, state_code, blocked FROM vendors")
    nq, out = _norm(q), []
    for v in allv:
        if _norm(v["vendor_id"]) == nq or (v["gstin"] and _norm(v["gstin"]) == nq):
            score = 1.0
        else:
            nn = _norm(v["name"])
            score = difflib.SequenceMatcher(None, nq, nn).ratio()
            if nq and nq in nn:
                score = max(score, 0.9)
            toks = [t for t in re.split(r"\W+", q.lower()) if len(t) > 2]
            if toks and all(t in v["name"].lower() for t in toks):
                score = max(score, 0.88)
        if score >= 0.6:
            out.append({**v, "score": round(score, 3)})
    out.sort(key=lambda v: (-v["score"], v["vendor_id"]))
    return {"count": len(out), "vendors": out[: max(1, int(limit))]}


if __name__ == "__main__":
    mcp.run("stdio")
