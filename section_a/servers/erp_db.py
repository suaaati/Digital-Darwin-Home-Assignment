"""MCP server: erp_db - purchase orders and goods-receipt notes."""
from __future__ import annotations

import re

from mcp.server.mcpserver import MCPServer

from servers.common import clean_id, rows

mcp = MCPServer("erp_db")


def _norm(s: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(s or "").upper())


@mcp.tool()
def po_get(po_id: str = "", vendor_id: str = "") -> dict:
    """Get a purchase order header by po_id (punctuation and case are ignored, so 'PO 2026/0041' finds 'PO-2026-0041').
    If the invoice shows no PO number, pass vendor_id instead to list that vendor's POs.
    Returns {found, po:{po_id, vendor_id}} or {found, pos:[...]} for a vendor lookup."""
    pid, vid = clean_id(po_id), clean_id(vendor_id)
    if pid:
        hit = [r for r in rows("SELECT po_id, vendor_id FROM pos") if _norm(r["po_id"]) == _norm(pid)]
        return {"found": bool(hit), "po": hit[0] if hit else None, "queried_po_id": pid}
    if vid:
        hit = rows("SELECT po_id, vendor_id FROM pos WHERE UPPER(TRIM(vendor_id)) = UPPER(?) ORDER BY po_id", (vid,))
        return {"found": bool(hit), "pos": hit, "queried_vendor_id": vid}
    return {"found": False, "error": "give po_id or vendor_id", "retryable": False}


@mcp.tool()
def po_lines(po_id: str) -> dict:
    """Get the lines of a purchase order (id punctuation/case ignored): [{po_id, line_no, item, qty, unit_price_inr}]."""
    got = [r for r in rows("SELECT po_id, line_no, item, qty, unit_price_inr FROM po_lines ORDER BY po_id, line_no") if _norm(r["po_id"]) == _norm(po_id)]
    return {"po_id": got[0]["po_id"] if got else clean_id(po_id), "count": len(got), "lines": got}


@mcp.tool()
def grn_by_po(po_id: str) -> dict:
    """List the goods-receipt notes (GRNs) booked against a purchase order. count=0 means nothing was received."""
    got = [r for r in rows("SELECT grn_id, po_id FROM grns ORDER BY grn_id") if _norm(r["po_id"]) == _norm(po_id)]
    return {"po_id": got[0]["po_id"] if got else clean_id(po_id), "count": len(got), "grns": got}


@mcp.tool()
def grn_lines(grn_id: str) -> dict:
    """Get the received quantities of one GRN: [{grn_id, line_no, qty_received}]. line_no is the PO line number."""
    got = [r for r in rows("SELECT grn_id, line_no, qty_received FROM grn_lines ORDER BY grn_id, line_no") if _norm(r["grn_id"]) == _norm(grn_id)]
    return {"grn_id": got[0]["grn_id"] if got else clean_id(grn_id), "count": len(got), "lines": got}


if __name__ == "__main__":
    mcp.run("stdio")
