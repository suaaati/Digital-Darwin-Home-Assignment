"""MCP server: ap_rules - GST and accounts-payable rules of Vridhi Components (state code 27)."""
from __future__ import annotations

import os
from typing import Any

from mcp.server.mcpserver import MCPServer

from servers import rules_core
from servers.common import rows

mcp = MCPServer("ap_rules")
_CHECKSUM_MODE: bool | None = None


def checksum_enforced() -> bool:
    """GSTIN_CHECKSUM=on|off|auto. auto (default) looks at the vendor master once: if most
    well-formed GSTINs there carry a correct check character, the data set uses real check
    characters and a wrong one is an error; if almost none do, the data is synthetic without
    check characters and only the format is validated."""
    global _CHECKSUM_MODE
    if _CHECKSUM_MODE is None:
        mode = os.environ.get("GSTIN_CHECKSUM", "auto").lower()
        if mode in ("on", "off"):
            _CHECKSUM_MODE = mode == "on"
        else:
            try:
                gs = [str(r["gstin"] or "").strip().upper() for r in rows("SELECT gstin FROM vendors")]
                shaped = [g for g in gs if rules_core._GSTIN_RE.match(g)]
                ok = sum(rules_core.gstin_checksum_ok(g) for g in shaped)
                _CHECKSUM_MODE = bool(shaped) and ok / len(shaped) >= 0.5
            except Exception:
                _CHECKSUM_MODE = True
    return _CHECKSUM_MODE


@mcp.tool()
def validate_gstin(gstin: str, vendor_master_gstin: str = "") -> dict:
    """Validate a supplier GSTIN (15 characters: 2-digit state code, 10-character PAN, entity code, 'Z',
    check character). Pass the GSTIN printed on the invoice; optionally also pass the vendor-master GSTIN so a
    pure scan error (O/0, I/1, S/5, B/8) is not reported as invalid. Returns {valid, reason, state_code}.
    valid=false means exception E05."""
    return rules_core.validate_gstin(gstin, checksum_enforced(), vendor_master_gstin or None)


@mcp.tool()
def check_line_tolerance(invoice_qty: float, invoice_unit_price: float, po_unit_price: float,
                         received_qty: float, gst_rate_pct: float = 0) -> dict:
    """Check ONE invoice line. E01 if the invoice unit price is outside +/-2% of the PO unit price.
    E02 if the invoiced quantity is more than the received quantity (sum over all GRNs of the PO line).
    Also returns what may be paid for the line: min(invoiced, received) qty x min(invoice, PO) price, plus GST."""
    r = rules_core.check_line_tolerance(invoice_qty, invoice_unit_price, po_unit_price, received_qty, gst_rate_pct)
    return {k: v for k, v in r.items() if not k.startswith("_")}


@mcp.tool()
def classify_exception(po_found: bool, grn_found: bool, gstin_valid: bool, duplicate_count: int,
                       vendor_blocked: bool, supplier_state_code: str, tax_type_charged: str = "",
                       lines: list[dict[str, Any]] | None = None) -> dict:
    """Final decision for one invoice. Give ALL facts:
    po_found, grn_found, gstin_valid (from validate_gstin), duplicate_count (rows in the invoice register with the
    same vendor_id + invoice_no + fy, including this invoice), vendor_blocked (vendor master), supplier_state_code
    (vendor master), tax_type_charged ('CGST_SGST' or 'IGST' as charged on the invoice) and lines, a list of
    {line_no, invoice_qty, invoice_unit_price, po_unit_price, received_qty, gst_rate_pct}.
    Returns exception_codes (E01..E07), match_status (matched | partial | not_matched), hold and payable_amount_inr.
    E03/E05/E06/E07 hold the invoice (pay 0)."""
    tt = (tax_type_charged or "").strip().upper().replace("+", "_").replace("/", "_").replace(" ", "")
    tt = {"CGST_SGST": "CGST_SGST", "CGSTSGST": "CGST_SGST", "SGST_CGST": "CGST_SGST", "IGST": "IGST"}.get(tt)
    return rules_core.classify_exception(po_found, grn_found, gstin_valid, duplicate_count, vendor_blocked,
                                         supplier_state_code, tt, lines or [])


if __name__ == "__main__":
    mcp.run("stdio")
