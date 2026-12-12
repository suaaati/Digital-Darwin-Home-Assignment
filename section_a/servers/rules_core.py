"""Pure AP rule logic for Vridhi Components (no I/O, so it is easy to unit-test).

Rules implemented (from the assignment brief):
  E01 unit price outside +/-2% of PO price       E05 invalid GSTIN
  E02 invoiced qty > received qty                 E06 duplicate invoice no (vendor + FY)
  E03 no GRN (or no PO) found                     E07 blocked vendor
  E04 wrong tax type for supplier state (ours = 27)
Hold codes (pay 0): E03, E05, E06, E07.
Otherwise pay, per line, min(invoiced, received) qty x min(invoiced, PO) unit price, plus GST.
"""
from __future__ import annotations

import re
from decimal import Decimal, ROUND_HALF_UP

OUR_STATE_CODE = "27"
PRICE_TOLERANCE_PCT = Decimal("2")
HOLD_CODES = ("E03", "E05", "E06", "E07")
CODE_TEXT = {
    "E01": "unit price outside +/-2% of PO price",
    "E02": "invoiced quantity exceeds received quantity",
    "E03": "no GRN found for the invoice",
    "E04": "wrong GST type for supplier state",
    "E05": "invalid GSTIN",
    "E06": "duplicate invoice number for this vendor in the financial year",
    "E07": "vendor is blocked",
}
_ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_GSTIN_RE = re.compile(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")
# characters an OCR engine commonly confuses, mapped to one canonical form
_OCR_CANON = str.maketrans({"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "S": "5", "B": "8", "Z": "2", "G": "6"})


def D(x) -> Decimal:
    if isinstance(x, Decimal):
        return x
    if x is None or x == "":
        raise ValueError("missing number")
    return Decimal(str(x).replace(",", "").strip())


def money(x: Decimal) -> float:
    return float(x.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def norm_state(code) -> str | None:
    if code is None:
        return None
    s = re.sub(r"\D", "", str(code))
    return s.zfill(2)[-2:] if s else None


def gstin_check_char(first14: str) -> str:
    """GSTIN check digit: mod-36 Luhn variant over the first 14 characters."""
    total = 0
    for i, ch in enumerate(first14):
        prod = _ALPHABET.index(ch) * (2 if i % 2 else 1)
        total += prod // 36 + prod % 36
    return _ALPHABET[(36 - total % 36) % 36]


def gstin_checksum_ok(gstin: str) -> bool:
    return bool(_GSTIN_RE.match(gstin)) and gstin_check_char(gstin[:14]) == gstin[14]


def ocr_canonical(s: str) -> str:
    return re.sub(r"[^0-9A-Z]", "", (s or "").upper()).translate(_OCR_CANON)


def validate_gstin(gstin: str | None, enforce_checksum: bool = True, reference_gstin: str | None = None) -> dict:
    """Validate a GSTIN. Returns valid flag, the reason and the embedded state code.

    reference_gstin (the vendor-master value) is only used to forgive a pure scan error:
    if the printed value is invalid but differs from a valid master value only by
    OCR look-alike characters (O/0, I/1, S/5, B/8 ...), the master value is accepted.
    """
    raw = (gstin or "").strip()
    g = re.sub(r"[\s\-]", "", raw).upper()
    out = {"gstin": raw or None, "normalized": g or None, "valid": False, "state_code": None,
           "reason": "", "checksum_enforced": enforce_checksum, "corrected_from_master": False}

    def _check(v: str) -> str:
        if not v:
            return "GSTIN is missing"
        if len(v) != 15:
            return f"GSTIN must have 15 characters, found {len(v)}"
        if not _GSTIN_RE.match(v):
            return "GSTIN format is wrong (expected 2-digit state, 10-char PAN, entity, Z, check char)"
        if not 1 <= int(v[:2]) <= 38 and v[:2] not in ("97", "99"):
            return f"GSTIN state code {v[:2]} does not exist"
        if enforce_checksum and gstin_check_char(v[:14]) != v[14]:
            return "GSTIN check character does not match"
        return ""

    reason = _check(g)
    if reason and reference_gstin:
        ref = re.sub(r"[\s\-]", "", reference_gstin).upper()
        if not _check(ref) and g and ocr_canonical(g) == ocr_canonical(ref):
            out.update(valid=True, state_code=ref[:2], normalized=ref, corrected_from_master=True,
                       reason="printed GSTIN had scan errors; matches the valid vendor-master GSTIN")
            return out
    out["valid"] = not reason
    out["reason"] = reason or "GSTIN format and check character are valid"
    if len(g) >= 2 and g[:2].isdigit():
        out["state_code"] = g[:2]
    return out


def check_line_tolerance(invoice_qty, invoice_unit_price, po_unit_price, received_qty, gst_rate_pct=0) -> dict:
    """Check one invoice line against its PO line and received quantity."""
    iq, ip = D(invoice_qty), D(invoice_unit_price)
    codes: list[str] = []
    out: dict = {"codes": codes}
    if po_unit_price is None:
        codes.append("E01")
        out.update(price_ok=False, price_deviation_pct=None, note="no matching PO line, so no agreed price")
        pay_price = Decimal(0)
    else:
        pp = D(po_unit_price)
        dev = (ip - pp) / pp * 100 if pp else Decimal(0)
        price_ok = abs(dev) <= PRICE_TOLERANCE_PCT
        if not price_ok:
            codes.append("E01")
        out.update(price_ok=price_ok, price_deviation_pct=float(dev.quantize(Decimal("0.01"))))
        pay_price = min(ip, pp)
    rq = D(received_qty if received_qty is not None else 0)
    qty_ok = iq <= rq
    if not qty_ok:
        codes.append("E02")
    pay_qty = min(iq, rq)
    base = pay_qty * pay_price
    gst = base * D(gst_rate_pct or 0) / 100
    out.update(qty_ok=qty_ok, payable_qty=float(pay_qty), payable_unit_price=float(pay_price),
               payable_base_inr=money(base), payable_gst_inr=money(gst), payable_total_inr=money(base + gst))
    out["_base"], out["_gst"] = base, gst
    return out


def expected_tax_type(supplier_state_code) -> str | None:
    s = norm_state(supplier_state_code)
    if s is None:
        return None
    return "CGST_SGST" if s == OUR_STATE_CODE else "IGST"


def classify_exception(po_found, grn_found, gstin_valid, duplicate_count, vendor_blocked,
                       supplier_state_code, tax_type_charged, lines) -> dict:
    """Combine all checks into exception codes, match status and the amount to pay."""
    codes: set[str] = set()
    notes: list[str] = []
    line_results = []
    base_total, gst_total = Decimal(0), Decimal(0)
    have_grn = bool(po_found) and bool(grn_found)
    for ln in (lines or []) if po_found else []:
        r = check_line_tolerance(ln.get("invoice_qty"), ln.get("invoice_unit_price"), ln.get("po_unit_price"),
                                 ln.get("received_qty") if have_grn else ln.get("invoice_qty"),
                                 ln.get("gst_rate_pct") or 0)
        lc = list(r["codes"])
        codes.update(lc)
        base_total += r.pop("_base")
        gst_total += r.pop("_gst")
        line_results.append({"line_no": ln.get("line_no"), "codes": lc, **{k: v for k, v in r.items() if k != "codes"}})
        for c in lc:
            if c == "E01":
                dev = r.get("price_deviation_pct")
                notes.append(f"Line {ln.get('line_no')}: " + (f"price differs from PO by {dev}%" if dev is not None else "no matching PO line"))
            if c == "E02":
                notes.append(f"Line {ln.get('line_no')}: invoiced {float(ln.get('invoice_qty')):g} but received {float(ln.get('received_qty') or 0):g}")
    if not po_found:
        codes.add("E03"); notes.append("No purchase order found, so no GRN")
    elif not grn_found:
        codes.add("E03"); notes.append("No goods-receipt note found for the PO")
    exp_tax = expected_tax_type(supplier_state_code)
    if exp_tax and tax_type_charged and tax_type_charged != exp_tax:
        codes.add("E04"); notes.append(f"Supplier state {norm_state(supplier_state_code)} should charge {exp_tax}, invoice charges {tax_type_charged}")
    elif exp_tax and not tax_type_charged:
        notes.append("Tax type could not be read from the invoice")
    if not gstin_valid:
        codes.add("E05"); notes.append("Supplier GSTIN is invalid")
    if int(duplicate_count or 0) > 1:
        codes.add("E06"); notes.append(f"Invoice number appears {int(duplicate_count)} times for this vendor and year")
    if vendor_blocked:
        codes.add("E07"); notes.append("Vendor is blocked")
    hold = any(c in codes for c in HOLD_CODES)
    if not have_grn:
        match_status = "not_matched"
    elif codes & {"E01", "E02"}:
        match_status = "partial"
    else:
        match_status = "matched"
    payable = Decimal(0) if hold else base_total + gst_total
    ordered = sorted(codes)
    return {"exception_codes": ordered, "match_status": match_status, "hold": hold,
            "payable_amount_inr": money(payable), "payable_base_inr": money(Decimal(0) if hold else base_total),
            "payable_gst_inr": money(Decimal(0) if hold else gst_total), "expected_tax_type": exp_tax,
            "tax_type_charged": tax_type_charged, "line_results": line_results,
            "explanations": notes, "code_meanings": {c: CODE_TEXT[c] for c in ordered}}
