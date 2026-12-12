from servers import rules_core as rc


def test_gstin_known_valid_and_checksum():
    assert rc.validate_gstin("27AAPFU0939F1ZV")["valid"] is True
    assert rc.validate_gstin("27AAPFU0939F1ZX")["valid"] is False          # wrong check character
    assert rc.validate_gstin("27AAPFU0939F1ZX", enforce_checksum=False)["valid"] is True
    assert rc.validate_gstin("27AAPFU0939F1")["valid"] is False            # too short
    assert rc.validate_gstin("")["valid"] is False
    assert rc.validate_gstin("27 AAPFU 0939F 1ZV")["state_code"] == "27"


def test_gstin_scan_error_forgiven_only_against_valid_master():
    r = rc.validate_gstin("27AAPFUO939F1ZV", reference_gstin="27AAPFU0939F1ZV")   # letter O instead of zero
    assert r["valid"] and r["corrected_from_master"]
    assert rc.validate_gstin("27AAPFUO939F1ZV")["valid"] is False


def test_price_tolerance_boundaries():
    ok = rc.check_line_tolerance(10, 102.00, 100, 10)
    assert ok["price_ok"] and ok["codes"] == []                              # exactly +2% is allowed
    assert rc.check_line_tolerance(10, 102.01, 100, 10)["codes"] == ["E01"]
    assert rc.check_line_tolerance(10, 97.99, 100, 10)["codes"] == ["E01"]
    assert rc.check_line_tolerance(10, 98.00, 100, 10)["codes"] == []


def test_quantity_and_payable_use_the_lower_values():
    r = rc.check_line_tolerance(10, 110, 100, 8, 18)
    assert r["codes"] == ["E01", "E02"]
    assert r["payable_base_inr"] == 800.0 and r["payable_gst_inr"] == 144.0 and r["payable_total_inr"] == 944.0
    r = rc.check_line_tolerance(5, 90, 100, 8, 18)                           # under-billed: pay what was invoiced
    assert r["payable_base_inr"] == 450.0 and "E02" not in r["codes"]


LINE = {"line_no": 1, "invoice_qty": 10, "invoice_unit_price": 100, "po_unit_price": 100, "received_qty": 10, "gst_rate_pct": 18}


def classify(**kw):
    base = dict(po_found=True, grn_found=True, gstin_valid=True, duplicate_count=1, vendor_blocked=False,
                supplier_state_code="27", tax_type_charged="CGST_SGST", lines=[dict(LINE)])
    base.update(kw)
    return rc.classify_exception(**base)


def test_clean_invoice_is_matched_and_paid_in_full():
    r = classify()
    assert r["exception_codes"] == [] and r["match_status"] == "matched" and r["payable_amount_inr"] == 1180.0


def test_hold_codes_pay_zero():
    assert classify(grn_found=False)["exception_codes"] == ["E03"]
    assert classify(grn_found=False)["match_status"] == "not_matched"
    for kw, code in ((dict(gstin_valid=False), "E05"), (dict(duplicate_count=2), "E06"), (dict(vendor_blocked=True), "E07"),
                     (dict(po_found=False, grn_found=False), "E03")):
        r = classify(**kw)
        assert code in r["exception_codes"] and r["payable_amount_inr"] == 0.0 and r["hold"]


def test_tax_type_rule_e04_does_not_hold_payment():
    r = classify(tax_type_charged="IGST")
    assert r["exception_codes"] == ["E04"] and r["payable_amount_inr"] == 1180.0 and r["match_status"] == "matched"
    assert classify(supplier_state_code="29", tax_type_charged="IGST")["exception_codes"] == []
    assert classify(supplier_state_code="29")["exception_codes"] == ["E04"]
    assert classify(supplier_state_code=7, tax_type_charged="IGST")["exception_codes"] == []


def test_partial_match():
    r = classify(lines=[dict(LINE, invoice_qty=12), dict(LINE, line_no=2, invoice_unit_price=105)])
    assert r["exception_codes"] == ["E01", "E02"] and r["match_status"] == "partial"
    assert r["payable_amount_inr"] == 2360.0


def test_invoice_store_is_tolerant_about_fy_and_invoice_numbers(monkeypatch):
    monkeypatch.setenv("DATA_DB", "data/vridhi.db")
    monkeypatch.setenv("DOCS_DIR", "data/docs")
    from servers import invoice_store as st
    row = st.rows("SELECT * FROM invoices ORDER BY invoice_id LIMIT 1")[0]
    for fy in ("2026-27", "2026-2027", "FY 2026/27", "26-27"):
        got = st.invoice_list(vendor_id=row["vendor_id"], invoice_no=row["invoice_no"].lower(), fy=fy)
        assert got["count"] >= 1 and row["invoice_id"] in [i["invoice_id"] for i in got["invoices"]]
    assert st.invoice_list(vendor_id=row["vendor_id"], fy="2025-26")["count"] == 0
    assert st.invoice_get_text(row["invoice_id"])["found"] is True
    assert st.invoice_get_text("INV-9999")["found"] is False
    assert st.invoice_get_text("../etc/passwd")["found"] is False
