"""Generate the made-up Vridhi Components data set (deterministic, seed 2026).

Writes  data/vridhi.db        SQLite database in the exact schema from the brief
        data/docs/<id>.txt    scanned-style invoice texts (mixed Hindi + English labels, scan noise)
        data/ground_truth.json  expected answer per invoice (computed here, independent of the agents)
        data/cases.jsonl      sample input for `python -m app.run`
        data/eval_cases.jsonl 20 test cases with expected answers

Run:  python data/generate_data.py
"""
from __future__ import annotations

import json
import random
import sqlite3
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from servers.rules_core import gstin_check_char  # noqa: E402

R = random.Random(2026)
OUR_STATE = "27"
STATES = {"27": "Maharashtra", "24": "Gujarat", "29": "Karnataka", "33": "Tamil Nadu", "07": "Delhi",
          "06": "Haryana", "09": "Uttar Pradesh", "23": "Madhya Pradesh", "36": "Telangana", "19": "West Bengal"}
CITY = {"27": ["Pune", "Nashik", "Aurangabad", "Kolhapur"], "24": ["Rajkot", "Ahmedabad", "Vadodara"],
        "29": ["Bengaluru", "Hosur Road", "Belagavi"], "33": ["Chennai", "Coimbatore", "Hosur"], "07": ["New Delhi"],
        "06": ["Gurugram", "Faridabad", "Manesar"], "09": ["Noida", "Kanpur"], "23": ["Indore", "Pithampur"],
        "36": ["Hyderabad"], "19": ["Kolkata", "Howrah"]}
NAME_A = ["Shree Sai", "Sharma", "Balaji", "Om Shakti", "Mahalaxmi", "Kaveri", "Gupta", "Trimurti", "Sharma & Sons",
          "Ganesh", "Patel", "Deccan", "Sahyadri", "Jai Bharat", "Verma", "Annapurna", "Konkan", "Narmada", "Reddy",
          "Singh", "Laxmi", "Shivam", "Tirupati", "Sundaram", "Bhagwati", "Vishwakarma", "Arihant", "Navkar", "Iyer", "Chowdhury"]
NAME_B = ["Forgings", "Auto Components", "Precision Works", "Castings", "Engineering", "Rubber Industries",
          "Fasteners", "Bearings", "Auto Electricals", "Springs", "Tools & Dies", "Polymers", "Steel Traders", "Gaskets"]
NAME_C = ["Pvt Ltd", "LLP", "Pvt. Ltd.", "& Co.", "Industries", "Enterprises"]
ITEMS = [("Brake Pad Set BP-220", 455), ("Clutch Plate CP-180", 1280), ("Oil Filter OF-12", 118), ("Air Filter AF-30", 215),
         ("Wheel Bearing WB-6204", 342), ("Piston Ring Set PR-77", 890), ("Spark Plug SP-9", 96), ("Timing Belt TB-102", 640),
         ("Shock Absorber SA-45", 1575), ("Radiator Hose RH-8", 185), ("Fuel Pump FP-310", 2240), ("Gasket Kit GK-21", 410),
         ("Hex Bolt M10x40 (box 100)", 380), ("Steering Rack Boot SR-5", 265), ("Wiper Motor WM-14", 1340),
         ("Alternator Belt AB-66", 298), ("Head Lamp Assy HL-2", 1890), ("Tie Rod End TR-19", 520), ("Disc Rotor DR-260", 1420),
         ("Engine Mount EM-3", 760), ("Ball Joint BJ-11", 468), ("CV Joint Boot CV-7", 154), ("Leaf Spring LS-900", 3150),
         ("Horn Relay HR-12V", 88), ("Fuel Injector FI-4", 2760), ("Brake Drum BD-280", 1680), ("Bush Kit BK-16", 232),
         ("Thermostat Valve TV-82", 348), ("Drive Shaft DS-41", 4280), ("Silencer Clamp SC-50", 64)]
HSN = ["8708", "87083000", "8421", "84212300", "8482", "8409", "8511", "4010", "87088000", "4009", "8413", "8484", "7318"]


def q2(x) -> Decimal:
    return Decimal(str(x)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def make_gstin(state: str, bad: str | None = None) -> str:
    L = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    pan = "".join(R.choice(L) for _ in range(3)) + R.choice("CPFH") + R.choice(L) + f"{R.randint(0, 9999):04d}" + R.choice(L)
    body = state + pan + "1Z"
    chk = gstin_check_char(body)
    if bad == "checksum":
        chk = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"[("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ".index(chk) + 7) % 36]
    g = body + chk
    if bad == "format":
        g = g[:11] + g[13:]          # 13 characters only
    return g


# ---------- scan-noise helpers -------------------------------------------------------------
CONFUSE = {"O": "0", "o": "0", "l": "1", "I": "l", "S": "5", "B": "8", "e": "c", "a": "o", "m": "rn", "i": "1"}


def noisy(word: str, p: float) -> str:
    out = []
    for ch in word:
        if ch in CONFUSE and R.random() < p:
            out.append(CONFUSE[ch])
        else:
            out.append(ch)
    return "".join(out)


def noisy_label(text: str, level: float) -> str:
    """Scan noise on label words only (never on values)."""
    words = [noisy(w, level) if w.isascii() and w.isalpha() and len(w) > 3 else w for w in text.split(" ")]
    s = " ".join(words)
    if R.random() < level * 2:
        s = s.replace(" ", "  ", 1)
    return s


LBL = {  # each label: list of variants (English, Hindi or mixed)
    "invoice": ["TAX INVOICE", "Tax Invoice / कर चालान", "कर चालान (TAX INVOICE)", "TAX INVOICE - Original for Recipient"],
    "inv_no": ["Invoice No.", "Invoice No / चालान सं.", "चालान संख्या", "Inv. No", "Bill No / बिल नं."],
    "date": ["Date", "Invoice Date / दिनांक", "दिनांक", "Dated"],
    "po": ["PO No.", "PO Ref / क्रय आदेश सं.", "क्रय आदेश संख्या", "Buyer's Order No.", "Purchase Order"],
    "gstin": ["GSTIN", "GSTIN/UIN", "जीएसटीआईएन", "GST No. / जीएसटी नं."],
    "state": ["State Code", "State Code / राज्य कोड", "राज्य कोड"],
    "taxable": ["Taxable Value", "Taxable Value / कर योग्य मूल्य", "कर योग्य मूल्य", "Sub Total"],
    "total": ["Grand Total", "Grand Total / कुल योग", "कुल योग", "Invoice Total (INR)", "Total Amount / कुल राशि"],
    "cgst": ["CGST", "CGST / केंद्रीय कर", "केंद्रीय कर (CGST)"],
    "sgst": ["SGST", "SGST / राज्य कर", "राज्य कर (SGST)"],
    "igst": ["IGST", "IGST / एकीकृत कर", "एकीकृत कर (IGST)"],
    "buyer": ["Bill To", "Buyer / क्रेता", "क्रेता (Bill To)", "Consignee"],
    "supplier": ["Supplier", "Supplier / आपूर्तिकर्ता", "From"],
}
HEAD = {"sr": ["Sr", "S.No", "क्र."], "item": ["Description", "Item / विवरण", "विवरण", "Particulars"], "hsn": ["HSN", "HSN/SAC"],
        "qty": ["Qty", "Qty / मात्रा", "मात्रा", "Quantity"], "rate": ["Rate", "Rate / दर", "दर (Rs)", "Unit Price"],
        "gst": ["GST%", "Tax %", "कर %"], "amt": ["Amount", "Amount / राशि", "राशि"]}
BUYER = "Vridhi Components Pvt Ltd, Gat No. 212, Chakan MIDC, Pune 410501"
BUYER_GSTIN = "27AAECV4821M1Z" + gstin_check_char("27AAECV4821M1Z")


def fmt_money(x: Decimal, style: int) -> str:
    s = f"{x:,.2f}" if style != 2 else f"{x:.2f}"
    return ("Rs. " if style == 1 else "") + s


def render_invoice(inv: dict, vendor: dict, level: float) -> str:
    """Render one invoice as scanned text. Layout, labels and separators vary per invoice."""
    lay = R.randrange(4)
    sep = ["   ", " | ", "    ", "  "][lay]
    pick = lambda k: noisy_label(R.choice(LBL[k]), level)  # noqa: E731
    kv = lambda k, v: f"{pick(k)}{R.choice([': ', ' : ', ' - ', ':  '])}{v}"  # noqa: E731
    d = inv["date"]
    date_s = R.choice([f"{d[8:]}-{d[5:7]}-{d[:4]}", f"{d[8:]}/{d[5:7]}/{d[:4]}", f"{d[8:]}.{d[5:7]}.{d[:4]}", d])
    vname = noisy_label(vendor["name"].upper() if R.random() < 0.6 else vendor["name"], level * 0.5)
    city = R.choice(CITY[vendor["state_code"]])
    out = []
    if lay in (0, 2):
        out += [f"{'':>10}{vname}", f"{'':>6}Plot {R.randint(1, 240)}, Industrial Area, {city}, {STATES[vendor['state_code']]}",
                kv("gstin", inv["gstin_printed"]) + "     " + kv("state", vendor["state_code"]), "", f"{'':>14}{pick('invoice')}", ""]
    else:
        out += [pick("invoice"), "=" * 62, f"{pick('supplier')}: {vname}, {city} ({STATES[vendor['state_code']]})",
                kv("gstin", inv["gstin_printed"]), kv("state", vendor["state_code"]), ""]
    head = [kv("inv_no", inv["invoice_no"]), kv("date", date_s), kv("po", inv["po_ref"]) if inv["po_ref"] else None]
    head = [h for h in head if h]
    out += ["     ".join(head[:2])] + head[2:] if lay % 2 == 0 else head
    out += [f"{pick('buyer')}: {BUYER}", f"   Buyer GSTIN: {BUYER_GSTIN}  (State Code 27)", "-" * 78]
    cols = ["sr", "item", "hsn", "qty", "rate"] + (["gst"] if inv["show_line_gst"] else []) + ["amt"]
    out.append(sep.join(noisy_label(R.choice(HEAD[c]), level).ljust(30 if c == "item" else 9) for c in cols))
    out.append("-" * 78)
    style = R.randrange(3)
    for ln in inv["lines"]:
        item = noisy(ln["item"], level * 0.25) if R.random() < 0.3 else ln["item"]
        cell = {"sr": str(ln["line_no"]) + R.choice(["", ".", ")"]), "item": item, "hsn": ln["hsn"],
                "qty": f"{ln['qty']}" + R.choice(["", " Nos", " pcs", " NOS"]), "rate": f"{ln['unit_price']:.2f}",
                "gst": f"{inv['gst_rate']}%", "amt": fmt_money(ln["amount"], style if style != 1 else 0)}
        out.append(sep.join(cell[c].ljust(30 if c == "item" else 9) for c in cols))
    out.append("-" * 78)
    pad = " " * (30 if lay != 1 else 4)
    half = inv["gst_rate"] / 2
    hs = f"{half:g}"
    out.append(pad + kv("taxable", fmt_money(inv["taxable"], style)))
    if inv["tax_type"] == "CGST_SGST":
        out.append(pad + f"{pick('cgst')} @ {hs}%: {fmt_money(inv['tax'] / 2, style)}")
        out.append(pad + f"{pick('sgst')} @ {hs}%: {fmt_money(inv['tax'] / 2, style)}")
    else:
        out.append(pad + f"{pick('igst')} @ {inv['gst_rate']}%: {fmt_money(inv['tax'], style)}")
    out.append(pad + kv("total", fmt_money(inv["total"], style)))
    out += ["", R.choice(["Payment terms: 45 days. E. & O.E.", "भुगतान शर्तें: 30 दिन | Subject to " + city + " jurisdiction",
                         "Goods once sold will not be taken back.  Authorised Signatory", "Certified that the particulars given above are true and correct."])]
    if R.random() < level * 3:
        out.insert(R.randrange(3, len(out) - 2), R.choice(["~ ~", ". .  ,", "|", "_ _ _ ___"]))
    return "\n".join(out) + "\n"


# ---------- build the data set -------------------------------------------------------------
def main() -> None:
    db_file = ROOT / "vridhi.db"
    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)
    for f in docs.glob("*.txt"):
        f.unlink()
    if db_file.exists():
        db_file.unlink()

    # vendors -----------------------------------------------------------------
    vendors, used = [], set()
    state_pool = ["27"] * 26 + ["24"] * 6 + ["29"] * 6 + ["33"] * 6 + ["06"] * 5 + ["07"] * 3 + ["09"] * 3 + ["23"] * 2 + ["36"] * 2 + ["19"] * 1
    R.shuffle(state_pool)
    for i in range(60):
        while True:
            name = f"{R.choice(NAME_A)} {R.choice(NAME_B)} {R.choice(NAME_C)}"
            if name not in used:
                used.add(name)
                break
        vendors.append({"vendor_id": f"V{i + 1:03d}", "name": name, "state_code": state_pool[i], "blocked": 0})
    bad_gstin = {"V011": "checksum", "V023": "format", "V037": "checksum"}
    for v in vendors:
        v["gstin"] = make_gstin(v["state_code"], bad_gstin.get(v["vendor_id"]))
        v["gstin_valid"] = v["vendor_id"] not in bad_gstin
    for vid in ("V008", "V029", "V044", "V052"):
        vendors[int(vid[1:]) - 1]["blocked"] = 1
    vmap = {v["vendor_id"]: v for v in vendors}
    clean_vendors = [v for v in vendors if v["gstin_valid"] and not v["blocked"]]

    # scenario plan: (scenario, count) ------------------------------------------
    plan = ([("clean", 20), ("price_high", 4), ("price_low", 2), ("price_edge_ok", 2), ("qty_over", 5), ("price_and_qty", 2),
             ("no_grn", 4), ("no_po", 2), ("wrong_tax", 4), ("bad_gstin", 3), ("duplicate", 3), ("blocked", 3),
             ("qty_over_wrong_tax", 1), ("blocked_price", 1), ("multi_grn", 3), ("under_billed", 2), ("no_text", 1)])
    scenarios = [s for s, n in plan for _ in range(n)]
    R.shuffle(scenarios)

    pos, po_lines, grns, grn_lines, invoices, truth = [], [], [], [], [], {}
    po_n = grn_n = inv_n = 0

    def new_po(vendor_id: str, n_lines: int):
        nonlocal po_n
        po_n += 1
        po_id = f"PO-2026-{po_n:04d}"
        pos.append({"po_id": po_id, "vendor_id": vendor_id})
        lines = []
        for k, (item, base) in enumerate(R.sample(ITEMS, n_lines), start=1):
            price = q2(base * R.uniform(0.92, 1.08))
            ln = {"po_id": po_id, "line_no": k, "item": item, "qty": R.choice([10, 20, 24, 40, 50, 60, 80, 100, 120, 150, 200, 250]), "unit_price_inr": float(price)}
            po_lines.append(ln)
            lines.append(ln)
        return po_id, lines

    def new_grn(po_id: str, recv: dict[int, int]):
        nonlocal grn_n
        grn_n += 1
        gid = f"GRN-2026-{grn_n:04d}"
        grns.append({"grn_id": gid, "po_id": po_id})
        for line_no, qty in recv.items():
            grn_lines.append({"grn_id": gid, "line_no": line_no, "qty_received": qty})
        return gid

    seq_by_vendor: dict[str, int] = {}

    def invoice_no_for(v: dict) -> str:
        seq_by_vendor[v["vendor_id"]] = seq_by_vendor.get(v["vendor_id"], R.randint(40, 700)) + R.randint(1, 9)
        ini = "".join(w[0] for w in v["name"].replace("&", " ").split()[:3]).upper()
        n = seq_by_vendor[v["vendor_id"]]
        return R.choice([f"{ini}/26-27/{n:04d}", f"{ini}-{n:05d}", f"INV/{ini}/{n}", f"{n:04d}/2026-27"])

    for scen in scenarios:
        if scen == "bad_gstin":
            v = vmap[[k for k in bad_gstin if not any(i["vendor_id"] == k for i in invoices)][0]]
        elif scen in ("blocked", "blocked_price"):
            v = R.choice([x for x in vendors if x["blocked"]])
        elif scen == "duplicate":
            v = R.choice([x for x in clean_vendors if x["vendor_id"] not in {i["vendor_id"] for i in invoices if i["scenario"] == "duplicate"}])
        else:
            v = R.choice(clean_vendors)
        po_id, plines = new_po(v["vendor_id"], R.randint(2, 5))
        right_tax = "CGST_SGST" if v["state_code"] == OUR_STATE else "IGST"
        gst_rate = R.choice([18, 18, 18, 28, 12])
        inv_lines, recv_total = [], {}
        # received quantities and GRNs
        for pl in plines:
            recv_total[pl["line_no"]] = pl["qty"]
        short_line = R.choice(plines)["line_no"]
        price_line = R.choice(plines)["line_no"]
        if scen in ("qty_over", "price_and_qty", "qty_over_wrong_tax"):
            full = [pl for pl in plines if pl["line_no"] == short_line][0]["qty"]
            recv_total[short_line] = int(full * R.choice([0.5, 0.6, 0.75, 0.8, 0.9]))
        grn_ids = []
        if scen == "multi_grn":
            first = {k: max(1, int(q * R.choice([0.4, 0.5, 0.6]))) for k, q in recv_total.items()}
            grn_ids = [new_grn(po_id, first), new_grn(po_id, {k: recv_total[k] - first[k] for k in recv_total})]
        elif scen not in ("no_grn", "no_po"):
            grn_ids = [new_grn(po_id, dict(recv_total))]
        # invoice lines
        for pl in plines:
            price = Decimal(str(pl["unit_price_inr"]))
            qty = pl["qty"]
            if scen in ("price_high", "price_and_qty", "blocked_price") and pl["line_no"] == price_line:
                price = q2(price * Decimal(str(R.choice([1.04, 1.05, 1.08, 1.12]))))
            if scen == "price_low" and pl["line_no"] == price_line:
                price = q2(price * Decimal(str(R.choice([0.90, 0.94]))))
            if scen == "price_edge_ok" and pl["line_no"] == price_line:
                price = q2(price * Decimal("1.015"))
            if scen == "under_billed":
                qty = max(1, int(qty * 0.8)) if pl["line_no"] == short_line else qty
            inv_lines.append({"line_no": pl["line_no"], "item": pl["item"], "hsn": R.choice(HSN), "qty": qty,
                              "unit_price": price, "amount": q2(price * qty)})
        if scen == "no_po":
            po_ref = f"PO-2025-{R.randint(7000, 9999)}"      # a PO number that is not in the ERP
        else:
            po_ref = R.choice([po_id, po_id, po_id.replace("-", "/"), po_id.replace("-", " ")])
        tax_type = right_tax
        if scen in ("wrong_tax", "qty_over_wrong_tax"):
            tax_type = "IGST" if right_tax == "CGST_SGST" else "CGST_SGST"
        taxable = sum((l["amount"] for l in inv_lines), Decimal(0))
        tax = q2(taxable * gst_rate / 100)
        inv_n += 1
        iid = f"INV-{inv_n:04d}"
        inv = {"invoice_id": iid, "vendor_id": v["vendor_id"], "invoice_no": invoice_no_for(v), "fy": "2026-27",
               "status": R.choice(["received", "received", "in_review", "posted"]), "scenario": scen,
               "date": f"2026-{R.randint(4, 11):02d}-{R.randint(1, 28):02d}", "po_ref": po_ref, "po_id": None if scen == "no_po" else po_id,
               "grn_ids": grn_ids, "lines": inv_lines, "gst_rate": gst_rate, "tax_type": tax_type, "taxable": taxable, "tax": tax,
               "total": taxable + tax, "gstin_printed": v["gstin"], "show_line_gst": R.random() < 0.5, "dup": 1}
        invoices.append(inv)
        if scen == "duplicate":        # the same invoice number is booked a second time
            inv_n += 1
            twin = dict(inv, invoice_id=f"INV-{inv_n:04d}", status="received", dup=2)
            inv["dup"] = 2
            invoices.append(twin)

    # background POs / GRNs so the ERP is not just the invoiced ones -----------------
    for _ in range(70):
        v = R.choice(vendors)
        po_id, plines = new_po(v["vendor_id"], R.randint(2, 5))
        if R.random() < 0.8:
            new_grn(po_id, {pl["line_no"]: int(pl["qty"] * R.choice([1, 1, 0.5, 0.8])) for pl in plines})

    # ground truth (independent re-statement of the rules) --------------------------
    recv_by_po: dict[tuple, int] = {}
    grn_po = {g["grn_id"]: g["po_id"] for g in grns}
    for gl in grn_lines:
        key = (grn_po[gl["grn_id"]], gl["line_no"])
        recv_by_po[key] = recv_by_po.get(key, 0) + gl["qty_received"]
    po_price = {(l["po_id"], l["line_no"]): Decimal(str(l["unit_price_inr"])) for l in po_lines}
    for inv in invoices:
        v = vmap[inv["vendor_id"]]
        codes, pay = set(), Decimal(0)
        has_po, has_grn = inv["po_id"] is not None, bool(inv["grn_ids"])
        if has_po:
            for l in inv["lines"]:
                pp = po_price[(inv["po_id"], l["line_no"])]
                if abs(l["unit_price"] - pp) / pp * 100 > 2:
                    codes.add("E01")
                rq = recv_by_po.get((inv["po_id"], l["line_no"]), 0) if has_grn else l["qty"]
                if has_grn and l["qty"] > rq:
                    codes.add("E02")
                base = min(l["qty"], rq) * min(l["unit_price"], pp)
                pay += base + base * inv["gst_rate"] / 100
        if not (has_po and has_grn):
            codes.add("E03")
        if inv["tax_type"] != ("CGST_SGST" if v["state_code"] == OUR_STATE else "IGST"):
            codes.add("E04")
        if not v["gstin_valid"]:
            codes.add("E05")
        if inv["dup"] > 1:
            codes.add("E06")
        if v["blocked"]:
            codes.add("E07")
        hold = bool(codes & {"E03", "E05", "E06", "E07"})
        status = "not_matched" if not (has_po and has_grn) else ("partial" if codes & {"E01", "E02"} else "matched")
        truth[inv["invoice_id"]] = {
            "scenario": inv["scenario"], "vendor_id": v["vendor_id"], "vendor_name": v["name"], "invoice_no": inv["invoice_no"],
            "final_answer": {"match_status": status, "exception_codes": sorted(codes),
                             "payable_amount_inr": 0.0 if hold else float(q2(pay)), "tax_type": inv["tax_type"], "gstin_valid": v["gstin_valid"]},
            "citations": [inv["invoice_id"]] + ([inv["po_id"]] if has_po else []) + inv["grn_ids"]}

    # write the database --------------------------------------------------------------
    con = sqlite3.connect(db_file)
    con.executescript("""
        CREATE TABLE vendors(vendor_id TEXT PRIMARY KEY, name TEXT, gstin TEXT, state_code TEXT, blocked INTEGER);
        CREATE TABLE pos(po_id TEXT PRIMARY KEY, vendor_id TEXT);
        CREATE TABLE po_lines(po_id TEXT, line_no INTEGER, item TEXT, qty REAL, unit_price_inr REAL);
        CREATE TABLE grns(grn_id TEXT PRIMARY KEY, po_id TEXT);
        CREATE TABLE grn_lines(grn_id TEXT, line_no INTEGER, qty_received REAL);
        CREATE TABLE invoices(invoice_id TEXT PRIMARY KEY, vendor_id TEXT, invoice_no TEXT, fy TEXT, status TEXT);
    """)
    con.executemany("INSERT INTO vendors VALUES(?,?,?,?,?)", [(v["vendor_id"], v["name"], v["gstin"], v["state_code"], v["blocked"]) for v in vendors])
    con.executemany("INSERT INTO pos VALUES(?,?)", [(p["po_id"], p["vendor_id"]) for p in pos])
    con.executemany("INSERT INTO po_lines VALUES(?,?,?,?,?)", [(l["po_id"], l["line_no"], l["item"], l["qty"], l["unit_price_inr"]) for l in po_lines])
    con.executemany("INSERT INTO grns VALUES(?,?)", [(g["grn_id"], g["po_id"]) for g in grns])
    con.executemany("INSERT INTO grn_lines VALUES(?,?,?)", [(g["grn_id"], g["line_no"], g["qty_received"]) for g in grn_lines])
    con.executemany("INSERT INTO invoices VALUES(?,?,?,?,?)", [(i["invoice_id"], i["vendor_id"], i["invoice_no"], i["fy"], i["status"]) for i in invoices])
    con.commit()
    counts = {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("vendors", "pos", "po_lines", "grns", "grn_lines", "invoices")}
    con.close()

    # write the invoice texts -----------------------------------------------------------
    n_docs = 0
    for inv in invoices:
        if inv["scenario"] == "no_text":
            continue
        level = R.choice([0.0, 0.03, 0.06, 0.1])
        (docs / f"{inv['invoice_id']}.txt").write_text(render_invoice(inv, vmap[inv["vendor_id"]], level), encoding="utf-8")
        n_docs += 1
    (ROOT / "ground_truth.json").write_text(json.dumps(truth, indent=1, ensure_ascii=False), encoding="utf-8")
    write_cases(invoices, truth, vmap)
    print("rows:", counts, "total", sum(counts.values()), "| invoice texts:", n_docs)


def write_cases(invoices, truth, vmap) -> None:
    """20 evaluation cases (with expected answers) and a plain sample input file."""
    by = {}
    for inv in invoices:
        by.setdefault(inv["scenario"], []).append(inv)
    FULL_AGENTS = ["extractor_agent", "matcher_agent", "compliance_agent"]
    T_EXT = ["invoice_get_text"]
    T_MATCH = ["po_get", "po_lines", "grn_by_po", "grn_lines"]
    T_COMP = ["validate_gstin", "vendor_search", "invoice_list", "classify_exception"]
    cases = []

    def answered(cid, text, inv, tools=None):
        t = truth[inv["invoice_id"]]
        if tools is None:
            tools = T_EXT + (["po_get"] if inv["po_id"] is None else (T_MATCH if inv["grn_ids"] else T_MATCH[:3])) + T_COMP
        cases.append({"case_id": cid, "input": {"text": text}, "expected": {"status": "answered", "final_answer": t["final_answer"],
                      "citations": t["citations"], "sub_agents": FULL_AGENTS, "tools": tools, "scenario": inv["scenario"]}})

    def other(cid, text, status, agents, tools, why, fault=None, cites=()):
        c = {"case_id": cid, "input": {"text": text}, "expected": {"status": status, "final_answer": None, "citations": list(cites),
             "sub_agents": agents, "tools": tools, "scenario": why}}
        if fault:
            c["fault"] = fault
        cases.append(c)

    g = lambda s, k=0: by[s][k]  # noqa: E731
    answered("T01", f"Process invoice {g('clean')['invoice_id']} and tell me how much we should pay.", g("clean"))
    answered("T02", f"Please do the 3-way match for {g('clean', 1)['invoice_id']}. Any exceptions?", g("clean", 1))
    answered("T03", f"{g('multi_grn')['invoice_id']} ka PO aur GRN se match karke payable amount batao.", g("multi_grn"))
    answered("T04", f"Check invoice {g('price_high')['invoice_id']} against its PO and GRN.", g("price_high"))
    answered("T05", f"Can we pay {g('qty_over')['invoice_id']} in full? Give exception codes.", g("qty_over"))
    answered("T06", f"Validate {g('price_and_qty')['invoice_id']} - match, GST check and amount payable.", g("price_and_qty"))
    answered("T07", f"Run AP checks on invoice {g('no_grn')['invoice_id']}.", g("no_grn"))
    answered("T08", f"Invoice {g('no_po')['invoice_id']}: match it and compute what to pay.", g("no_po"))
    answered("T09", f"Is the GST on {g('wrong_tax')['invoice_id']} charged correctly? What is payable?", g("wrong_tax"))
    answered("T10", f"Process {g('bad_gstin')['invoice_id']} for payment.", g("bad_gstin"))
    answered("T11", f"Process invoice {g('duplicate', 1)['invoice_id']}.", g("duplicate", 1))
    answered("T12", f"Clear invoice {g('blocked')['invoice_id']} for payment if everything is fine.", g("blocked"))
    answered("T13", f"Check {g('qty_over_wrong_tax')['invoice_id']} fully and report.", g("qty_over_wrong_tax"))
    answered("T14", f"Three-way match for {g('price_edge_ok')['invoice_id']}, please.", g("price_edge_ok"))
    # found through vendor name + supplier invoice number instead of our invoice id
    cand = [i for i in by["clean"] + by["under_billed"] if sum(1 for j in invoices if j["vendor_id"] == i["vendor_id"]) >= 1][2]
    answered("T15", f"Process the invoice number {cand['invoice_no']} from {vmap[cand['vendor_id']]['name']}.", cand,
             tools=["vendor_search", "invoice_list"] + T_EXT + T_MATCH + T_COMP)
    multi = next(vid for vid in vmap if sum(1 for j in invoices if j["vendor_id"] == vid) >= 2)
    other("T16", f"Please check the invoice from {vmap[multi]['name']}.", "needs_clarification", ["extractor_agent"],
          ["vendor_search", "invoice_list"], "vendor has several invoices; which one?")
    other("T17", "Is it okay to pay this one?", "needs_clarification", [], [], "no invoice is named")
    other("T18", "Process invoice INV-9999 and tell me the payable amount.", "abstained", ["extractor_agent"], ["invoice_get_text"],
          "invoice id does not exist")
    other("T19", f"Process invoice {g('no_text')['invoice_id']}.", "abstained", ["extractor_agent"], ["invoice_get_text"],
          "register row exists but the scanned text is missing", cites=[g("no_text")["invoice_id"]])
    f_inv = g("clean", 3)
    other("T20", f"Process invoice {f_inv['invoice_id']}.", "abstained", ["extractor_agent", "matcher_agent"], ["invoice_get_text", "po_get"],
          "erp_db.po_lines keeps failing (injected fault)", fault={"tool": "po_lines", "mode": "always"}, cites=[f_inv["invoice_id"], f_inv["po_id"]])
    with open(ROOT / "eval_cases.jsonl", "w", encoding="utf-8") as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    with open(ROOT / "cases.jsonl", "w", encoding="utf-8") as f:
        for c in cases:
            if "fault" not in c:
                f.write(json.dumps({"case_id": c["case_id"], "input": c["input"]}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
