"""Build the synthetic GST invoice-header data set (deterministic, seed 7).

    python data/make_dataset.py            # writes train.jsonl (2600), val.jsonl (300), test.jsonl (300)
                                           # stress.jsonl (200 rows with unseen wordings, evaluation only)
                                           # and hand_check_140.jsonl (review sample)

Every row is built from a hidden "truth" record (doc type, payment mode, vendor, GSTIN, date, total)
which is then rendered as a scanned header: random layout, English / Hindi / mixed labels, many date
and money formats, distractors (buyer GSTIN, due date, PO date, taxable value, tax amounts) and scan noise.
A field that is not rendered is null in the label. The label is always what a careful human would
read from the text: vendor name as printed, GSTIN without spaces, date as YYYY-MM-DD, total as a number.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIELDS = ["doc_type", "payment_mode", "vendor_name", "gstin", "invoice_date", "total_inr"]
A36 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
DEV = str.maketrans("0123456789", "०१२३४५६७८९")
STATES = {"27": ("Maharashtra", ["Pune", "Nashik", "Mumbai", "Nagpur", "Aurangabad"]), "24": ("Gujarat", ["Ahmedabad", "Rajkot", "Surat", "Vadodara"]),
          "29": ("Karnataka", ["Bengaluru", "Mysuru", "Hubballi"]), "33": ("Tamil Nadu", ["Chennai", "Coimbatore", "Madurai"]),
          "07": ("Delhi", ["New Delhi"]), "06": ("Haryana", ["Gurugram", "Faridabad"]), "09": ("Uttar Pradesh", ["Noida", "Kanpur", "Lucknow"]),
          "19": ("West Bengal", ["Kolkata", "Howrah"]), "36": ("Telangana", ["Hyderabad"]), "08": ("Rajasthan", ["Jaipur", "Jodhpur"]),
          "23": ("Madhya Pradesh", ["Indore", "Bhopal"]), "32": ("Kerala", ["Kochi", "Kozhikode"]), "03": ("Punjab", ["Ludhiana", "Jalandhar"])}
N1_SEEN = ["Shree Sai", "Balaji", "Mahalaxmi", "Om Shakti", "Sharma", "Gupta", "Patel", "Trimurti", "Ganesh", "Deccan", "Sahyadri", "Jai Bharat",
           "Verma", "Annapurna", "Narmada", "Reddy", "Singh", "Laxmi", "Shivam", "Tirupati", "Sundaram", "Bhagwati", "Arihant", "Navkar",
           "Iyer", "Chowdhury", "Agarwal", "Krishna", "Maruti", "Royal", "National", "Bharat", "Sri Venkateshwara", "Jain", "Mehta", "Kaveri",
           "Himalaya", "Ashirwad", "New India", "Supreme", "Popular", "Modern", "Shakti", "Vijay", "Rajdhani", "Ambika"]
N1_HELD = ["Konkan", "Vishwakarma", "Godavari", "Khandelwal", "Pioneer", "Siddhivinayak", "Banerjee", "Nilgiri", "Zenith", "Aravali"]   # val/test only
N2 = ["Traders", "Enterprises", "Industries", "Steel", "Textiles", "Auto Parts", "Electricals", "Pharma Distributors", "Agro Products",
      "Polymers", "Hardware", "Engineering Works", "Paper Mart", "Chemicals", "Packaging", "Foods", "Logistics", "Tools & Dies",
      "Cement Agency", "Tiles & Sanitary", "Computers", "Plastics", "Fabricators", "Cables", "Furniture"]
N3 = ["Pvt Ltd", "Pvt. Ltd.", "LLP", "& Co.", "& Sons", "Limited", "", "", "(India) Pvt Ltd", "Corporation"]
BUYERS = ["Vridhi Components Pvt Ltd", "Kiran Retail LLP", "Sagar Constructions", "Metro Hospitality Pvt Ltd", "Udaan Wholesale Mart",
          "Prakash Medical Stores", "Greenleaf Organics LLP", "Bluepeak Infra Pvt Ltd", "Sunrise Garments", "Coastal Marine Exports"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MONTHS_FULL = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
MONTHS_HI = ["जनवरी", "फरवरी", "मार्च", "अप्रैल", "मई", "जून", "जुलाई", "अगस्त", "सितंबर", "अक्टूबर", "नवंबर", "दिसंबर"]

TITLES = {
    "tax_invoice": ["TAX INVOICE", "Tax Invoice", "कर चालान", "TAX INVOICE / कर चालान", "GST TAX INVOICE", "टैक्स इनवॉइस", "Tax Invoice (Original for Recipient)"],
    "proforma_invoice": ["PROFORMA INVOICE", "Pro-forma Invoice", "PRO FORMA INVOICE", "प्रोफार्मा चालान", "Proforma Invoice / प्रोफार्मा इनवॉइस", "PERFORMA INVOICE"],
    "credit_note": ["CREDIT NOTE", "Credit Note", "क्रेडिट नोट", "CREDIT NOTE / जमा पत्र", "GST Credit Note", "जमा पत्र (Credit Note)"],
    "debit_note": ["DEBIT NOTE", "Debit Note", "डेबिट नोट", "DEBIT NOTE / नामे पत्र", "GST Debit Note", "नामे पत्र (Debit Note)"],
    "delivery_challan": ["DELIVERY CHALLAN", "Delivery Challan", "डिलीवरी चालान", "DELIVERY CHALLAN / सुपुर्दगी चालान", "Challan (Not for Sale)", "DELIVERY CHALAN"],
    "bill_of_supply": ["BILL OF SUPPLY", "Bill of Supply", "आपूर्ति का बिल", "BILL OF SUPPLY / आपूर्ति बिल", "Bill of Supply (Composition Dealer)", "आपूर्ति बिल"],
}
NO_LABEL = {"tax_invoice": ["Invoice No", "Inv. No.", "चालान सं.", "Invoice No / चालान संख्या", "Bill No"], "proforma_invoice": ["Proforma No", "PI No.", "Ref No", "प्रोफार्मा सं."],
            "credit_note": ["Credit Note No", "CN No.", "क्रेडिट नोट सं."], "debit_note": ["Debit Note No", "DN No.", "डेबिट नोट सं."],
            "delivery_challan": ["Challan No", "DC No.", "चालान सं."], "bill_of_supply": ["Bill No", "BoS No.", "बिल सं."]}
DATE_LABEL = {"tax_invoice": ["Invoice Date", "Date", "दिनांक", "Dated", "Invoice Date / चालान दिनांक", "Dt."], "proforma_invoice": ["Date", "PI Date", "दिनांक", "Dated"],
              "credit_note": ["Credit Note Date", "Date", "दिनांक", "CN Date"], "debit_note": ["Debit Note Date", "Date", "दिनांक", "DN Date"],
              "delivery_challan": ["Challan Date", "Date", "दिनांक", "Date of Challan"], "bill_of_supply": ["Bill Date", "Date", "दिनांक", "Dated"]}
TOTAL_LABEL = ["Grand Total", "Total Amount", "कुल योग", "Grand Total / कुल योग", "Invoice Total", "कुल राशि", "Total (incl. GST)", "Net Payable", "TOTAL", "Total Value / कुल मूल्य", "Amount Payable"]
PAY = {
    "neft": ["Payment Mode: NEFT", "भुगतान का तरीका: एनईएफटी (NEFT)", "Paid by NEFT, UTR No. {utr}", "Mode of Payment - N.E.F.T.", "Payment: NEFT transfer", "भुगतान: NEFT द्वारा"],
    "rtgs": ["Payment Mode: RTGS", "भुगतान का तरीका: आरटीजीएस (RTGS)", "Paid through RTGS, UTR {utr}", "Mode of Payment - R.T.G.S.", "Payment: RTGS", "भुगतान: RTGS द्वारा"],
    "upi": ["Payment Mode: UPI", "भुगतान का तरीका: यूपीआई", "Paid via UPI, Ref {ref}", "Paid to UPI ID: {upi}", "Mode of Payment - UPI (PhonePe)", "Payment received on UPI / यूपीआई"],
    "cheque": ["Payment Mode: Cheque", "भुगतान: चेक द्वारा", "By Cheque No. {chq} drawn on {bank}", "Mode of Payment - Chq. No {chq}", "Payment: Cheque / चेक", "Cheque No {chq}"],
    "cash": ["Payment Mode: Cash", "भुगतान का तरीका: नकद", "Paid in Cash", "Mode of Payment - CASH", "नकद भुगतान प्राप्त", "Payment: Cash / नकद"],
    "credit": ["Payment Mode: Credit", "भुगतान: उधार ({days} दिन)", "Terms of Payment: {days} days credit", "Mode of Payment - On Credit", "Payment Terms: Credit {days} Days", "उधार / Credit"],
}
# Style 2 ("wide") adds label wordings, layouts and noise that style 1 does not have, so that the model
# does not just memorise one template family. Style 1 rows are generated exactly as before.
X_TITLES = {
    "tax_invoice": ["INVOICE (TAX)", "Tax Invoice cum Delivery Note", "GST Invoice", "कर बीजक", "TAX INVOICE - Duplicate for Transporter"],
    "proforma_invoice": ["PROFORMA", "Proforma Invoice (Not a Tax Invoice)", "P.I. / Proforma Invoice", "प्रोफार्मा बीजक"],
    "credit_note": ["CREDIT NOTE (GST)", "Credit Note - Sales Return", "C.N. / Credit Note", "क्रेडिट नोट (Credit Note)"],
    "debit_note": ["DEBIT NOTE (GST)", "Debit Note - Rate Difference", "D.N. / Debit Note", "डेबिट नोट (Debit Note)"],
    "delivery_challan": ["DELIVERY CHALLAN (Job Work)", "Delivery Challan cum Gate Pass", "D.C. / Delivery Challan", "डिलीवरी चालान (Delivery Challan)"],
    "bill_of_supply": ["BILL OF SUPPLY (Exempt Goods)", "Bill of Supply - Not Eligible for ITC", "बिल ऑफ सप्लाई", "Bill Of Supply / आपूर्ति का बिल"],
}
X_DATE = ["Date of Issue", "Dt", "Doc Date", "जारी करने की तिथि", "तारीख", "Issue Date", "Document Date"]
X_TOTAL = ["Total Invoice Value", "Bill Amount", "देय राशि", "Total Amount Payable", "Grand Total (Rs.)", "Amount (INR)", "G. Total", "Total Payable / कुल देय", "Document Total"]
X_GST = ["GSTIN of Supplier", "GST Reg. No", "Supplier GSTIN", "GSTIN (Seller)", "हमारा GSTIN", "Our GSTIN"]
X_VENDOR = ["Supplier", "Seller", "Sold By", "From", "विक्रेता", "आपूर्तिकर्ता", "Name of Supplier", "Issued By"]
X_PAY = {
    "neft": ["Pay Mode - NEFT", "Payment Method: Bank Transfer (NEFT)", "Received through NEFT", "भुगतान विधि: NEFT", "Payment Type : NEFT", "NEFT Ref. {utr}"],
    "rtgs": ["Pay Mode - RTGS", "Payment Method: Bank Transfer (RTGS)", "Received through RTGS", "भुगतान विधि: RTGS", "Payment Type : RTGS", "RTGS Ref. {utr}"],
    "upi": ["Pay Mode - UPI", "Payment Method: UPI / QR", "Received through UPI", "भुगतान विधि: UPI", "Payment Type : UPI", "Paid by GPay (UPI) Txn {ref}"],
    "cheque": ["Pay Mode - Cheque", "Payment Method: Cheque", "Received by Chq No. {chq}", "भुगतान विधि: चेक", "Payment Type : CHEQUE", "A/c Payee Cheque {chq} of {bank}"],
    "cash": ["Pay Mode - Cash", "Payment Method: Cash", "Received in Cash", "भुगतान विधि: नकद", "Payment Type : CASH", "Cash Sale"],
    "credit": ["Pay Mode - Credit", "Payment Method: Credit ({days} days)", "Sold on Credit", "भुगतान विधि: उधार", "Payment Type : CREDIT", "Credit Sale - due in {days} days"],
}
# Style 3 ("shift") is NOT used for training. It replaces the label wordings with ones the model has never
# seen and raises the noise, to measure how the model copes with a header from a different source.
S_TITLES = {
    "tax_invoice": ["INVOICE - GST", "Tax Invoice (Triplicate for Supplier)", "कर चालान / Tax Bill"],
    "proforma_invoice": ["Proforma Bill", "PRO-FORMA (Advance Copy)", "प्रोफार्मा बिल"],
    "credit_note": ["Credit Memo / Credit Note", "CREDIT NOTE - Price Revision", "जमा नोट (Credit Note)"],
    "debit_note": ["Debit Memo / Debit Note", "DEBIT NOTE - Short Supply", "नामे नोट (Debit Note)"],
    "delivery_challan": ["Delivery Challan (Returnable)", "DELIVERY NOTE / CHALLAN", "माल सुपुर्दगी चालान"],
    "bill_of_supply": ["BILL OF SUPPLY (Unregistered Dealer)", "Bill of Supply - Composition Taxable Person", "आपूर्ति बिल (Bill of Supply)"],
}
S_DATE = ["Bill Dt", "Dt of Issue", "Raised On", "दिनांक (Date)", "Document Dt"]
S_TOTAL = ["Net Amount", "Total Due", "Final Amount", "कुल देय राशि", "Gross Total", "Amount Due (Rs)"]
S_GST = ["Vendor GSTIN", "GSTIN (Vendor)", "GST Regn No", "विक्रेता GSTIN"]
S_VENDOR = ["Vendor", "Vendor Name", "Firm", "फर्म", "Consignor"]
S_PAY = {"neft": ["Settled via NEFT", "Mode: NEFT", "NEFT से भुगतान"], "rtgs": ["Settled via RTGS", "Mode: RTGS", "RTGS से भुगतान"],
         "upi": ["Settled via UPI", "Mode: UPI (BHIM)", "UPI से भुगतान"], "cheque": ["Settled by cheque", "Mode: Chq", "चेक से भुगतान"],
         "cash": ["Settled in cash", "Mode: Cash", "नकद में भुगतान"], "credit": ["On credit terms", "Mode: Credit", "उधार पर बिक्री"]}
BANKS = ["HDFC Bank", "State Bank of India", "ICICI Bank", "Bank of Baroda", "Axis Bank", "Punjab National Bank", "Canara Bank"]
CONFUSE = {"O": "0", "o": "0", "l": "1", "I": "l", "S": "5", "B": "8", "e": "c", "a": "o", "m": "rn", "i": "1", "t": "f", "h": "b"}


def gstin_for(R: random.Random, state: str) -> str:
    L = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    body = state + "".join(R.choice(L) for _ in range(3)) + R.choice("CPFHT") + R.choice(L) + f"{R.randint(0, 9999):04d}" + R.choice(L) + R.choice("123") + "Z"
    tot = 0
    for i, ch in enumerate(body):
        p = A36.index(ch) * (2 if i % 2 else 1)
        tot += p // 36 + p % 36
    return body + A36[(36 - tot % 36) % 36]


def indian_commas(n: int) -> str:
    s = str(n)
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    parts = []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    return ",".join(([head] if head else []) + parts + [tail])


def fmt_money(R: random.Random, x: float) -> str:
    rupees, paise = int(x), int(round((x - int(x)) * 100))
    style = R.randrange(8)
    core = {0: f"{indian_commas(rupees)}.{paise:02d}", 1: f"{rupees}.{paise:02d}", 2: f"{rupees:,}.{paise:02d}", 3: f"{indian_commas(rupees)}.{paise:02d}"}.get(style % 4)
    if paise == 0 and style in (4, 5):
        core = indian_commas(rupees) + R.choice(["/-", "", ".00"])
    pre = R.choice(["", "", "Rs. ", "Rs ", "₹ ", "₹", "INR ", "रु. "])
    return pre + core


def fmt_date(R: random.Random, y: int, m: int, d: int, allow_dev: bool = True) -> str:
    k = R.randrange(11)
    s = {0: f"{d:02d}-{m:02d}-{y}", 1: f"{d:02d}/{m:02d}/{y}", 2: f"{d:02d}.{m:02d}.{y}", 3: f"{y}-{m:02d}-{d:02d}", 4: f"{d:02d}-{MONTHS[m - 1]}-{y}",
         5: f"{d} {MONTHS_FULL[m - 1]} {y}", 6: f"{d:02d}/{m:02d}/{y % 100:02d}", 7: f"{d} {MONTHS_HI[m - 1]} {y}", 8: f"{d:02d}-{m:02d}-{y}",
         9: f"{MONTHS[m - 1]} {d}, {y}", 10: f"{d:02d} {MONTHS[m - 1].upper()} {y}"}[k]
    if allow_dev and k in (0, 1, 2, 7) and R.random() < 0.15:
        s = s.translate(DEV)
    return s


def noisy_word(R: random.Random, w: str, p: float) -> str:
    return "".join(CONFUSE[c] if c in CONFUSE and R.random() < p else c for c in w)


def add_noise(R: random.Random, line: str, p: float, protect: list[str]) -> str:
    """Scan noise on ordinary words only. Tokens that carry a label value are protected."""
    out = []
    for w in line.split(" "):
        plain = w.strip(":,.()/-")
        if (not plain.isascii()) or (not plain.isalpha()) or len(plain) < 4 or any(plain in pr for pr in protect):
            out.append(w)
        else:
            out.append(noisy_word(R, w, p))
    s = " ".join(out)
    if R.random() < p * 3:
        s = re.sub(" ", "  ", s, count=1)
    return s


def make_row(R: random.Random, rid: str, held_out: bool, wide: bool = False, shift: bool = False) -> dict:
    doc = R.choice(list(TITLES))
    state = R.choice(list(STATES))
    sname, cities = STATES[state]
    city = R.choice(cities)
    n1 = R.choice(N1_HELD if held_out and R.random() < 0.5 else N1_SEEN)
    vendor = " ".join(x for x in (n1, R.choice(N2), R.choice(N3)) if x)
    shown_vendor = vendor.upper() if R.random() < 0.45 else vendor
    y, m, d = R.choice([2025, 2026, 2026, 2026]), R.randint(1, 12), R.randint(1, 28)
    total = round(R.choice([R.uniform(350, 9999), R.uniform(10000, 250000), R.uniform(250000, 4500000)]), R.choice([2, 2, 0]))
    mode = R.choice(list(PAY) + [None])
    gstin = gstin_for(R, state)
    truth = {"doc_type": doc, "payment_mode": mode, "vendor_name": shown_vendor, "gstin": gstin, "invoice_date": f"{y}-{m:02d}-{d:02d}", "total_inr": float(total)}

    # decide what is missing from the scan ------------------------------------------------------
    drop = {f: False for f in FIELDS}
    drop["doc_type"] = R.random() < 0.07
    drop["vendor_name"] = R.random() < 0.05
    drop["gstin"] = R.random() < (0.35 if doc == "bill_of_supply" else 0.10)
    drop["invoice_date"] = R.random() < 0.08
    drop["total_inr"] = R.random() < (0.55 if doc == "delivery_challan" else 0.08)
    if doc in ("delivery_challan", "proforma_invoice") and R.random() < 0.5:
        mode = None
    if mode is None:
        drop["payment_mode"] = True
    for f in FIELDS:
        if drop[f]:
            truth[f] = None

    sep = lambda: R.choice([": ", " : ", " - ", ":  ", ": "])  # noqa: E731
    g_print = gstin if R.random() < 0.8 else " ".join([gstin[:2], gstin[2:7], gstin[7:11], gstin[11:]])
    top, mid, bottom = [], [], []
    # seller block
    if not drop["vendor_name"]:
        if wide and R.random() < 0.45:
            top.append(R.choice(S_VENDOR if shift else X_VENDOR) + R.choice([": ", " - ", " : "]) + shown_vendor)
        else:
            top.append(R.choice(["", "M/s ", "", "For ", ""]).replace("For ", "") + shown_vendor)
    top.append(f"{R.randint(1, 400)}, {R.choice(['MIDC', 'Industrial Estate', 'Main Road', 'Market Yard', 'GIDC', 'Sector ' + str(R.randint(1, 60)), 'Station Road'])}, {city} - {R.randint(110001, 799999)}, {sname}")
    if R.random() < 0.6:
        top.append(f"{R.choice(['Ph', 'Tel', 'Mob', 'फोन'])}: {R.randint(70000, 99999)}{R.randint(10000, 99999)}" + (f"   Email: accounts@{re.sub('[^a-z]', '', n1.lower())}.in" if R.random() < 0.5 else ""))
    if not drop["gstin"]:
        top.append(R.choice(S_GST if shift else ["GSTIN", "GSTIN/UIN", "GST No.", "जीएसटीआईएन", "GSTIN No", "GST IN"] + (X_GST if wide else [])) + sep() + g_print + (f"   {R.choice(['State Code', 'राज्य कोड'])}: {state}" if R.random() < 0.5 else ""))
    if R.random() < 0.35:
        top.append(f"PAN{sep()}{gstin[2:12]}")
    title = None if drop["doc_type"] else R.choice(S_TITLES[doc] if shift else TITLES[doc] + (X_TITLES[doc] if wide else []))
    # numbers and dates
    num = f"{R.choice(['', 'GST/', n1[:2].upper() + '/', 'A-'])}{R.choice(['25-26', '26-27', '2026', ''])}{R.choice(['/', '-', ''])}{R.randint(1, 9999):04d}".strip("/-")
    # when the title is missing, the other labels must not give the document type away
    no_labels = ["Doc No", "Ref No", "No.", "क्रमांक", "Sr. No"] if drop["doc_type"] else NO_LABEL[doc]
    date_labels = ["Date", "दिनांक", "Dated", "Dt."] if drop["doc_type"] else DATE_LABEL[doc]
    if wide:
        date_labels = S_DATE if shift else date_labels + X_DATE
    mid.append(R.choice(no_labels) + sep() + num)
    if not drop["invoice_date"]:
        mid.append(R.choice(date_labels) + sep() + fmt_date(R, y, m, d))
    other_dates = []
    if R.random() < 0.45:      # distractor dates
        dy, dm, dd = y, min(12, m + R.randint(0, 2)), R.randint(1, 28)
        other_dates.append(R.choice(["Due Date", "देय तिथि", "Payment Due", "PO Date", "Order Date", "LR Date", "E-way Bill Date", "Supply Date"]) + sep() + fmt_date(R, dy, dm, dd, allow_dev=False))
    if R.random() < 0.4:
        mid.append(R.choice(["PO No", "Order Ref", "क्रय आदेश", "Buyer Order No"]) + sep() + f"PO/{R.randint(100, 9999)}")
    if doc in ("credit_note", "debit_note") and not drop["doc_type"] and R.random() < 0.7:
        mid.append(R.choice(["Against Invoice No", "Original Invoice", "मूल चालान सं."]) + sep() + f"{R.randint(100, 9999)}" + (f" dt {fmt_date(R, y, max(1, m - 1), R.randint(1, 28), False)}" if R.random() < 0.5 else ""))
    mid += other_dates
    if R.random() < 0.65:      # buyer block: a second name and GSTIN that must not be picked
        b = R.choice(BUYERS)
        mid.append(R.choice(["Bill To", "Buyer", "क्रेता", "Consignee", "Billed To / क्रेता", "Ship To", "Customer"]) + sep() + b + f", {R.choice(R.choice(list(STATES.values()))[1])}")
        if R.random() < 0.7:
            mid.append(R.choice(["Buyer GSTIN", "Party GSTIN", "क्रेता GSTIN", "Customer GST No"]) + sep() + gstin_for(R, R.choice(list(STATES))))
    if R.random() < 0.5:
        mid.append(R.choice(["Place of Supply", "आपूर्ति का स्थान"]) + sep() + R.choice(list(STATES.values()))[0])
    # money block
    if not drop["total_inr"]:
        if doc not in ("bill_of_supply", "delivery_challan") and R.random() < 0.7:
            rate = R.choice([5, 12, 18, 28])
            taxable = round(total / (1 + rate / 100), 2)
            bottom.append(R.choice(["Taxable Value", "कर योग्य मूल्य", "Sub Total", "Basic Amount"]) + sep() + fmt_money(R, taxable))
            tax = round(total - taxable, 2)
            if R.random() < 0.5:
                bottom.append(f"CGST {rate / 2:g}%{sep()}{fmt_money(R, round(tax / 2, 2))}   SGST {rate / 2:g}%{sep()}{fmt_money(R, round(tax / 2, 2))}")
            else:
                bottom.append(f"IGST {rate}%{sep()}{fmt_money(R, tax)}")
        elif R.random() < 0.3:
            bottom.append(R.choice(["Freight", "Packing Charges", "Round Off"]) + sep() + fmt_money(R, round(R.uniform(0.01, 900), 2)))
        if wide and R.random() < 0.25:
            bottom.append(R.choice(["Discount", "Less: Trade Discount", "TCS @ 0.1%", "Advance Adjusted", "छूट"]) + sep() + fmt_money(R, round(total * R.uniform(0.001, 0.05), 2)))
        bottom.append(R.choice(S_TOTAL if shift else TOTAL_LABEL + (X_TOTAL if wide else [])) + sep() + fmt_money(R, total))
    if not drop["payment_mode"]:
        t = R.choice(S_PAY[mode] if shift else PAY[mode] + (X_PAY[mode] if wide else [])).format(utr=f"{R.choice(['HDFC', 'SBIN', 'ICIC', 'UTIB'])}{R.choice('NR')}{R.randint(10 ** 11, 10 ** 12 - 1)}", ref=R.randint(10 ** 11, 10 ** 12 - 1),
                                       upi=f"{re.sub('[^a-z]', '', n1.lower())}{R.randint(1, 99)}@{R.choice(['okhdfcbank', 'ybl', 'oksbi', 'paytm'])}", chq=R.randint(100000, 999999),
                                       bank=R.choice(BANKS), days=R.choice([15, 30, 45, 60, 90]))
        (bottom if R.random() < 0.7 else mid).append(t)
    fillers = [f"Vehicle No{sep()}{R.choice(['MH', 'GJ', 'KA', 'TN', 'DL', 'UP'])}{R.randint(1, 50):02d} {R.choice('ABCDEFGH')}{R.choice('KLMNPR')} {R.randint(1000, 9999)}",
               f"E-way Bill No{sep()}{R.randint(10 ** 11, 10 ** 12 - 1)}", f"Transporter{sep()}{R.choice(['VRL Logistics', 'TCI Freight', 'Gati', 'Safexpress', 'Self'])}",
               f"Subject to {city} jurisdiction", "E. & O.E.", "Reverse Charge: No", f"IRN{sep()}{'%032x' % R.getrandbits(128)}",
               "Interest @ 18% p.a. will be charged on overdue amounts.", "माल एक बार बिकने के बाद वापस नहीं होगा।", "Goods once sold will not be taken back.",
               "Certified that the particulars given above are true and correct.", f"Ack No{sep()}{R.randint(10 ** 14, 10 ** 15 - 1)}", "Authorised Signatory / अधिकृत हस्ताक्षरकर्ता",
               "This is a computer generated document.", f"HSN/SAC{sep()}{R.choice(['8708', '7318', '3923', '5208', '8544', '3004', '4819'])}", "कृपया भुगतान समय पर करें। धन्यवाद।",
               f"Bank{sep()}{R.choice(BANKS)}, A/c {R.randint(10 ** 10, 10 ** 11 - 1)}, IFSC {R.choice(['HDFC', 'SBIN', 'ICIC', 'BARB'])}0{R.randint(100000, 999999)}",
               f"LR No{sep()}{R.randint(1000, 99999)}", "Page 1 of 1", "Declaration: We declare that this document shows the actual price of the goods described."]
    R.shuffle(fillers)
    # assemble in one of several layouts
    layout = R.randrange(4)
    lines = ([title] if title and layout in (0, 3) else []) + top + ([title] if title and layout in (1, 2) else [])
    if layout == 3:
        R.shuffle(mid)
    lines += mid + bottom
    words = lambda ls: sum(len(l.split()) for l in ls)  # noqa: E731
    want = R.choice([86, 90, 100, 115, 135, 160, 185])
    while words(lines) < want and fillers:
        f = fillers.pop()
        lines.insert(R.randint(len(top) + 1, len(lines)), f) if R.random() < 0.4 else lines.append(f)
    # scan noise
    level = R.choice([0.0, 0.02, 0.05, 0.08, 0.12])
    if shift:
        level = 0.16
    protect = [shown_vendor, gstin, num] + ([title] if title else [])
    out = []
    for l in lines:
        is_title = title is not None and l == title
        is_pay = (not drop["payment_mode"]) and any(l == p or l.startswith(p.split("{")[0][:12]) for p in PAY[mode] + X_PAY[mode] + S_PAY[mode])
        l2 = l if (is_title or is_pay) else add_noise(R, l, level, protect)
        if wide and is_title and l.isascii() and R.random() < 0.35:      # scan errors can hit the title too
            l2 = noisy_word(R, l, 0.12)
        if is_title and R.random() < 0.5:
            l2 = " " * R.randint(4, 24) + l2
        if R.random() < 0.12:           # two short lines scanned onto one row
            out.append(l2 + "    ")
            continue
        out.append(l2 + "\n")
    text = re.sub(r"[ \t]+\n", "\n", "".join(out)).strip()
    if level and R.random() < 0.3:
        text = text.replace("\n", "\n" + R.choice(["| ", ". ", "~ ", "_ "]), 1)
    if wide:
        k = R.random()
        if k < 0.25:                    # the whole header scanned as one running paragraph
            text = re.sub(r"\s*\n\s*", R.choice(["  ", " | ", " ; ", "   "]), text)
        if R.random() < 0.08:           # all capitals; the label follows what is printed
            text = text.upper()
            if truth["vendor_name"]:
                truth["vendor_name"] = truth["vendor_name"].upper()
    n_words = len(text.split())
    return {"id": rid, "input": text, "output": {f: truth[f] for f in FIELDS}, "_words": n_words}


def build(split: str, n: int, seed: int, held_out: bool, seen: set, wide: bool = False, start: int = 0, shift: bool = False) -> list[dict]:
    R, rows = random.Random(seed), []
    while len(rows) < n:
        row = make_row(R, f"{split}-{start + len(rows) + 1:05d}", held_out, wide, shift)
        if 80 <= row.pop("_words") <= 200 and row["input"] not in seen:
            seen.add(row["input"])
            rows.append(row)
    return rows


def main() -> None:
    seen: set = set()
    splits = {"train": build("train", 1600, 7, False, seen), "val": build("val", 200, 8, True, seen), "test": build("test", 200, 9, True, seen)}
    splits["train"] += build("train", 1000, 17, False, seen, wide=True, start=1600)       # style 2 ("wide") rows
    splits["val"] += build("val", 100, 18, True, seen, wide=True, start=200)
    splits["test"] += build("test", 100, 19, True, seen, wide=True, start=200)
    splits["stress"] = build("stress", 200, 29, True, seen, wide=True, shift=True)     # evaluation only, never trained on
    for name, rows in splits.items():
        with open(HERE / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        wc = [len(r["input"].split()) for r in rows]
        nulls = {k: sum(r["output"][k] is None for r in rows) for k in FIELDS}
        print(f"{name}: {len(rows)} rows, words {min(wc)}-{max(wc)} (mean {sum(wc) / len(wc):.0f}), nulls {nulls}")
    R = random.Random(100)
    sample = R.sample(splits["train"][:1600], 60) + R.sample(splits["val"][:200], 20) + R.sample(splits["test"][:200], 20)
    R2 = random.Random(200)
    sample += R2.sample(splits["train"][1600:], 20) + R2.sample(splits["val"][200:], 10) + R2.sample(splits["test"][200:], 10)
    with open(HERE / "hand_check_140.jsonl", "w", encoding="utf-8") as f:
        for r in sample:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
