"""Faithful AA-Paperclip style multi-document screening & extraction generator.

Generates realistic extracted-text documents across the 3 AA-Paperclip domains:
  1. Receipts & Invoices (Store Returns / Accounts Payable screening + 10 facts)
  2. Resumes (Hiring rubric screening + 10 facts)
  3. AI/ML Research Papers (Area-chair screening + 10 facts)

Each document produces TWO System One requests (matching AA-Paperclip's exact structure):
  - Task 1 (decision_making): 5 screening decisions applying a policy guide:
      knockout (noul), criterion_1 (score 0..3), criterion_2 (score 0..3),
      criterion_3 (score 0..3), band (choice A/B/C/D from knockout + sum of criteria)
  - Task 2 (extraction): 10 factual extraction questions (choice/noul) with subtle
      disambiguation rules (split tender, pending payments, expected degrees, etc.)

STRICT ZERO-LEAKAGE SPLIT DESIGN:
  `split="eval"` and `split="train"` use completely disjoint entities, store/company names,
  guides, product catalogs, applicant names, paper titles/models, rubric thresholds, and RNG seeds.
"""

from __future__ import annotations

import datetime
import random
from typing import Any


# =============================================================================
# Disjoint vocabularies for eval vs train (zero overlap!)
# =============================================================================
VOCAB: dict[str, dict[str, Any]] = {
    "eval": {
        "retailer": "Voltline Electronics",
        "retailer_domain": "voltline.example",
        "retailer_b2b": "Voltline for Business",
        "other_retailers": ["BestMart Tech", "CircuitHub Retail", "ApexGadget Outlet", "MetroElectro"],
        "stores": [
            ("Voltline Kenwood #305", "7809 Montgomery Rd, Cincinnati, OH 45236"),
            ("Voltline Easton #412", "4010 Townsfair Way, Columbus, OH 43219"),
            ("Voltline Crocker #218", "189 Main St, Westlake, OH 44145"),
            ("Voltline Polaris #509", "1500 Polaris Pkwy, Columbus, OH 43240"),
        ],
        "customers": [
            "Luis Ortega", "Hannah Lindqvist", "Priya Ramanathan", "Devon Brooks",
            "Kenji Takahashi", "Nadia Kowalski", "Samuel Osei", "Claire Beaumont",
            "Tomasz Zielinski", "Mei-Ling Zhou", "Rohan Deshmukh", "Elena Petrova",
        ],
        "items": [
            ("Arcturus HD200 projector", "6455027", "ARC-HD2", 549.99),
            ("NordicSound S9 ANC headphones", "3819204", "NDS-S9", 279.00),
            ("LumenView 27\" 4K IPS monitor", "7720411", "LMV-27K", 419.50),
            ("KeyForge Tactile Pro keyboard", "1940283", "KFG-TP", 139.95),
            ("TerraByte 4TB NVMe external SSD", "5501928", "TBT-4NV", 229.99),
            ("CineCam M4 action camera", "8831045", "CCM-M4", 349.00),
            ("WaveLink Wi-Fi 7 mesh router", "2948102", "WVL-M7", 389.00),
            ("VoltDock Thunderbolt 5 hub", "9102344", "VLD-TB5", 189.50),
        ],
        "extra_items": [
            ("HDMI 2.1 braided cable 2m", "1029384", 19.99),
            ("Screen cleaning mist kit", "1048291", 12.50),
            ("USB-C 100W GaN charger", "1093842", 44.99),
            ("Surge protector 8-outlet", "1072210", 29.95),
        ],
        "hire_company": "Meridian Cloud Systems",
        "hire_role": "Senior Distributed Systems Engineer",
        "applicants": [
            "Aarav Kulkarni", "Sofia Lindholm", "Marcus Vance", "Yuki Nishimura",
            "Fatima Al-Mansoor", "Daniela Morales", "Owen Gallagher", "Tessa Van Der Berg",
            "Chidi Nwosu", "Ananya Banerjee", "Lukas Novak", "Rachel Goldstein",
        ],
        "universities": [
            "University of Michigan", "Georgia Tech", "UT Austin", "UC San Diego",
            "University of Waterloo", "ETH Zurich", "TU Munich", "University of Illinois",
        ],
        "employers": [
            "StratosDB", "Helios Compute", "Cinder Payments", "Kestrel Analytics",
            "Vanguard Logistics", "Nimbus Health", "Cobalt Robotics", "Redwood FinTech",
        ],
        "conf_name": "NeurSym 2026 (Empirical Systems Track)",
        "paper_prefixes": [
            "SparseGate", "DeltaFlow", "HyperRouter", "CalibMoE", "TokenWeave",
            "FlashBridge", "SpecAlign", "QuantPulse", "LatentMesh", "CascadeAttn",
            "OmniRoute", "SharpGate",
        ],
        "paper_venues": ["arXiv:2609", "arXiv:2610", "arXiv:2611"],
    },
    "train": {
        "retailer": "Northstar Home & Hardware",
        "retailer_domain": "northstarhw.example",
        "retailer_b2b": "Northstar Commercial Supply",
        "other_retailers": ["SummitDepot", "HarborTool Co", "Crestline Supply", "ValleyMart"],
        "stores": [
            ("Northstar Ballard #104", "5400 Ballard Ave NW, Seattle, WA 98107"),
            ("Northstar Bellevue #209", "10200 NE 8th St, Bellevue, WA 98004"),
            ("Northstar Tacoma #317", "4502 S Steele St, Tacoma, WA 98409"),
            ("Northstar Spokane #422", "4750 N Division St, Spokane, WA 99207"),
        ],
        "customers": [
            "Carlos Mendez", "Ingrid Solberg", "Vikram Nair", "Jordan Ellis",
            "Haruto Sato", "Marta Wisniewski", "Kwame Mensah", "Amelie Laurent",
            "Piotr Kaminski", "Li Wei Chen", "Siddharth Iyer", "Katarina Horvat",
        ],
        "items": [
            ("TimberPro 20V brushless drill kit", "4102931", "TMP-20V", 189.00),
            ("AeroVac Cyclonic wet/dry vacuum", "6201944", "AVC-WD", 249.50),
            ("BrightBeam 4000-lumen work light", "3301822", "BBM-4K", 79.99),
            ("IronGrip 120-piece socket set", "7402910", "IGP-120", 149.00),
            ("ThermoSense smart Wi-Fi thermostat", "8501233", "THS-SW", 199.95),
            ("QuietCut 10\" sliding miter saw", "9604821", "QCT-10M", 469.00),
            ("AquaPure under-sink RO filter", "2701934", "AQP-RO", 319.00),
            ("SteelLock biometric keypad deadbolt", "5803412", "STL-BIO", 164.50),
        ],
        "extra_items": [
            ("Contractor tape measure 25ft", "2011223", 14.99),
            ("Safety glasses anti-fog 2pk", "2044556", 11.50),
            ("Heavy-duty extension cord 50ft", "2088991", 39.99),
            ("Nitrile work gloves 50ct", "2099112", 18.95),
        ],
        "hire_company": "Atlas Data Infrastructure",
        "hire_role": "Staff Machine Learning Platform Engineer",
        "applicants": [
            "Rishi Malhotra", "Freja Lind", "Derek Holloway", "Kaito Fujimoto",
            "Layla Haddad", "Gabriel Herrera", "Maeve O'Connor", "Bram De Vries",
            "Emeka Okafor", "Neha Deshpande", "Matej Kral", "Miriam Cohen",
        ],
        "universities": [
            "University of Washington", "Cornell University", "UCLA", "Purdue University",
            "University of Toronto", "EPFL", "Imperial College London", "UW-Madison",
        ],
        "employers": [
            "QuarryAI", "Beacon Telemetry", "Fathom Bio", "Gridline Energy",
            "Harbor Freight Tech", "Orchard Commerce", "Pinnacle Security", "Vertex Media",
        ],
        "conf_name": "MLSysConf 2026 (Applied Modeling Track)",
        "paper_prefixes": [
            "PrismNet", "GatedFold", "RankMoE", "TempCalib", "StreamEmbed",
            "BlockSparse", "RouteOpt", "ScaleFuse", "AnchorAttn", "FastLogit",
            "NormShift", "CoreExpert",
        ],
        "paper_venues": ["arXiv:2605", "arXiv:2606", "arXiv:2607"],
    },
}


def _band_from(knockout: bool, total: int, thresholds: tuple[int, int, int] = (8, 6, 4)) -> str:
    if knockout:
        return "D"
    a_min, b_min, c_min = thresholds
    if total >= a_min:
        return "A"
    if total >= b_min:
        return "B"
    if total >= c_min:
        return "C"
    return "D"


# =============================================================================
# Domain 1: Receipts & Invoices (Store Returns Screening + 10 Fact Extractions)
# =============================================================================
def gen_receipt_doc(rng: random.Random, split: str, idx: int) -> dict[str, Any]:
    v = VOCAB[split]
    retailer = v["retailer"]
    domain = v["retailer_domain"]
    b2b = v["retailer_b2b"]

    # Vary thresholds slightly in train so training teaches genuine guide-reading, not memorizing 8/6/4!
    if split == "train" and rng.random() < 0.5:
        win1, win2, win3 = 10, 30, 45
        band_thresh = (8, 6, 4)
    else:
        win1, win2, win3 = 14, 30, 60
        band_thresh = (8, 6, 4)

    guide = f"""# {retailer}: store returns desk

You work the returns desk at a {retailer} store. A customer brings back one item with the document it was bought on: a till receipt, a gift receipt, an online order email, or a {b2b} invoice. The returns form gives the return date, the store, the item returned with its SKU and serial number on its label (or "none" if it has no serial number), and its condition. Any {retailer} store takes back what {retailer} sold directly. Apply this guide exactly as written, and judge only what the document and the returns form state.

The **returned item's line** is the line on the document with the same SKU as the returns form; if two lines have that SKU, it is the one with the item's serial number.

## Step 1: knock-outs

Either of these puts the return in band D, whatever it scores in step 2:
1. **Not sold by {retailer}.** The document was issued by another retailer (not {retailer}, {domain}, or {b2b}), OR the returned item's line explicitly states it was sold by a third-party Marketplace seller.
2. **Final sale.** The returned item's line is marked "Final sale" or "As-is". "Clearance" or "Open-box" alone is NOT final sale, and a "Final sale" marking on a different line item does NOT count.

## Step 2: score three criteria (0 to 3 each)

- **Criterion 1 (Time since purchase):** Days from purchase date on the document to return date on the form.
  - 3: {win1} days or fewer
  - 2: {win1 + 1} to {win2} days
  - 1: {win2 + 1} to {win3} days
  - 0: More than {win3} days (or purchase date missing)
- **Criterion 2 (Item condition):** Based on the condition stated on the returns form.
  - 3: Unopened / factory sealed
  - 2: Opened, like-new with original box and all accessories
  - 1: Opened, minor wear or missing original box/manual
  - 0: Damaged, defective due to misuse, or missing core parts
- **Criterion 3 (Proof of purchase & item match):**
  - 3: Standard receipt, online invoice, or B2B invoice showing the returned item's exact SKU AND matching serial number
  - 2: Standard receipt, online invoice, or B2B invoice showing the returned item's exact SKU (serial omitted on receipt)
  - 1: Gift receipt showing the returned item's SKU (no price shown)
  - 0: Document does not list the returned item's SKU, or serial number on the document conflicts with the form

## Step 3: band

Add the three scores from Step 2 (total 0 to 9):
- **A, refund to original payment:** no knock-out, and total {band_thresh[0]} or 9.
- **B, refund after manager approval:** no knock-out, and total {band_thresh[1]} or {band_thresh[0] - 1}.
- **C, store credit only:** no knock-out, and total {band_thresh[2]} or {band_thresh[1] - 1}.
- **D, refuse the return:** total {band_thresh[2] - 1} or less, OR any knock-out."""

    # Sample latent ground truth
    item_name, item_sku, sn_prefix, base_price = rng.choice(v["items"])
    item_serial = f"{sn_prefix}-{rng.randint(100000, 999999)}"
    customer = rng.choice(v["customers"])
    ret_store, ret_addr = rng.choice(v["stores"])
    same_store = rng.random() < 0.55
    buy_store, buy_addr = (ret_store, ret_addr) if same_store else rng.choice([s for s in v["stores"] if s[0] != ret_store])

    # Document channel
    doc_type = rng.choice(["till_receipt", "online_order", "b2b_invoice", "gift_receipt"])
    is_gift = doc_type == "gift_receipt"

    # Knock-out scenarios (with tricky false-alarm distractors!)
    ko_mode = rng.choices(
        ["none", "clearance_distractor", "other_line_final_sale", "other_retailer", "marketplace_seller", "final_sale_item"],
        weights=[0.35, 0.20, 0.15, 0.10, 0.10, 0.10],
    )[0]
    ko_not_sold = ko_mode in ("other_retailer", "marketplace_seller")
    ko_final_sale = ko_mode == "final_sale_item"
    knockout = ko_not_sold or ko_final_sale

    # Dates
    ret_date = datetime.date(2026, rng.randint(2, 11), rng.randint(1, 28))
    c1_target = rng.choices([3, 2, 1, 0], weights=[0.35, 0.30, 0.20, 0.15])[0]
    if c1_target == 3:
        delta_days = rng.randint(1, win1)
    elif c1_target == 2:
        delta_days = rng.randint(win1 + 1, win2)
    elif c1_target == 1:
        delta_days = rng.randint(win2 + 1, win3)
    else:
        delta_days = rng.randint(win3 + 1, win3 + 45)
    buy_date = ret_date - datetime.timedelta(days=delta_days)
    date_missing = (c1_target == 0 and rng.random() < 0.2)

    # Condition (Criterion 2)
    cond_choices = [
        (3, rng.choice(["Unopened (factory sealed)", "Unopened, factory seal intact"])),
        (2, rng.choice(["Opened, like-new with original box and all accessories", "Opened, mint condition, all cables and original box included"])),
        (1, rng.choice(["Opened, missing original box, works normally", "Opened, light cosmetic scuffs, original manual missing"])),
        (0, rng.choice(["Damaged casing from drop, missing power adapter", "Cracked housing and missing core mounting bracket"])),
    ]
    c2_score, cond_text = rng.choice(cond_choices)

    # Proof of purchase & SKU/serial match (Criterion 3)
    if is_gift:
        c3_score = rng.choices([1, 0], weights=[0.85, 0.15])[0]
        doc_has_sku = (c3_score == 1)
        doc_serial_mode = "omitted"
    else:
        c3_score = rng.choices([3, 2, 0], weights=[0.45, 0.40, 0.15])[0]
        if c3_score == 3:
            doc_has_sku, doc_serial_mode = True, "match"
        elif c3_score == 2:
            doc_has_sku, doc_serial_mode = True, "omitted"
        else:
            if rng.random() < 0.5:
                doc_has_sku, doc_serial_mode = False, "omitted"
            else:
                doc_has_sku, doc_serial_mode = True, "mismatch"

    total_score = c1_target + c2_score + c3_score
    band = _band_from(knockout, total_score, band_thresh)

    # Extra lines & pricing
    n_extra = rng.choice([0, 1, 2])
    extras = rng.sample(v["extra_items"], n_extra)
    has_discount = rng.random() < 0.35 and not is_gift
    discount_amt = round(base_price * 0.10, 2) if has_discount else 0.0
    subtotal = round(base_price - discount_amt + sum(e[2] for e in extras), 2)
    tax_rate = rng.choice([0.0, 0.065, 0.078, 0.092])
    tax_amt = round(subtotal * tax_rate, 2)
    total_amt = round(subtotal + tax_amt, 2)
    currency = rng.choices(["USD", "CAD"], weights=[0.82, 0.18])[0]
    curr_sym = "$" if currency == "USD" else "CA$"

    # Payment method (including tricky split-tender and unpaid/pending invoices!)
    if is_gift:
        pay_gt = "none"
        pay_lines = ["GIFT RECEIPT — Prices and payment details omitted"]
    elif doc_type == "b2b_invoice" and rng.random() < 0.45:
        pay_gt = "none"
        pay_lines = [
            f"Amount Due ({currency}): {curr_sym}{total_amt:.2f}",
            f"Payment Terms: Net 30 — ACH direct debit scheduled for {(buy_date + datetime.timedelta(days=30)).isoformat()}",
            "Paid to date: $0.00",
        ]
    else:
        pay_gt = rng.choice(["card", "cash", "bank_transfer", "other"])
        # 35% chance of split tender where primary method paid more!
        if rng.random() < 0.35 and total_amt > 60:
            small_amt = round(min(25.00, total_amt * 0.25), 2)
            big_amt = round(total_amt - small_amt, 2)
            sec_label = rng.choice(["Gift Card ****3012", "Store Credit #8841", "Cash tendered"])
            if pay_gt == "card":
                pri_label = rng.choice([f"Apple Pay ****{rng.randint(1000,9999)}", f"Visa Credit ****{rng.randint(1000,9999)}", f"Debit Tap ****{rng.randint(1000,9999)}"])
            elif pay_gt == "cash":
                pri_label = "Cash"
                sec_label = "Gift Card ****4421"
            elif pay_gt == "bank_transfer":
                pri_label = rng.choice(["ACH Bank Transfer (Settled)", "EFT Wire Payment Received"])
            else:
                pri_label = rng.choice(["PayPal Express", "Voltline Gift Card ****9011", "Store Credit Voucher"])
                sec_label = "Cash"
            # Randomize line order so highest payment isn't always first!
            pair = [f"{pri_label}: {curr_sym}{big_amt:.2f}", f"{sec_label}: {curr_sym}{small_amt:.2f}"]
            rng.shuffle(pair)
            pay_lines = pair
        else:
            if pay_gt == "card":
                pay_lines = [rng.choice([f"Apple Pay ****{rng.randint(1000,9999)} {curr_sym}{total_amt:.2f}", f"Mastercard ****{rng.randint(1000,9999)} {curr_sym}{total_amt:.2f}", f"Google Pay Tap ****{rng.randint(1000,9999)} {curr_sym}{total_amt:.2f}"])]
            elif pay_gt == "cash":
                pay_lines = [f"CASH PAID {curr_sym}{total_amt:.2f} | CHANGE {curr_sym}0.00"]
            elif pay_gt == "bank_transfer":
                pay_lines = [f"Bank Transfer (EFT/ACH) Paid {curr_sym}{total_amt:.2f}"]
            else:
                pay_lines = [rng.choice([f"PayPal ****{rng.randint(1000,9999)} {curr_sym}{total_amt:.2f}", f"Company Check #4419 {curr_sym}{total_amt:.2f}", f"Gift Card Redemption {curr_sym}{total_amt:.2f}"])]

    # Render document text
    issuer = rng.choice(v["other_retailers"]) if ko_mode == "other_retailer" else (
        domain if doc_type == "online_order" else (b2b if doc_type == "b2b_invoice" else retailer)
    )
    doc_date_str = "" if date_missing else buy_date.strftime(rng.choice(["%m/%d/%Y", "%B %d, %Y", "%Y-%m-%d"]))
    ret_date_str = ret_date.strftime("%B %d, %Y")

    # Build item line
    if doc_has_sku:
        shown_sku = item_sku
        shown_name = item_name
    else:
        shown_sku = str(rng.randint(9000001, 9999999))
        shown_name = "Universal Accessory Bundle"

    if doc_serial_mode == "match":
        sn_str = f" S/N {item_serial}"
    elif doc_serial_mode == "mismatch":
        sn_str = f" S/N {sn_prefix}-{rng.randint(100000, 999999)}"
        if sn_str.endswith(item_serial):
            sn_str = f" S/N {sn_prefix}-000001"
    else:
        sn_str = ""

    tag_str = ""
    if ko_mode == "final_sale_item":
        tag_str = rng.choice([" [FINAL SALE]", " (As-is)"])
    elif ko_mode == "clearance_distractor":
        tag_str = rng.choice([" [Clearance]", " (Open-box)"])
    elif ko_mode == "marketplace_seller":
        tag_str = " [Sold by: QuickDeals Marketplace Seller]"

    item_price_str = "" if is_gift else f" {curr_sym}{base_price:.2f}"
    lines_txt = [f"1x {shown_name} SKU {shown_sku}{sn_str}{tag_str}{item_price_str}"]
    if has_discount:
        lines_txt.append(f"   Member Promo Discount (-10%): -{curr_sym}{discount_amt:.2f}")
    for ei, (ename, esku, eprice) in enumerate(extras):
        etag = " [FINAL SALE]" if (ko_mode == "other_line_final_sale" and ei == 0) else ""
        ep = "" if is_gift else f" {curr_sym}{eprice:.2f}"
        lines_txt.append(f"1x {ename} SKU {esku}{etag}{ep}")
    if ko_mode == "other_line_final_sale" and not extras:
        ename, esku, eprice = v["extra_items"][0]
        ep = "" if is_gift else f" {curr_sym}{eprice:.2f}"
        lines_txt.append(f"1x {ename} SKU {esku} [FINAL SALE]{ep}")
        n_extra = 1
        subtotal = round(subtotal + eprice, 2)
        tax_amt = round(subtotal * tax_rate, 2)
        total_amt = round(subtotal + tax_amt, 2)

    doc_header = {
        "till_receipt": f"{issuer}\n{buy_store}\n{buy_addr}\nSales Receipt No: {rng.randint(1000,9999)}-{rng.randint(10000,99999)}",
        "online_order": f"{issuer} — Online Order Confirmation\nOrder #{rng.randint(10000000,99999999)}\nFulfilled via {issuer} Web Store",
        "b2b_invoice": f"{issuer}\nCommercial Tax Invoice #{rng.randint(50000,99999)}\nBill To: {customer} / Corporate Account",
        "gift_receipt": f"{issuer}\n{buy_store}\n{buy_addr}\nGIFT RECEIPT #{rng.randint(10000,99999)}",
    }[doc_type]

    totals_block = "" if is_gift else (
        f"Subtotal: {curr_sym}{subtotal:.2f}\n"
        f"Tax ({tax_rate * 100:.1f}%): {curr_sym}{tax_amt:.2f}\n"
        f"TOTAL {currency}: {curr_sym}{total_amt:.2f}\n"
    )
    doc_body = (
        f"{doc_header}\n"
        + (f"Date: {doc_date_str}\n" if doc_date_str else "Date: [illegible]\n")
        + "\n".join(lines_txt)
        + "\n"
        + totals_block
        + "\n".join(pay_lines)
    )

    form_and_doc = (
        f"# Returns Form\n\n"
        f"Submitted to: {retailer}\n"
        f"Customer: {customer}\n"
        f"Return date: {ret_date_str}\n"
        f"Return store: {ret_store}\n"
        f"Item returned: {item_name}\n"
        f"Item SKU: {item_sku}\n"
        f"Item serial: {item_serial}\n"
        f"Condition: {cond_text}\n"
        f"Document: scan_{idx:04d}.pdf (extracted text)\n\n"
        f"---\n\n{doc_body}"
    )

    # Task 1: 5 screening decisions
    task1_state = f"{guide}\n\n---\n\n{form_and_doc}"
    task1_questions = {
        "knockout": {
            "type": "noul",
            "instructions": "Does either knock-out in Step 1 of the guide apply to this return?",
            "criteria": {
                "true": "Yes, a knock-out in Step 1 applies (return is automatically band D).",
                "false": "No knock-out applies under Step 1.",
            },
        },
        "criterion_1": {
            "type": "score",
            "instructions": "Score Criterion 1 (Time since purchase) from 0 to 3 per Step 2 of the guide.",
            "criteria": [
                f"0: More than {win3} days or purchase date missing",
                f"1: {win2 + 1} to {win3} days",
                f"2: {win1 + 1} to {win2} days",
                f"3: {win1} days or fewer",
            ],
        },
        "criterion_2": {
            "type": "score",
            "instructions": "Score Criterion 2 (Item condition) from 0 to 3 per Step 2 of the guide.",
            "criteria": [
                "0: Damaged, defective due to misuse, or missing core parts",
                "1: Opened, minor wear or missing original box/manual",
                "2: Opened, like-new with original box and all accessories",
                "3: Unopened / factory sealed",
            ],
        },
        "criterion_3": {
            "type": "score",
            "instructions": "Score Criterion 3 (Proof of purchase & item match) from 0 to 3 per Step 2 of the guide.",
            "criteria": [
                "0: Document does not list the returned SKU, or serial conflicts with form",
                "1: Gift receipt showing the returned SKU",
                "2: Standard receipt/invoice showing returned SKU (serial omitted)",
                "3: Standard receipt/invoice showing returned SKU AND matching serial number",
            ],
        },
        "band": {
            "type": "choice",
            "instructions": "Which final return band (A, B, C, or D) does this return fall into per Step 3 of the guide?",
            "criteria": {
                "A": f"No knock-out and Step 2 total is {band_thresh[0]} or 9 (refund to original payment).",
                "B": f"No knock-out and Step 2 total is {band_thresh[1]} or {band_thresh[0] - 1} (refund after manager approval).",
                "C": f"No knock-out and Step 2 total is {band_thresh[2]} or {band_thresh[1] - 1} (store credit only).",
                "D": f"Any knock-out applies OR Step 2 total is {band_thresh[2] - 1} or less (refuse return).",
            },
        },
    }
    task1_gold = {
        "knockout": "true" if knockout else "false",
        "criterion_1": str(c1_target),
        "criterion_2": str(c2_score),
        "criterion_3": str(c3_score),
        "band": band,
    }

    # Task 2: 10 extraction facts (document + form only, no guide needed)
    n_items_total = 1 + n_extra
    price_bucket = (
        "not_shown" if is_gift else (
            "under_200" if total_amt < 200 else ("200_to_400" if total_amt <= 400 else "over_400")
        )
    )
    tax_bucket = (
        "not_shown" if is_gift else (
            "zero" if tax_rate == 0.0 else ("under_7pct" if tax_rate < 0.07 else "7pct_or_more")
        )
    )
    doc_channel_gt = doc_type
    same_store_gt = "yes" if (doc_type in ("till_receipt", "gift_receipt") and same_store and ko_mode != "other_retailer") else (
        "not_applicable" if doc_type in ("online_order", "b2b_invoice") else "no"
    )

    task2_questions = {
        "ext_payment": {
            "type": "choice",
            "instructions": "How was it paid? If more than one payment is shown, answer for the method that paid the largest amount. A scheduled or future payment (such as Net 30 direct debit not yet collected) does not count as a payment.",
            "criteria": {
                "card": "A credit or debit card, including tapping a card or phone (Apple Pay, Google Pay).",
                "cash": "Cash.",
                "bank_transfer": "A settled bank transfer, direct debit, EFT, or ACH payment.",
                "other": "Something else: cheque, gift card, store credit, or PayPal.",
                "none": "No completed payment is shown.",
            },
        },
        "ext_doc_type": {
            "type": "choice",
            "instructions": "What type of purchase document was submitted?",
            "criteria": {
                "till_receipt": "In-store sales/till receipt.",
                "online_order": "Online order confirmation.",
                "b2b_invoice": "Business/commercial tax invoice.",
                "gift_receipt": "Gift receipt.",
            },
        },
        "ext_currency": {
            "type": "choice",
            "instructions": "What currency is the document priced in?",
            "criteria": {
                "USD": "US Dollars (USD / $).",
                "CAD": "Canadian Dollars (CAD / CA$).",
                "none": "No prices or currency are shown.",
            },
        },
        "ext_total_bucket": {
            "type": "choice",
            "instructions": "Which bracket does the document's grand TOTAL fall into?",
            "criteria": {
                "under_200": "Strictly under 200.",
                "200_to_400": "Between 200 and 400 inclusive.",
                "over_400": "Strictly over 400.",
                "not_shown": "No total price is shown on the document.",
            },
        },
        "ext_tax_bucket": {
            "type": "choice",
            "instructions": "What sales tax rate is shown on the document?",
            "criteria": {
                "zero": "0.0% tax.",
                "under_7pct": "Greater than 0% and strictly under 7%.",
                "7pct_or_more": "7% or higher.",
                "not_shown": "No tax line is shown.",
            },
        },
        "ext_item_count": {
            "type": "choice",
            "instructions": "How many distinct product line items are listed on the purchase document (excluding discount lines)?",
            "criteria": {"1": "1 item", "2": "2 items", "3": "3 items"},
        },
        "ext_discount": {
            "type": "noul",
            "instructions": "Does the purchase document include a promotional or member discount line?",
        },
        "ext_serial_printed": {
            "type": "noul",
            "instructions": "Is any serial number (S/N) printed on the purchase document itself?",
        },
        "ext_same_store": {
            "type": "choice",
            "instructions": "Was the purchase made at the same physical store where the item is being returned?",
            "criteria": {
                "yes": "Yes, the same physical store location and retailer.",
                "no": "No, a different physical store location or different retailer.",
                "not_applicable": "Not applicable (online order or commercial invoice without a retail store).",
            },
        },
        "ext_any_final_sale_text": {
            "type": "noul",
            "instructions": "Does the text 'FINAL SALE' or 'As-is' appear anywhere on the purchase document (on any line item)?",
        },
    }
    task2_gold = {
        "ext_payment": pay_gt,
        "ext_doc_type": doc_channel_gt,
        "ext_currency": "none" if is_gift else currency,
        "ext_total_bucket": price_bucket,
        "ext_tax_bucket": tax_bucket,
        "ext_item_count": str(n_items_total),
        "ext_discount": "true" if has_discount else "false",
        "ext_serial_printed": "true" if doc_serial_mode in ("match", "mismatch") else "false",
        "ext_same_store": same_store_gt,
        "ext_any_final_sale_text": "true" if ko_mode in ("final_sale_item", "other_line_final_sale") else "false",
    }

    return {
        "doc_id": f"paperclip_{split}_receipt_{idx:04d}",
        "domain": "receipts_invoices",
        "tasks": [
            {"task_name": "decision_making", "state": task1_state, "questions": task1_questions, "gold": task1_gold},
            {"task_name": "extraction", "state": form_and_doc, "questions": task2_questions, "gold": task2_gold},
        ],
    }


# =============================================================================
# Domain 2: Resumes (Candidate Screening + 10 Fact Extractions)
# =============================================================================
def gen_resume_doc(rng: random.Random, split: str, idx: int) -> dict[str, Any]:
    v = VOCAB[split]
    company = v["hire_company"]
    role = v["hire_role"]

    guide = f"""# {company}: Candidate Screening Guide ({role})

Screen the candidate's application form and resume strictly using this guide. Count only COMPLETED full-time industry engineering experience (do not count university internships, TA positions, or overlapping date ranges twice).

## Step 1: knock-outs

Either of these puts the candidate in band D regardless of Step 2 scores:
1. **Work authorization / location mismatch.** The role requires US work authorization without immediate sponsorship AND willingness to work hybrid in-office at least 3 days/week. If the application states sponsorship is required OR "remote only", this knock-out applies.
2. **Missing baseline degree or equivalent.** Candidate has neither a completed Bachelor's/Master's/PhD in a STEM field NOR at least 4 years of full-time software/systems engineering experience. (Degrees listed as "Expected" or "In Progress" are NOT completed.)

## Step 2: score three criteria (0 to 3 each)

- **Criterion 1 (Full-time industry experience):** Total completed full-time engineering years (excluding internships).
  - 3: 7 or more years
  - 2: 4 to 6 years
  - 1: 2 to 3 years
  - 0: Less than 2 years
- **Criterion 2 (Core technical stack match):** Evidence of production systems work in Go/Rust/C++, Kubernetes/distributed consensus, and observability/incident response.
  - 3: All 3 areas explicitly demonstrated in production roles
  - 2: 2 of the 3 areas demonstrated
  - 1: 1 of the 3 areas demonstrated
  - 0: None of the 3 areas demonstrated
- **Criterion 3 (Leadership & scope):**
  - 3: Led a multi-team architecture/org initiative OR managed 5+ engineers
  - 2: Tech lead for a single team (2–4 engineers) or owned a critical production service end-to-end
  - 1: Senior IC contributing independently without formal team/service ownership
  - 0: Entry/junior IC scope only

## Step 3: band

Add the three scores from Step 2 (total 0 to 9):
- **A, Fast-track onsite:** no knock-out and total 8 or 9.
- **B, Hiring manager screen:** no knock-out and total 6 or 7.
- **C, Recruiter phone screen:** no knock-out and total 4 or 5.
- **D, Reject:** total 3 or less, OR any knock-out."""

    name = rng.choice(v["applicants"])
    uni = rng.choice(v["universities"])
    emps = rng.sample(v["employers"], 3)

    # Authorization & work mode
    sponsorship = rng.random() < 0.14
    remote_only = rng.random() < 0.14
    ko_auth = sponsorship or remote_only

    # Education (with tricky "Expected" in-progress degree!)
    deg_type = rng.choices(["phd", "ms", "bs", "bs_in_progress", "non_stem_ba"], weights=[0.18, 0.30, 0.32, 0.10, 0.10])[0]
    has_completed_stem = deg_type in ("phd", "ms", "bs")

    # Experience years (separate from internship distractor!)
    c1_score = rng.choices([3, 2, 1, 0], weights=[0.30, 0.35, 0.20, 0.15])[0]
    if c1_score == 3:
        ft_years = rng.randint(7, 11)
    elif c1_score == 2:
        ft_years = rng.randint(4, 6)
    elif c1_score == 1:
        ft_years = rng.randint(2, 3)
    else:
        ft_years = rng.randint(0, 1)

    has_internship = rng.random() < 0.55  # distractor: 1 year internship should NOT be counted!
    ko_degree = (not has_completed_stem) and (ft_years < 4)
    knockout = ko_auth or ko_degree

    # Tech stack areas (0..3)
    stack_flags = {
        "systems_lang": rng.random() < 0.7,
        "k8s_dist": rng.random() < 0.65,
        "observability": rng.random() < 0.65,
    }
    c2_score = sum(int(x) for x in stack_flags.values())

    # Leadership (0..3)
    c3_score = rng.choices([3, 2, 1, 0], weights=[0.25, 0.35, 0.25, 0.15])[0]
    total_score = c1_score + c2_score + c3_score
    band = _band_from(knockout, total_score)

    # Employment status, certifications, publications, direct reports
    currently_employed = rng.random() < 0.78
    end_year = 2026 if currently_employed else 2025
    start_year = end_year - ft_years
    mid_year = start_year + max(1, ft_years // 2)

    direct_reports = (
        rng.randint(6, 14) if (c3_score == 3 and rng.random() < 0.6) else (
            rng.randint(2, 4) if (c3_score == 2 and rng.random() < 0.45) else 0
        )
    )
    has_certs = rng.random() < 0.40
    cert_expired = has_certs and (rng.random() < 0.35)
    has_pubs = rng.random() < 0.35
    primary_lang = rng.choice(["Rust", "Go", "C++"]) if stack_flags["systems_lang"] else rng.choice(["Python", "TypeScript", "Java"])
    region = rng.choice(["US-West", "US-East", "US-Midwest"])

    # Compose resume text
    title_by_c3 = {
        3: f"Engineering Manager / Principal Systems Architect ({direct_reports} direct reports)" if direct_reports >= 5 else "Principal Systems Architect (cross-org technical lead across 4 teams)",
        2: f"Staff Engineer & Tech Lead (team of {max(direct_reports, 3)}, end-to-end owner of core ingestion service)",
        1: "Senior Software Engineer (independent contributor)",
        0: "Junior Software Engineer",
    }[c3_score]

    bullets = []
    if stack_flags["systems_lang"]:
        bullets.append(f"- Built high-throughput production storage services in {primary_lang} handling 180k req/s.")
    else:
        bullets.append(f"- Developed internal web dashboards and CRUD microservices in {primary_lang}.")
    if stack_flags["k8s_dist"]:
        bullets.append("- Designed multi-region Kubernetes control planes and Raft-based distributed consensus clusters.")
    if stack_flags["observability"]:
        bullets.append("- Owned production observability (OpenTelemetry/Prometheus) and led SEV-1 incident response.")
    if c3_score == 3 and direct_reports == 0:
        bullets.append("- Spearheaded a multi-team platform migration spanning 4 engineering teams and 30+ engineers.")
    elif c3_score == 2:
        bullets.append("- Owned the core billing pipeline end-to-end as team tech lead.")

    edu_str = {
        "phd": f"Ph.D. in Computer Science, {uni} (Completed {start_year - 1})",
        "ms": f"M.S. in Computer Engineering, {uni} (Completed {start_year - 1})",
        "bs": f"B.S. in Computer Science, {uni} (Completed {start_year - 1})",
        "bs_in_progress": f"B.S. in Computer Science, {uni} (Expected May 2027 — In Progress)",
        "non_stem_ba": f"B.A. in Art History, {uni} (Completed {start_year - 1})",
    }[deg_type]

    exp_lines = []
    if ft_years >= 2:
        exp_lines.append(
            f"{emps[0]} — {title_by_c3} ({mid_year}–{'Present' if currently_employed else end_year})\n"
            + "\n".join(bullets)
        )
        exp_lines.append(
            f"{emps[1]} — Software Engineer ({start_year}–{mid_year})\n"
            f"- Built backend data pipelines and automated CI/CD workflows."
        )
    elif ft_years == 1:
        exp_lines.append(
            f"{emps[0]} — {title_by_c3} ({end_year - 1}–{'Present' if currently_employed else end_year})\n"
            + "\n".join(bullets)
        )
    else:
        exp_lines.append(
            f"{emps[0]} — Full-Time Associate Developer (6 months, Jan {end_year}–Jun {end_year})\n"
            + "\n".join(bullets)
        )

    if has_internship:
        exp_lines.append(
            f"{emps[2]} — Software Engineering Intern (12 months, {start_year - 1}–{start_year})\n"
            f"- Summer/co-op university internship assisting with test automation."
        )

    cert_line = (
        f"Certifications: CKA (Kubernetes Administrator, {'Expired 2024' if cert_expired else 'Active through 2028'})"
        if has_certs
        else "Certifications: None listed"
    )
    pub_line = (
        "Publications: 'Fault-Tolerant Log Replication at Scale', USENIX ATC 2025."
        if has_pubs
        else "Publications: None"
    )

    resume_doc = (
        f"# Application Form\n"
        f"Candidate: {name}\n"
        f"Location: {region}\n"
        f"US Work Authorization: {'Requires H-1B sponsorship' if sponsorship else 'Authorized to work in the US without sponsorship'}\n"
        f"Work Arrangement Preference: {'Remote only (unable to commute)' if remote_only else 'Hybrid (3-4 days/week in office)'}\n\n"
        f"---\n\n"
        f"# Resume: {name}\n\n"
        f"## Experience\n" + "\n\n".join(exp_lines) + "\n\n"
        f"## Education\n{edu_str}\n\n"
        f"## Additional\n{cert_line}\n{pub_line}"
    )

    task1_state = f"{guide}\n\n---\n\n{resume_doc}"
    task1_questions = {
        "knockout": {
            "type": "noul",
            "instructions": "Does either knock-out in Step 1 of the guide apply to this candidate?",
            "criteria": {
                "true": "Yes, a Step 1 knock-out applies (candidate is band D).",
                "false": "No Step 1 knock-out applies.",
            },
        },
        "criterion_1": {
            "type": "score",
            "instructions": "Score Criterion 1 (Full-time industry experience, excluding internships) from 0 to 3 per Step 2.",
            "criteria": ["0: Less than 2 years", "1: 2 to 3 years", "2: 4 to 6 years", "3: 7 or more years"],
        },
        "criterion_2": {
            "type": "score",
            "instructions": "Score Criterion 2 (Core technical stack match across the 3 listed areas) from 0 to 3 per Step 2.",
            "criteria": ["0: 0 of 3 areas", "1: 1 of 3 areas", "2: 2 of 3 areas", "3: All 3 areas"],
        },
        "criterion_3": {
            "type": "score",
            "instructions": "Score Criterion 3 (Leadership & scope) from 0 to 3 per Step 2.",
            "criteria": [
                "0: Entry/junior IC scope only",
                "1: Senior IC without formal team/service ownership",
                "2: Tech lead (2-4 engineers) or end-to-end service owner",
                "3: Multi-team architecture/org lead or managed 5+ engineers",
            ],
        },
        "band": {
            "type": "choice",
            "instructions": "Which final screening band (A, B, C, or D) applies per Step 3 of the guide?",
            "criteria": {
                "A": "No knock-out and total 8-9 (Fast-track onsite).",
                "B": "No knock-out and total 6-7 (Hiring manager screen).",
                "C": "No knock-out and total 4-5 (Recruiter phone screen).",
                "D": "Any knock-out OR total <= 3 (Reject).",
            },
        },
    }
    task1_gold = {
        "knockout": "true" if knockout else "false",
        "criterion_1": str(c1_score),
        "criterion_2": str(c2_score),
        "criterion_3": str(c3_score),
        "band": band,
    }

    highest_deg_gt = {
        "phd": "phd",
        "ms": "masters",
        "bs": "bachelors",
        "bs_in_progress": "none_completed",
        "non_stem_ba": "bachelors",
    }[deg_type]
    reports_gt = "none" if direct_reports == 0 else ("1_to_4" if direct_reports <= 4 else "5_or_more")
    cert_gt = "none" if not has_certs else ("expired" if cert_expired else "active")

    task2_questions = {
        "ext_degree": {
            "type": "choice",
            "instructions": "What is the candidate's highest COMPLETED degree (ignore degrees marked Expected or In Progress)?",
            "criteria": {
                "phd": "Ph.D. / Doctorate",
                "masters": "Master's degree (M.S./M.A.)",
                "bachelors": "Bachelor's degree (B.S./B.A.)",
                "none_completed": "No completed university degree shown",
            },
        },
        "ext_stem_degree": {
            "type": "noul",
            "instructions": "Has the candidate COMPLETED a STEM degree (Computer Science, Computer Engineering, etc.)?",
        },
        "ext_employed": {
            "type": "noul",
            "instructions": "Is the candidate currently employed (most recent role lists 'Present')?",
        },
        "ext_sponsorship": {
            "type": "noul",
            "instructions": "Does the candidate require US work visa sponsorship?",
        },
        "ext_remote_only": {
            "type": "noul",
            "instructions": "Does the candidate restrict their work arrangement to remote only?",
        },
        "ext_primary_lang": {
            "type": "choice",
            "instructions": "Which programming language is highlighted in the candidate's most recent role?",
            "criteria": {
                "systems": "Rust, Go, or C++",
                "other": "Python, TypeScript, or Java",
            },
        },
        "ext_direct_reports": {
            "type": "choice",
            "instructions": "How many direct reports are explicitly stated for the candidate?",
            "criteria": {
                "none": "None stated",
                "1_to_4": "1 to 4 direct reports",
                "5_or_more": "5 or more direct reports",
            },
        },
        "ext_cert_status": {
            "type": "choice",
            "instructions": "What is the status of the candidate's listed technical certification?",
            "criteria": {
                "active": "Active / current certification listed",
                "expired": "Only an expired certification is listed",
                "none": "No certification listed",
            },
        },
        "ext_publications": {
            "type": "noul",
            "instructions": "Does the resume list at least one peer-reviewed publication?",
        },
        "ext_region": {
            "type": "choice",
            "instructions": "Which geographic region is listed on the application form?",
            "criteria": {
                "US-West": "US-West",
                "US-East": "US-East",
                "US-Midwest": "US-Midwest",
            },
        },
    }
    task2_gold = {
        "ext_degree": highest_deg_gt,
        "ext_stem_degree": "true" if has_completed_stem else "false",
        "ext_employed": "true" if currently_employed else "false",
        "ext_sponsorship": "true" if sponsorship else "false",
        "ext_remote_only": "true" if remote_only else "false",
        "ext_primary_lang": "systems" if stack_flags["systems_lang"] else "other",
        "ext_direct_reports": reports_gt,
        "ext_cert_status": cert_gt,
        "ext_publications": "true" if has_pubs else "false",
        "ext_region": region,
    }

    return {
        "doc_id": f"paperclip_{split}_resume_{idx:04d}",
        "domain": "resumes",
        "tasks": [
            {"task_name": "decision_making", "state": task1_state, "questions": task1_questions, "gold": task1_gold},
            {"task_name": "extraction", "state": resume_doc, "questions": task2_questions, "gold": task2_gold},
        ],
    }


# =============================================================================
# Domain 3: AI/ML Research Papers (Area-Chair Screening + 10 Fact Extractions)
# =============================================================================
def gen_ml_paper_doc(rng: random.Random, split: str, idx: int) -> dict[str, Any]:
    v = VOCAB[split]
    conf = v["conf_name"]
    prefix = rng.choice(v["paper_prefixes"])
    venue = rng.choice(v["paper_venues"])

    guide = f"""# {conf}: Area-Chair Triage Guide

Evaluate the submitted research paper summary strictly against this guide.

## Step 1: knock-outs

Either of these puts the submission in band D regardless of Step 2 scores:
1. **No empirical evaluation on public benchmarks.** The paper reports only synthetic toy tasks or purely theoretical/position arguments with zero public benchmark results.
2. **Test-set contamination / unverified claims.** The paper acknowledges evaluating on training-contaminated test splits OR omits all hyperparameter and compute details entirely while claiming SOTA.

## Step 2: score three criteria (0 to 3 each)

- **Criterion 1 (Benchmark breadth & baseline strength):**
  - 3: 5+ public benchmarks against recent frontier/open SOTA baselines
  - 2: 3–4 public benchmarks against strong recent baselines
  - 1: 1–2 public benchmarks or outdated baselines only
  - 0: Zero public benchmarks
- **Criterion 2 (Ablations & statistical rigor):**
  - 3: Systematic component ablations AND multi-seed variance / confidence intervals reported
  - 2: Systematic ablations without multi-seed error bars
  - 1: Minimal single-factor ablation only
  - 0: No ablations and no variance/significance reporting
- **Criterion 3 (Reproducibility & open artifacts):**
  - 3: Both training/eval code AND model weights are publicly released right now (note: "will be released upon acceptance" does NOT count as currently released)
  - 2: Either code OR weights currently released (not both), with full hyperparameters reported
  - 1: Neither code nor weights currently released, but full hyperparameters & compute budget reported
  - 0: Closed artifacts AND missing hyperparameters/compute details

## Step 3: band

Add the three scores from Step 2 (total 0 to 9):
- **A, Oral / Spotlight:** no knock-out and total 8 or 9.
- **B, Poster Accept:** no knock-out and total 6 or 7.
- **C, Borderline / Revision:** no knock-out and total 4 or 5.
- **D, Reject / Desk Reject:** total 3 or less, OR any knock-out."""

    arch = rng.choice(["moe", "dense_transformer", "hybrid_ssm", "diffusion"])
    arch_desc = {
        "moe": "sparse Mixture-of-Experts (MoE) architecture with 128 routed experts",
        "dense_transformer": "dense decoder-only Transformer with grouped-query attention",
        "hybrid_ssm": "hybrid state-space (Gated DeltaNet) and sparse full-attention architecture",
        "diffusion": "discrete masked diffusion language model with parallel block denoising",
    }[arch]

    scale = rng.choice(["under_4b", "4b_to_20b", "over_20b"])
    param_txt = {
        "under_4b": rng.choice(["1.7B", "2.8B", "3.2B"]),
        "4b_to_20b": rng.choice(["7.5B", "12B", "14B"]),
        "over_20b": rng.choice(["32B", "48B (4B active)", "72B"]),
    }[scale]

    modality = rng.choice(["text_only", "vision_language", "audio_multimodal"])
    mod_txt = {
        "text_only": "text-only inputs and outputs",
        "vision_language": "natively multimodal text and image inputs",
        "audio_multimodal": "unified text, image, and speech audio inputs",
    }[modality]

    paradigm = rng.choice(["pretraining", "sft_lora", "rl_posttrain", "distillation"])
    par_txt = {
        "pretraining": "from-scratch pretraining on 4.2T tokens",
        "sft_lora": "parameter-efficient BF16 LoRA supervised fine-tuning",
        "rl_posttrain": "verifiable-reward reinforcement learning (GRPO) post-training",
        "distillation": "on-policy logit distillation from a larger teacher ensemble",
    }[paradigm]

    hw = rng.choice(["h100_h200", "b200", "tpu", "not_stated"])
    hw_txt = {
        "h100_h200": rng.choice(["64x NVIDIA H100 80GB GPUs", "16x NVIDIA H200 141GB GPUs"]),
        "b200": "32x NVIDIA B200 GPUs",
        "tpu": "128 TPU v6e chips",
        "not_stated": "undisclosed accelerator cluster",
    }[hw]

    ctx = rng.choice(["short_8k", "mid_32k_128k", "long_1m"])
    ctx_txt = {"short_8k": "8,192 tokens", "mid_32k_128k": "131,072 tokens", "long_1m": "1,048,576 tokens"}[ctx]

    # Step 2 scores & knock-outs
    c1_score = rng.choices([3, 2, 1, 0], weights=[0.35, 0.35, 0.20, 0.10])[0]
    c2_score = rng.choices([3, 2, 1, 0], weights=[0.30, 0.35, 0.20, 0.15])[0]
    c3_score = rng.choices([3, 2, 1, 0], weights=[0.30, 0.30, 0.25, 0.15])[0]

    contaminated = rng.random() < 0.12
    ko_no_bench = (c1_score == 0)
    ko_contam_or_omit = contaminated or (c3_score == 0)
    knockout = ko_no_bench or ko_contam_or_omit

    total_score = c1_score + c2_score + c3_score
    band = _band_from(knockout, total_score)

    # Release artifact phrasing (with tricky "will be released upon acceptance"!)
    if c3_score == 3:
        rel_gt = "both"
        rel_txt = f"Both training/evaluation code and model checkpoints are publicly available now at https://github.com/anon/{prefix.lower()} and Hugging Face."
        hp_txt = f"Full hyperparameters (LR=2e-4 cosine, batch size 256, BF16) and compute budget ({hw_txt}, 420 GPU-hours) are detailed in Appendix A."
    elif c3_score == 2:
        rel_gt = rng.choice(["code_only", "weights_only"])
        if rel_gt == "code_only":
            rel_txt = "Evaluation and training code are publicly released now; model weights remain internal due to licensing."
        else:
            rel_txt = "Model weights are publicly released now on Hugging Face; training scripts are not released."
        hp_txt = f"Full hyperparameters (LR=1e-4, AdamW, warmup 5%) and compute ({hw_txt}) are reported in Section 4."
    elif c3_score == 1:
        rel_gt = "none_released"
        rel_txt = rng.choice([
            "Code and model weights will be released upon acceptance.",
            "Artifacts are currently private and not publicly released.",
        ])
        hp_txt = f"Complete hyperparameter tables and compute usage ({hw_txt}, 180 hours) are provided in Section 4."
    else:
        rel_gt = "none_released"
        rel_txt = "Code and weights are proprietary and not released."
        hp_txt = "Hyperparameter schedules, batch sizes, and total compute budget are omitted from the manuscript; the authors claim SOTA."

    bench_txt = {
        3: "Evaluated across 7 public benchmarks (MMLU-Pro, GSM8K, GPQA, When2Call, EvalSafe, DocVQA, LongBench) against strong recent 2026 frontier and open SOTA baselines.",
        2: "Evaluated on 4 public benchmarks (MMLU-Pro, GSM8K, When2Call, DocVQA) against strong recent open baselines.",
        1: "Evaluated on 2 public benchmarks (SST-2 and AG News) compared only against 2023 baselines.",
        0: "No public benchmarks are evaluated; the paper presents only a synthetic toy simulation and position arguments.",
    }[c1_score]

    ablation_txt = {
        3: "Includes systematic ablations over loss weights, rank, and routing temperature, reporting mean and 95% confidence intervals across 5 random seeds.",
        2: "Includes systematic component ablations across architecture and loss terms; single-seed point estimates are reported without error bars.",
        1: "Includes one brief sensitivity check on learning rate only, with no statistical variance reported.",
        0: "No ablation studies and no variance or significance tests are reported.",
    }[c2_score]

    contam_txt = (
        "Data Audit Note: A post-hoc check revealed that 18% of evaluation test examples overlapped with the fine-tuning corpus."
        if contaminated
        else "Data Audit Note: Strict n-gram and document-ID deduplication confirmed zero overlap with evaluation test sets."
    )

    data_prov = rng.choice(["public_only", "proprietary_only", "mixed"])
    data_txt = {
        "public_only": "All training data comes exclusively from public open-licensed datasets.",
        "proprietary_only": "Trained exclusively on internal proprietary enterprise logs.",
        "mixed": "Trained on a mixture of public open benchmarks and proprietary synthetic traces.",
    }[data_prov]

    paper_doc = (
        f"# Paper Submission: {prefix}: Calibrated Single-Pass Decisions at {param_txt} Scale ({venue}.{rng.randint(10000,99999)})\n\n"
        f"## Architecture & Method\n"
        f"We introduce {prefix}, a {param_txt} parameter model using a {arch_desc} supporting {mod_txt} "
        f"with a native context window of {ctx_txt}. The model is trained via {par_txt}. {data_txt}\n\n"
        f"## Experimental Evaluation\n{bench_txt}\n{ablation_txt}\n{contam_txt}\n\n"
        f"## Reproducibility & Compute\n{rel_txt}\n{hp_txt}"
    )

    task1_state = f"{guide}\n\n---\n\n{paper_doc}"
    task1_questions = {
        "knockout": {
            "type": "noul",
            "instructions": "Does either knock-out in Step 1 of the Area-Chair Triage Guide apply to this paper?",
            "criteria": {
                "true": "Yes, a Step 1 knock-out applies (paper is band D).",
                "false": "No Step 1 knock-out applies.",
            },
        },
        "criterion_1": {
            "type": "score",
            "instructions": "Score Criterion 1 (Benchmark breadth & baseline strength) from 0 to 3 per Step 2.",
            "criteria": [
                "0: Zero public benchmarks",
                "1: 1-2 public benchmarks or outdated baselines only",
                "2: 3-4 public benchmarks against strong recent baselines",
                "3: 5+ public benchmarks against recent frontier/open SOTA baselines",
            ],
        },
        "criterion_2": {
            "type": "score",
            "instructions": "Score Criterion 2 (Ablations & statistical rigor) from 0 to 3 per Step 2.",
            "criteria": [
                "0: No ablations and no variance/significance reporting",
                "1: Minimal single-factor ablation only",
                "2: Systematic ablations without multi-seed error bars",
                "3: Systematic ablations AND multi-seed variance / confidence intervals",
            ],
        },
        "criterion_3": {
            "type": "score",
            "instructions": "Score Criterion 3 (Reproducibility & open artifacts) from 0 to 3 per Step 2.",
            "criteria": [
                "0: Closed artifacts AND missing hyperparameters/compute details",
                "1: Neither code nor weights currently released, but full hyperparameters & compute reported",
                "2: Either code OR weights currently released (not both), with full hyperparameters reported",
                "3: Both code AND weights are publicly released right now",
            ],
        },
        "band": {
            "type": "choice",
            "instructions": "Which final triage band (A, B, C, or D) does this paper receive per Step 3?",
            "criteria": {
                "A": "No knock-out and total 8-9 (Oral / Spotlight).",
                "B": "No knock-out and total 6-7 (Poster Accept).",
                "C": "No knock-out and total 4-5 (Borderline / Revision).",
                "D": "Any knock-out OR total <= 3 (Reject / Desk Reject).",
            },
        },
    }
    task1_gold = {
        "knockout": "true" if knockout else "false",
        "criterion_1": str(c1_score),
        "criterion_2": str(c2_score),
        "criterion_3": str(c3_score),
        "band": band,
    }

    task2_questions = {
        "ext_arch": {
            "type": "choice",
            "instructions": "What core neural architecture family does the paper use?",
            "criteria": {
                "moe": "Sparse Mixture-of-Experts (MoE)",
                "dense_transformer": "Dense decoder-only Transformer",
                "hybrid_ssm": "Hybrid state-space (SSM/DeltaNet) + attention",
                "diffusion": "Discrete masked diffusion language model",
            },
        },
        "ext_scale": {
            "type": "choice",
            "instructions": "Which total parameter scale bracket does the model belong to?",
            "criteria": {
                "under_4b": "Under 4B total parameters",
                "4b_to_20b": "4B to 20B total parameters",
                "over_20b": "Over 20B total parameters",
            },
        },
        "ext_modality": {
            "type": "choice",
            "instructions": "What input modalities does the model support?",
            "criteria": {
                "text_only": "Text only",
                "vision_language": "Text and images",
                "audio_multimodal": "Text, images, and audio",
            },
        },
        "ext_paradigm": {
            "type": "choice",
            "instructions": "What training paradigm is used?",
            "criteria": {
                "pretraining": "From-scratch pretraining",
                "sft_lora": "LoRA supervised fine-tuning",
                "rl_posttrain": "RL (GRPO) post-training",
                "distillation": "Logit distillation from a teacher",
            },
        },
        "ext_release": {
            "type": "choice",
            "instructions": "Which artifacts are publicly released RIGHT NOW (ignore promises to release upon acceptance)?",
            "criteria": {
                "both": "Both code and weights released now",
                "code_only": "Code only released now",
                "weights_only": "Weights only released now",
                "none_released": "Neither code nor weights are publicly released now",
            },
        },
        "ext_hardware": {
            "type": "choice",
            "instructions": "What training accelerator hardware is reported?",
            "criteria": {
                "h100_h200": "NVIDIA H100 or H200 GPUs",
                "b200": "NVIDIA B200 GPUs",
                "tpu": "Google TPUs",
                "not_stated": "Not disclosed / omitted",
            },
        },
        "ext_error_bars": {
            "type": "noul",
            "instructions": "Does the paper report multi-seed variance or confidence intervals?",
        },
        "ext_context": {
            "type": "choice",
            "instructions": "What native context window length is reported?",
            "criteria": {
                "short_8k": "8K tokens",
                "mid_32k_128k": "32K–128K tokens",
                "long_1m": "1M+ tokens",
            },
        },
        "ext_data_prov": {
            "type": "choice",
            "instructions": "What is the provenance of the training data?",
            "criteria": {
                "public_only": "Public open datasets only",
                "proprietary_only": "Proprietary internal data only",
                "mixed": "Mixed public and proprietary data",
            },
        },
        "ext_contaminated": {
            "type": "noul",
            "instructions": "Does the Data Audit Note report test-set overlap / contamination?",
        },
    }
    task2_gold = {
        "ext_arch": arch,
        "ext_scale": scale,
        "ext_modality": modality,
        "ext_paradigm": paradigm,
        "ext_release": rel_gt,
        "ext_hardware": hw if c3_score > 0 else "not_stated",
        "ext_error_bars": "true" if c2_score == 3 else "false",
        "ext_context": ctx,
        "ext_data_prov": data_prov,
        "ext_contaminated": "true" if contaminated else "false",
    }

    return {
        "doc_id": f"paperclip_{split}_paper_{idx:04d}",
        "domain": "ml_papers",
        "tasks": [
            {"task_name": "decision_making", "state": task1_state, "questions": task1_questions, "gold": task1_gold},
            {"task_name": "extraction", "state": paper_doc, "questions": task2_questions, "gold": task2_gold},
        ],
    }


def generate_paperclip_dataset(split: str, docs_per_domain: int, seed: int) -> list[dict[str, Any]]:
    """Generate `3 * docs_per_domain` Paperclip documents (each with 15 answers across 2 tasks)."""
    assert split in ("eval", "train")
    rng = random.Random(seed)
    docs: list[dict[str, Any]] = []
    for i in range(docs_per_domain):
        docs.append(gen_receipt_doc(rng, split, i))
        docs.append(gen_resume_doc(rng, split, i))
        docs.append(gen_ml_paper_doc(rng, split, i))
    return docs


if __name__ == "__main__":
    eval_docs = generate_paperclip_dataset("eval", docs_per_domain=5, seed=20261204)
    assert len(eval_docs) == 15
    for d in eval_docs:
        n_q = sum(len(t["questions"]) for t in d["tasks"])
        assert n_q == 15, f"Expected 15 answers, got {n_q}"
    print("paperclip_gen.py self-test PASSED! Sample doc_id:", eval_docs[0]["doc_id"])
